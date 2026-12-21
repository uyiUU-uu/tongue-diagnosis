# -*- coding: utf-8 -*-
"""
Phase 2.3: 多任务数据集
支持从多个任务数据目录加载图片，按文件名匹配同一张图片的多个标签

数据目录结构假设:
    data/tongue_color1/     (crimson/, red/, white/)
    data/tongue_coated/     (nocoated/, white/, yellow/)
    data/tongue_crack/      (crack/, normal/)
    data/tongue_indentation/(indentation/, normal/)

如果某些目录不存在，该任务将被跳过。
也支持通过 JSON 标注目录名映射来自动生成标签。
"""
import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import random
import copy


class RandomWhiteBalance:
    """模拟不同光照/白平衡的随机通道增益，作用于 tensor（ToTensor 后、Normalize 前）。

    用于拉大舌色分布、增强模型对光照变化的鲁棒性；主要针对 color 任务最弱类
    crimson(深红)/red(淡红) 的邻近色彩类间可分性。幅度保守，避免把语义推偏。
    """
    def __init__(self, p=0.6, low=0.82, high=1.18):
        self.p = p
        self.low = low
        self.high = high

    def __call__(self, tensor):
        if random.random() < self.p:
            gains = torch.tensor(
                [random.uniform(self.low, self.high) for _ in range(3)],
                dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
            return (tensor * gains).clamp(0.0, 1.0)
        return tensor


# 任务 → 默认数据子目录名 和 类别映射
TASK_CONFIGS = {
    'color': {
        'data_dir': 'data/tongue_color_seg',
        'class_indices': 'configs/color.json',
        'use_normalize': False,
    },
    'coated': {
        'data_dir': 'data/tongue_coated_seg',
        'class_indices': 'configs/coated.json',
        'use_normalize': True,
    },
    'crack': {
        'data_dir': 'data/tongue_crack_seg',
        'class_indices': 'configs/crack.json',
        'use_normalize': False,
    },
    'indent': {
        'data_dir': 'data/tongue_indent_seg',
        'class_indices': 'configs/indent.json',
        'use_normalize': False,
    },
}


def load_class_indices(json_path):
    """加载类别索引 {str(index): class_name}"""
    with open(json_path, 'r') as f:
        return json.load(f)


def build_reverse_index(class_indices):
    """{class_name: int(index)}"""
    return {v: int(k) for k, v in class_indices.items()}


def scan_task_data(data_dir, reverse_index):
    """扫描一个任务的数据目录，返回 {filename: label_int}"""
    file_labels = {}
    if not os.path.exists(data_dir):
        return file_labels

    for class_name, label in reverse_index.items():
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for f in os.listdir(class_dir):
            if f.endswith(('.jpg', '.png', '.jpeg')):
                file_labels[f] = label

    return file_labels


class MultiTaskTongueDataset(Dataset):
    """多任务舌诊数据集

    从各任务目录中加载图片和标签，按文件名匹配。
    只保留所有任务都有标签的图片。
    如果某些图片在某个任务中没有标签，该任务标签设为 -1（训练时跳过）。
    """

    def __init__(self, task_configs=None, img_size=224, augment=False,
                 project_root='.', color_focus_aug=False, manifest_path=None):
        """
        Args:
            task_configs: dict, 任务配置 (默认使用 TASK_CONFIGS)
            img_size: 图片尺寸
            augment: 是否数据增强
            project_root: 项目根目录（用于解析相对路径）
        """
        self.img_size = img_size
        self.augment = augment
        self.project_root = project_root
        self.color_focus_aug = color_focus_aug
        self.manifest_sha256 = None
        self.manifest_path = None

        if task_configs is None:
            task_configs = TASK_CONFIGS

        self.task_names = list(task_configs.keys())
        self.task_configs = task_configs

        # 加载各任务的类别索引和反向索引
        self.reverse_indices = {}
        for name in self.task_names:
            cfg = task_configs[name]
            ci_path = os.path.join(project_root, cfg['class_indices'])
            class_indices = load_class_indices(ci_path)
            self.reverse_indices[name] = build_reverse_index(class_indices)

        if manifest_path:
            from pathlib import Path
            from src.utils.training_manifest import read_manifest
            data, self.manifest_sha256, path = read_manifest(manifest_path, project_root)
            if data['model'] != 'classification':
                raise ValueError('Expected classification manifest')
            self.manifest_path = str(path)
            self.manifest_seed = data['seed']
            self.manifest_val_ratio = data['val_ratio']
            self.file_list, self.img_paths, self.split_indices = [], {}, {}
            self.task_file_labels = {t:{} for t in self.task_names}
            self.expected_hashes = {}
            for t in self.task_names:
                if data['class_names'][t] != {str(v):k for k,v in self.reverse_indices[t].items()}:
                    raise ValueError('Manifest class definitions differ from configs')
            for split, records in data['partitions'].items():
                self.split_indices[split] = []
                for record in records:
                    key = record['path']
                    self.split_indices[split].append(len(self.file_list))
                    self.file_list.append(key)
                    self.img_paths[key] = str(Path(project_root) / key)
                    self.expected_hashes[key] = record['sha256']
                    for task,label in record['labels'].items():
                        self.task_file_labels[task][key] = label
            self.color_labels = self.task_file_labels.get('color', {})
            self._build_transforms()
            return

        # 扫描各任务数据，建立 {filename: {task: label}} 映射
        self.task_file_labels = {}
        for name in self.task_names:
            cfg = task_configs[name]
            data_dir = os.path.join(project_root, cfg['data_dir'])
            self.task_file_labels[name] = scan_task_data(data_dir, self.reverse_indices[name])
            print("[MultiTask Dataset] {}: {} samples".format(name, len(self.task_file_labels[name])))

        # 收集所有图片文件名的并集
        all_filenames = set()
        for name in self.task_names:
            all_filenames.update(self.task_file_labels[name].keys())

        # 只保留至少有一个任务标签的图片
        # 找到第一个任务的数据目录作为图片源
        self.file_list = sorted(all_filenames)
        print("[MultiTask Dataset] Total unique images: {}".format(len(self.file_list)))

        # 构建图片路径查找
        self.img_paths = {}
        for name in self.task_names:
            cfg = task_configs[name]
            data_dir = os.path.join(project_root, cfg['data_dir'])
            if not os.path.exists(data_dir):
                continue
            for class_name in self.reverse_indices[name]:
                class_dir = os.path.join(data_dir, class_name)
                if os.path.isdir(class_dir):
                    for f in os.listdir(class_dir):
                        if f.endswith(('.jpg', '.png', '.jpeg')):
                            self.img_paths[f] = os.path.join(class_dir, f)

        # 预存每个样本的 color 标签，供 color_focus_aug 在 __getitem__ 选增强
        self.color_labels = self.task_file_labels.get('color', {})

        # 数据变换
        self._build_transforms()

    def _build_transforms(self):
        """构建数据变换"""
        from src.utils.transforms import TONGUE_MEAN, TONGUE_STD

        ts = [
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
        ]

        # 统一使用归一化（多任务模式下统一处理）
        ts.append(transforms.Normalize(TONGUE_MEAN, TONGUE_STD))

        if self.augment:
            train_ts = [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(TONGUE_MEAN, TONGUE_STD),
            ]
            self.transform = transforms.Compose(train_ts)
            if self.color_focus_aug:
                # 针对 color 任务最弱类 crimson(0)/red(1) 的邻近色彩混淆：
                # 加大色彩/饱和度抖动 + 随机白平衡，拉大深红↔淡红分布间距。
                # 幅度保守，仅作用于这两类，white(2) 与其他任务样本仍用通用增强。
                color_ts = [
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.30, contrast=0.30,
                                           saturation=0.45, hue=0.06),
                    transforms.ToTensor(),
                    RandomWhiteBalance(p=0.6, low=0.82, high=1.18),
                    transforms.Normalize(TONGUE_MEAN, TONGUE_STD),
                ]
                self.transform_color = transforms.Compose(color_ts)
            else:
                self.transform_color = None
        else:
            from src.utils.transforms import get_multitask_predict_transform
            self.transform = get_multitask_predict_transform(self.img_size)
            self.transform_color = None

    def __len__(self):
        return len(self.file_list)

    def get_file_list(self):
        """返回全部样本文件名（供 train/val 按源图分组划分，防同源增强泄漏）"""
        return self.file_list

    def with_augmentation(self, augment=False):
        """Create an independent transform view without rescanning the dataset."""
        dataset = copy.copy(self)
        dataset.augment = augment
        dataset._build_transforms()
        return dataset

    def __getitem__(self, idx):
        fname = self.file_list[idx]
        img_path = self.img_paths.get(fname, '')

        if not img_path or not os.path.exists(img_path):
            # fallback: 尝试在 data/test 中找
            img_path = os.path.join(self.project_root, 'data', 'test', fname)

        if self.manifest_sha256:
            import hashlib
            import io
            from PIL import ImageOps
            with open(img_path, 'rb') as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != self.expected_hashes[fname]:
                raise ValueError('Training image changed after manifest freeze: ' + fname)
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
        else:
            img = Image.open(img_path).convert('RGB')
        # color 类加权增强：仅对 crimson(0)/red(1) 应用更强色彩抖动，拉开类间可分性
        if self.augment and self.color_focus_aug and self.color_labels.get(fname, -1) in (0, 1):
            img = self.transform_color(img)
        else:
            img = self.transform(img)

        # 获取各任务标签
        labels = {}
        for name in self.task_names:
            labels[name] = self.task_file_labels[name].get(fname, -1)

        return img, labels

    @staticmethod
    def collate_fn(batch):
        """自定义 collate: 图片 stack，标签按任务分组"""
        images = torch.stack([item[0] for item in batch], dim=0)
        task_names = list(batch[0][1].keys())
        labels = {name: torch.tensor([item[1][name] for item in batch]) for name in task_names}
        return images, labels
