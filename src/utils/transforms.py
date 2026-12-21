"""
统一的数据变换定义
所有训练和预测脚本共用此模块，确保训练/推理变换一致。
"""
from torchvision import transforms

# 输入分辨率：300 提供 1.8x 像素量，更利于裂纹/齿痕等微细纹理识别
IMG_SIZE = 300
MULTITASK_INPUT_PROFILE = 'segmented_rgb_square_v1'
LEGACY_INPUT_PROFILE = 'legacy_crop_photo_v0'

# 舌诊数据集自定义归一化参数（由 stats.py 计算）
TONGUE_MEAN = [0.226, 0.173, 0.170]
TONGUE_STD  = [0.287, 0.231, 0.233]


def get_multitask_predict_transform(img_size=IMG_SIZE):
    """Match MultiTaskTongueDataset validation without discarding tongue edges."""
    if not isinstance(img_size, int) or img_size <= 0:
        raise ValueError('Classifier image size must be a positive integer')
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(TONGUE_MEAN, TONGUE_STD),
    ])


def get_train_transform(use_normalize=True, mean=None, std=None, img_size=None):
    """训练集数据变换"""
    size = img_size or IMG_SIZE
    ts = [
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
    ]
    if use_normalize:
        m = mean if mean else TONGUE_MEAN
        s = std if std else TONGUE_STD
        ts.append(transforms.Normalize(m, s))
    return transforms.Compose(ts)


def get_val_transform(use_normalize=True, mean=None, std=None, img_size=None):
    """验证集数据变换（无随机性）"""
    size = img_size or IMG_SIZE
    ts = [
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ]
    if use_normalize:
        m = mean if mean else TONGUE_MEAN
        s = std if std else TONGUE_STD
        ts.append(transforms.Normalize(m, s))
    return transforms.Compose(ts)


def get_predict_transform(use_normalize=True, mean=None, std=None, img_size=None):
    """预测时数据变换"""
    size = img_size or IMG_SIZE
    ts = [
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ]
    if use_normalize:
        m = mean if mean else TONGUE_MEAN
        s = std if std else TONGUE_STD
        ts.append(transforms.Normalize(m, s))
    return transforms.Compose(ts)
