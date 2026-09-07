# -*- coding: utf-8 -*-
"""
Phase 1.3: 舌体分割数据集与训练脚本

用法:
    python -m src.segmentation.train_unet
    python -m src.segmentation.train_unet --epochs 50 --batch-size 8 --lr 1e-3
"""
import os
import argparse
import numpy as np
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from src.segmentation.unet import unet


class SegDataset(Dataset):
    """分割数据集: 图片 + 二值掩码"""

    def __init__(self, img_dir, mask_dir, img_size=256, augment=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment
        self.filenames = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
        mask = Image.open(os.path.join(self.mask_dir, fname)).convert('L')

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        # 训练时数据增强 (几何变换对图片和掩码同步应用)
        if self.augment:
            # 水平翻转
            if np.random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            # 垂直翻转
            if np.random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            # 90 度旋转
            if np.random.random() > 0.5:
                img = img.transpose(Image.ROTATE_90)
                mask = mask.transpose(Image.ROTATE_90)
            # 亮度抖动 (仅图片, 不影响掩码)
            if np.random.random() > 0.5:
                img = ImageEnhance.Brightness(img).enhance(np.random.uniform(0.8, 1.2))
            # 对比度抖动 (仅图片)
            if np.random.random() > 0.5:
                img = ImageEnhance.Contrast(img).enhance(np.random.uniform(0.8, 1.2))

        img = transforms.ToTensor()(img)
        img = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(img)

        mask = np.array(mask, dtype=np.float32)
        mask = mask / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0)

        return img, mask


def dice_coeff(pred, target, smooth=1e-6):
    """Dice 系数"""
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)


def iou_coeff(pred, target, smooth=1e-6):
    """IoU 系数"""
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def train(args):
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device: {}".format(device))

    # 数据集
    full_dataset = SegDataset(
        os.path.join(args.data_root, 'images'),
        os.path.join(args.data_root, 'masks'),
        img_size=args.img_size,
        augment=True,
    )

    full_size = len(full_dataset)
    val_size = int(full_size * args.val_ratio)
    train_size = full_size - val_size
    indices = list(range(full_size))
    rng = np.random.RandomState(42)
    rng.shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # 验证集使用独立的不增强实例, 避免 Subset 共享底层 dataset 导致增强状态互相干扰
    val_dataset_base = SegDataset(
        os.path.join(args.data_root, 'images'),
        os.path.join(args.data_root, 'masks'),
        img_size=args.img_size,
        augment=False,
    )
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(val_dataset_base, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    print("Train: {} | Val: {}".format(train_size, val_size))

    # 模型
    model = unet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCELoss()

    # TensorBoard
    os.makedirs(os.path.join('runs', 'segmentation'), exist_ok=True)
    tb_writer = SummaryWriter(os.path.join('runs', 'segmentation'))

    # 权重保存
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    weights_dir = os.path.join(project_root, 'weights', 'segmentation')
    os.makedirs(weights_dir, exist_ok=True)

    best_iou = 0.0
    no_improve_count = 0
    patience = args.patience

    for epoch in range(args.epochs):
        # --- 训练 ---
        model.train()
        epoch_loss = 0.0
        epoch_dice = 0.0
        n_batches = 0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                pred_binary = (outputs > 0.5).float()
                epoch_dice += dice_coeff(pred_binary, masks).item()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg_loss = epoch_loss / n_batches
        avg_dice = epoch_dice / n_batches

        # --- 验证 ---
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        n_val = 0

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                pred_binary = (outputs > 0.5).float()

                val_loss += loss.item()
                val_dice += dice_coeff(pred_binary, masks).item()
                val_iou += iou_coeff(pred_binary, masks).item()
                n_val += 1

        avg_val_loss = val_loss / n_val
        avg_val_dice = val_dice / n_val
        avg_val_iou = val_iou / n_val

        print("[Epoch {}/{}] Loss: {:.4f} | Dice: {:.4f} | Val Loss: {:.4f} | Val Dice: {:.4f} | Val IoU: {:.4f}".format(
            epoch + 1, args.epochs, avg_loss, avg_dice, avg_val_loss, avg_val_dice, avg_val_iou))

        tb_writer.add_scalar('train/loss', avg_loss, epoch)
        tb_writer.add_scalar('train/dice', avg_dice, epoch)
        tb_writer.add_scalar('val/loss', avg_val_loss, epoch)
        tb_writer.add_scalar('val/dice', avg_val_dice, epoch)
        tb_writer.add_scalar('val/iou', avg_val_iou, epoch)

        # 保存最优模型
        if avg_val_iou > best_iou:
            best_iou = avg_val_iou
            no_improve_count = 0
            torch.save(model.state_dict(), os.path.join(weights_dir, 'best_unet.pth'))
            print("  -> New best IoU: {:.4f}, saved".format(best_iou))
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print("Early stopping at epoch {} (no improvement for {} epochs)".format(epoch + 1, patience))
                break

        # 定期保存 checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(),
                       os.path.join(weights_dir, 'unet_epoch_{}.pth'.format(epoch + 1)))

    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(weights_dir, 'final_unet.pth'))
    print("Training complete. Best Val IoU: {:.4f}".format(best_iou))
    print("Best model saved to: {}".format(os.path.join(weights_dir, 'best_unet.pth')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="U-Net 舌体分割训练")
    parser.add_argument('--data-root', type=str, default='data/segmentation')
    parser.add_argument('--img-size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--device', type=str, default='auto', help='训练设备: auto/cpu/cuda:0')
    args = parser.parse_args()
    train(args)
