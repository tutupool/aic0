#!/usr/bin/env python3
"""
鲁棒数据加载器 - 专门处理比赛数据集中的干扰图片和损坏图片
满足预训练限制要求
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageFile
import random

# 允许加载截断的图像文件
ImageFile.LOAD_TRUNCATED_IMAGES = True

class RobustWebFG400Dataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train', 
                 max_corrupted_per_class=5, noise_detection_threshold=0.1):
        """
        鲁棒WebFG-400数据集加载器
        
        Args:
            root_dir: 数据集根目录
            transform: 数据增强变换
            mode: 'train', 'val', 或 'test'
            max_corrupted_per_class: 每类最多允许的损坏图像数量
            noise_detection_threshold: 噪声检测阈值
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.max_corrupted_per_class = max_corrupted_per_class
        self.noise_detection_threshold = noise_detection_threshold
        
        self.image_paths = []
        self.labels = []
        self.valid_indices = []  # 有效图像索引
        
        # 遍历所有类别目录
        class_dirs = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        
        for class_idx, class_dir in enumerate(class_dirs):
            class_path = os.path.join(root_dir, class_dir)
            if os.path.isdir(class_path):
                images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                
                corrupted_count = 0
                for img_name in images:
                    img_path = os.path.join(class_path, img_name)
                    
                    # 检查图像是否损坏
                    if self._is_corrupted_image(img_path):
                        corrupted_count += 1
                        if corrupted_count <= max_corrupted_per_class:
                            # 保留少量损坏图像用于训练鲁棒性
                            self.image_paths.append(img_path)
                            self.labels.append(class_idx)
                        continue
                    
                    # 检查是否为干扰图像
                    if self._is_noise_image(img_path):
                        # 跳过明显的干扰图像
                        continue
                    
                    self.image_paths.append(img_path)
                    self.labels.append(class_idx)
        
        # 标记所有图像为有效（后续会在__getitem__中进一步过滤）
        self.valid_indices = list(range(len(self.image_paths)))
        
        # 划分训练集和验证集
        if mode in ['train', 'val'] and len(self.image_paths) > 0:
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                self.image_paths, self.labels, test_size=0.2, random_state=42, stratify=self.labels
            )
            
            if mode == 'train':
                self.image_paths = train_paths
                self.labels = train_labels
            else:
                self.image_paths = val_paths
                self.labels = val_labels
            
            # 重新生成有效索引
            self.valid_indices = list(range(len(self.image_paths)))
    
    def _is_corrupted_image(self, img_path):
        """检查图像是否损坏"""
        try:
            # 尝试用OpenCV读取
            img = cv2.imread(img_path)
            if img is None:
                return True
            
            # 检查图像尺寸是否合理
            if img.shape[0] < 10 or img.shape[1] < 10:
                return True
            
            # 检查图像是否全黑或全白
            if np.all(img == 0) or np.all(img == 255):
                return True
                
            return False
            
        except Exception as e:
            return True
    
    def _is_noise_image(self, img_path):
        """检测干扰图像（随机噪声、网格图案等）"""
        try:
            img = cv2.imread(img_path)
            if img is None:
                return False
            
            # 转换为灰度图
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 计算图像熵（低熵可能是噪声或简单图案）
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = hist / hist.sum()
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            
            # 低熵图像可能是干扰图像
            if entropy < self.noise_detection_threshold:
                return True
            
            # 检查图像方差（低方差可能是单一颜色）
            if np.var(gray) < 10:
                return True
                
            return False
            
        except Exception as e:
            return False
    
    def _load_robust_image(self, img_path):
        """鲁棒地加载图像，处理各种损坏情况"""
        try:
            # 首先尝试用PIL加载（处理截断文件）
            try:
                pil_img = Image.open(img_path)
                pil_img = pil_img.convert('RGB')
                img = np.array(pil_img)
                if len(img.shape) == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                return img
            except:
                pass
            
            # 如果PIL失败，尝试OpenCV
            img = cv2.imread(img_path)
            if img is not None:
                return img
            
            # 如果都失败，创建占位图像
            print(f"警告: 无法读取图像 {img_path}，使用增强占位图像")
            
            # 创建更有意义的占位图像（而不是全黑）
            placeholder = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # 添加一些随机噪声，使模型学会忽略
            noise = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
            placeholder = cv2.add(placeholder, noise)
            
            return placeholder
            
        except Exception as e:
            # 最终备用方案
            return np.zeros((224, 224, 3), dtype=np.uint8)
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        img_path = self.image_paths[actual_idx]
        label = self.labels[actual_idx]
        
        # 鲁棒地加载图像
        image = self._load_robust_image(img_path)
        
        # 转换为RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 2:
            # 灰度图转RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # 确保图像尺寸正确
        if image.shape[0] != 224 or image.shape[1] != 224:
            image = cv2.resize(image, (224, 224))
        
        if self.transform:
            try:
                augmented = self.transform(image=image)
                image = augmented['image']
            except Exception as e:
                # 变换失败时使用原始图像
                print(f"数据增强失败: {e}")
        
        return image, label

def get_robust_transforms(mode='train', img_size=224):
    """获取鲁棒数据增强变换"""
    if mode == 'train':
        return A.Compose([
            A.Resize(img_size + 32, img_size + 32),
            A.RandomCrop(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
            
            # 针对干扰图像的增强
            A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),  # 模拟损坏
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.GaussNoise(var_limit=(10, 50), p=0.1),  # 添加噪声增强鲁棒性
            
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.CenterCrop(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

def create_robust_dataloaders(data_dir, batch_size=32, num_workers=4, img_size=224):
    """创建鲁棒数据加载器"""
    train_transform = get_robust_transforms('train', img_size)
    val_transform = get_robust_transforms('val', img_size)
    
    train_dataset = RobustWebFG400Dataset(
        data_dir, transform=train_transform, mode='train',
        max_corrupted_per_class=3,  # 每类最多保留3张损坏图像
        noise_detection_threshold=0.05  # 更严格的噪声检测
    )
    
    val_dataset = RobustWebFG400Dataset(
        data_dir, transform=val_transform, mode='val',
        max_corrupted_per_class=0,  # 验证集不包含损坏图像
        noise_detection_threshold=0.05
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True,
        drop_last=True  # 丢弃最后一个不完整的batch
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, 400  # WebFG-400有400个类别


class TestDataset(Dataset):
    """测试数据集类"""
    def __init__(self, root_dir, transform=None, img_size=224):
        self.root_dir = root_dir
        self.transform = transform
        self.img_size = img_size
        self.image_paths = []
        
        # 收集所有图像文件
        for root, _, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.image_paths.append(os.path.join(root, file))
        
        # 按文件名排序以确保一致性
        self.image_paths.sort()
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        filename = os.path.basename(img_path)
        
        # 鲁棒地加载图像
        try:
            # 首先尝试用PIL加载
            pil_img = Image.open(img_path)
            pil_img = pil_img.convert('RGB')
            image = np.array(pil_img)
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        except:
            # 如果PIL失败，尝试OpenCV
            image = cv2.imread(img_path)
            if image is None:
                # 如果都失败，创建占位图像
                image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                noise = np.random.randint(0, 50, (self.img_size, self.img_size, 3), dtype=np.uint8)
                image = cv2.add(image, noise)
        
        # 转换为RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # 调整图像尺寸
        if image.shape[0] != self.img_size or image.shape[1] != self.img_size:
            image = cv2.resize(image, (self.img_size, self.img_size))
        
        if self.transform:
            try:
                augmented = self.transform(image=image)
                image = augmented['image']
            except Exception as e:
                # 变换失败时使用原始图像
                print(f"测试图像变换失败: {e}")
        
        return image, filename


def create_test_dataloader(data_dir, batch_size=32, img_size=224):
    """
    创建测试集数据加载器
    
    Args:
        data_dir: 测试集目录路径
        batch_size: 批次大小
        img_size: 图像尺寸
    
    Returns:
        DataLoader: 测试集数据加载器
    """
    test_transform = get_robust_transforms('val', img_size)
    
    test_dataset = TestDataset(data_dir, transform=test_transform, img_size=img_size)
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True  # 设置为0避免多进程问题
    )
    
    return test_loader

def analyze_dataset_quality(data_dir):
    """分析数据集质量，检测损坏和干扰图像"""
    dataset = RobustWebFG400Dataset(data_dir, mode='train')
    
    print(f"数据集分析报告:")
    print(f"总图像数量: {len(dataset.image_paths)}")
    print(f"有效图像数量: {len(dataset.valid_indices)}")
    
    # 统计各类别图像数量
    from collections import Counter
    label_counts = Counter(dataset.labels)
    print(f"类别数量: {len(label_counts)}")
    print(f"最小类别图像数: {min(label_counts.values())}")
    print(f"最大类别图像数: {max(label_counts.values())}")
    print(f"平均每类图像数: {sum(label_counts.values()) / len(label_counts):.1f}")
    
    return dataset

if __name__ == "__main__":
    # 测试鲁棒数据加载器
    dataset = analyze_dataset_quality("data/raw/webfg400_train/train")
    
    # 测试图像加载
    sample_idx = random.randint(0, len(dataset) - 1)
    image, label = dataset[sample_idx]
    print(f"样本图像形状: {image.shape}")
    print(f"样本标签: {label}")