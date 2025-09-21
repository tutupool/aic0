#!/usr/bin/env python3
"""
5000类别比赛专用训练脚本 - 针对AIC挑战赛Webinat5000数据集
处理干扰图片和损坏图片，遵守预训练限制
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision.models import ResNet50_Weights
import sys
import os
import argparse
import time
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import json

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.data.data_loader import create_robust_dataloaders

class CompetitionModel5000(nn.Module):
    """5000类别比赛专用模型，遵守预训练限制"""
    
    def __init__(self, num_classes=5000, pretrained=True):
        """
        初始化模型，遵守比赛预训练限制
        
        限制要求：
        1. 只能使用ImageNet预训练权重
        2. 不能使用其他外部数据训练
        3. 不能使用额外的预训练模型
        """
        super(CompetitionModel5000, self).__init__()
        
        # 使用ImageNet预训练的ResNet-50（符合比赛要求）
        if pretrained:
            self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            print("使用ImageNet预训练权重（符合比赛要求）")
        else:
            self.backbone = models.resnet50(weights=None)
            print("警告: 未使用预训练权重，性能可能较差")
        
        # 冻结前几层，只微调后面层（提高鲁棒性）for param in list(self.backbone.parameters())[:-20]:  # 冻结更多层以适应5000类别
        
            param.requires_grad = False
        
        # 获取特征维度
        in_features = self.backbone.fc.in_features
        
        # 增强的分类头，适应5000类别
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),  # 更高的dropout防止5000类别过拟合
            nn.Linear(in_features, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, num_classes)
        )
        
        # 初始化新的层
        self._initialize_weights(self.backbone.fc)
    
    def _initialize_weights(self, module):
        """初始化权重"""
        for m in module.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.backbone(x)

def create_competition_model_5000(num_classes=5000, pretrained=True):
    """创建5000类别比赛专用模型"""
    model = CompetitionModel5000(num_classes=num_classes, pretrained=pretrained)
    return model

def train_competition_model_5000(data_dir=None, output_dir=None, config_name='default'):
    """训练5000类别比赛专用模型"""
    
    # 默认参数设置
    if data_dir is None:
        data_dir = 'data/raw/webinat5000_train/train'
    if output_dir is None:
        output_dir = './output_5000'
    
    # 根据配置调整参数
    if config_name == 'rtx4060':
        batch_size = 8  # RTX4060显存较小
        num_workers = 4
    elif config_name == 'debug':
        batch_size = 4
        num_workers = 2
        epochs = 5
    else:  # default
        batch_size = 8  # 5000类别需要更小的批次大小
        num_workers = 6
        epochs = 50  # 更多轮次适应5000类别
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存训练配置
    config = {
        'data_dir': data_dir,
        'batch_size': batch_size,
        'epochs': epochs,
        'learning_rate': 1e-4,  # 更低的学习率适应5000类别
        'model': 'CompetitionResNet50_5000',
        'num_classes': 5000,
        'pretrained': True,
        'restrictions': 'ImageNet预训练 only, 无外部数据',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 创建鲁棒数据加载器
    print("创建鲁棒数据加载器（处理干扰和损坏图片）...")
    train_loader, val_loader, num_classes = create_robust_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        img_size=224
    )
    
    print(f"训练集: {len(train_loader.dataset)} 张图片")
    print(f"验证集: {len(val_loader.dataset)} 张图片")
    print(f"类别数量: {num_classes}")
    
    # 创建比赛专用模型
    print("创建5000类别比赛专用模型（遵守预训练限制）...")
    model = create_competition_model_5000(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    
    # 损失函数（带标签平滑，提高鲁棒性）
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)  # 更高的标签平滑适应5000类别
    
    # 优化器（使用AdamW，更适合处理噪声）
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-4,  # 更低的学习率
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # 学习率调度（余弦退火+预热）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=epochs,
        eta_min=1e-6
    )
    
    # 训练状态
    start_epoch = 0
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print("开始5000类别比赛训练...")
    print("=" * 80)
    print("🎯 目标: 处理5000类别干扰图片和损坏图片，提高模型鲁棒性")
    print("📋 限制: 仅使用ImageNet预训练权重，无外部数据")
    print("📊 类别数量: 5000")
    print("=" * 80)
    
    for epoch in range(start_epoch, epochs):
        start_time = time.time()
        
        # 训练阶段
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # 更严格的梯度裁剪
            
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if batch_idx % 50 == 0:  # 更频繁的日志输出
                current_lr = optimizer.param_groups[0]['lr']
                print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, LR: {current_lr:.2e}')
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        # 计算指标
        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)
        val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'best_acc': best_acc,
                'history': history
            }, os.path.join(output_dir, 'best_model.pth'))
            print(f"💾 保存最佳模型，验证准确率: {val_acc:.4f}")
        
        # 保存每个epoch的检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_acc': val_acc,
            'best_acc': best_acc,
            'history': history
        }, os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth'))
        
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f'Epoch: {epoch+1}/{epochs} | '
              f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | '
              f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | '
              f'LR: {current_lr:.2e} | Time: {epoch_time:.1f}s')
        print("-" * 80)
    
    print(f"🎉 5000类别训练完成! 最佳验证准确率: {best_acc:.4f}")
    
    # 生成详细报告
    print("\n📊 生成详细评估报告...")
    
    # 加载最佳模型进行最终评估
    best_model_path = os.path.join(output_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model.eval()
        final_preds = []
        final_labels = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                final_preds.extend(preds.cpu().numpy())
                final_labels.extend(labels.cpu().numpy())
        
        final_acc = accuracy_score(final_labels, final_preds)
        print(f"最终验证准确率: {final_acc:.4f}")
        print("\n分类报告:")
        print(classification_report(final_labels, final_preds, digits=4))
    
    # 保存训练历史
    history_path = os.path.join(output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"训练历史已保存到: {history_path}")

if __name__ == "__main__":
    train_competition_model_5000()