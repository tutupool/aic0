#!/usr/bin/env python3
"""
比赛专用训练脚本 - 针对AIC挑战赛要求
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
from src.models.model import create_model

class CompetitionModel(nn.Module):
    """比赛专用模型，遵守预训练限制"""
    
    def __init__(self, num_classes=400, pretrained=True):
        """
        初始化模型，遵守比赛预训练限制
        
        限制要求：
        1. 只能使用ImageNet预训练权重
        2. 不能使用其他外部数据训练
        3. 不能使用额外的预训练模型
        """
        super(CompetitionModel, self).__init__()
        
        # 使用ImageNet预训练的ResNet-50（符合比赛要求）
        if pretrained:
            self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            print("使用ImageNet预训练权重（符合比赛要求）")
        else:
            self.backbone = models.resnet50(weights=None)
            print("警告: 未使用预训练权重，性能可能较差")
        
        # 冻结前几层，只微调后面层（提高鲁棒性）
        for param in list(self.backbone.parameters())[:-30]:  # 冻结更多层
            param.requires_grad = False
        
        # 获取特征维度
        in_features = self.backbone.fc.in_features
        
        # 增强的分类头，提高对干扰图像的鲁棒性
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),  # 更高的dropout防止过拟合干扰图像
            nn.Linear(in_features, 2048),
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

def create_competition_model(num_classes=400, pretrained=True):
    """创建比赛专用模型"""
    model = CompetitionModel(num_classes=num_classes, pretrained=pretrained)
    return model

def train_competition_model():
    """训练比赛专用模型"""
    parser = argparse.ArgumentParser(description='AIC挑战赛训练脚本')
    parser.add_argument('--data_dir', type=str, default='data/raw/webfg400_train/train', 
                       help='数据集路径')
    parser.add_argument('--batch_size', type=int, default=16, 
                       help='批次大小（根据显存调整）')
    parser.add_argument('--epochs', type=int, default=40, 
                       help='训练轮次')
    parser.add_argument('--lr', type=float, default=2e-4, 
                       help='学习率')
    parser.add_argument('--output_dir', type=str, default='./output', 
                       help='输出目录')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    parser.add_argument('--config', type=str, default='default',
                       help='配置名称: default, rtx4060, debug')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存训练配置
    config = {
        'data_dir': args.data_dir,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'model': 'CompetitionResNet50',
        'pretrained': True,
        'restrictions': 'ImageNet预训练 only, 无外部数据',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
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
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=6,  # 增加数据加载线程
        img_size=224
    )
    
    print(f"训练集: {len(train_loader.dataset)} 张图片")
    print(f"验证集: {len(val_loader.dataset)} 张图片")
    print(f"类别数量: {num_classes}")
    
    # 创建比赛专用模型
    print("创建比赛专用模型（遵守预训练限制）...")
    model = create_competition_model(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    
    # 损失函数（带标签平滑，提高鲁棒性）
    criterion = nn.CrossEntropyLoss(label_smoothing=0.15)
    
    # 优化器（使用AdamW，更适合处理噪声）
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.lr, 
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # 学习率调度（余弦退火+预热）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # 恢复训练（如果指定）
    start_epoch = 0
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    if args.resume:
        print(f"恢复训练从: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        history = checkpoint['history']
    
    print("开始比赛训练...")
    print("=" * 80)
    print("🎯 目标: 处理干扰图片和损坏图片，提高模型鲁棒性")
    print("📋 限制: 仅使用ImageNet预训练权重，无外部数据")
    print("=" * 80)
    
    for epoch in range(start_epoch, args.epochs):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if batch_idx % 100 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f'Epoch: {epoch+1}/{args.epochs}, Batch: {batch_idx}/{len(train_loader)}, '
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
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f"💾 保存最佳模型，验证准确率: {val_acc:.2f}%")
        
        # 保存每个epoch的检查点
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_acc': val_acc,
            'best_acc': best_acc,
            'history': history
        }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth'))
        
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f'Epoch: {epoch+1}/{args.epochs} | '
              f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | '
              f'LR: {current_lr:.2e} | Time: {epoch_time:.1f}s')
        print("-" * 80)
    
    print(f"🎉 训练完成! 最佳验证准确率: {best_acc:.2f}%")
    
    # 生成详细报告
    print("\n📊 生成详细评估报告...")
    
    # 加载最佳模型进行最终评估
    best_model_path = os.path.join(args.output_dir, 'best_model.pth')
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
        print(f"最终验证准确率: {final_acc:.2%}")
        print("\n分类报告:")
        print(classification_report(final_labels, final_preds, digits=4))
    
    # 保存训练历史
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"训练历史已保存到: {history_path}")

if __name__ == "__main__":
    train_competition_model()