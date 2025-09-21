#!/usr/bin/env python3
"""
AIC挑战赛配置文件 - 严格遵守预训练限制

比赛限制要求：
1. 只能使用ImageNet预训练权重
2. 不能使用其他外部数据集进行训练
3. 不能使用额外的预训练模型
4. 必须处理数据集中的干扰和损坏图片
"""

import os
import torch
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class CompetitionConfig:
    """比赛配置类"""
    
    # 数据配置
    data_dir: str = "data/raw/webfg400_train/train"
    num_classes: int = 400
    img_size: int = 224
    batch_size: int = 16
    num_workers: int = 6
    
    # 模型配置（严格遵守预训练限制）
    backbone: str = "resnet50"  # 只能使用标准架构
    pretrained: bool = True     # 只能使用ImageNet预训练
    pretrained_source: str = "imagenet"  # 预训练来源限制
    
    # 训练配置
    epochs: int = 40
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    
    # 优化器配置
    optimizer: str = "adamw"
    betas: tuple = (0.9, 0.999)
    
    # 学习率调度
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # 损失函数
    loss_fn: str = "cross_entropy"
    label_smoothing: float = 0.15  # 标签平滑提高鲁棒性
    
    # 数据增强配置（针对干扰图片优化）
    augmentation_strength: float = 0.8  # 增强强度
    use_corruption_aug: bool = True    # 使用损坏增强
    use_noise_aug: bool = True         # 使用噪声增强
    
    # 正则化配置
    dropout_rate: float = 0.4
    grad_clip: float = 1.0
    
    # 硬件配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: bool = True
    
    # 输出配置
    output_dir: str = "competition_results"
    save_checkpoints: bool = True
    save_best_only: bool = True
    
    # 验证配置
    val_interval: int = 1  # 每个epoch验证一次
    early_stopping_patience: int = 10
    
    # 调试配置
    debug: bool = False
    log_level: str = "INFO"
    
    def __post_init__(self):
        """初始化后处理"""
        # 确保配置符合比赛要求
        self._validate_competition_rules()
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _validate_competition_rules(self):
        """验证配置是否符合比赛规则"""
        
        # 规则1: 只能使用ImageNet预训练
        if self.pretrained and self.pretrained_source != "imagenet":
            raise ValueError("比赛限制: 只能使用ImageNet预训练权重")
        
        # 规则2: 不能使用外部数据集
        external_data_sources = ["coco", "places365", "openimages", "custom"]
        if any(source in self.pretrained_source.lower() for source in external_data_sources):
            raise ValueError("比赛限制: 不能使用外部数据集预训练")
        
        # 规则3: 模型架构限制
        allowed_backbones = ["resnet50", "resnet101", "efficientnet_b0", "mobilenet_v2"]
        if self.backbone not in allowed_backbones:
            raise ValueError(f"比赛限制: 只能使用允许的骨干网络 {allowed_backbones}")
        
        print("✅ 配置验证通过: 符合AIC挑战赛预训练限制")
    
    def to_dict(self):
        """转换为字典"""
        return {
            'data_dir': self.data_dir,
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'batch_size': self.batch_size,
            'backbone': self.backbone,
            'pretrained': self.pretrained,
            'pretrained_source': self.pretrained_source,
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'optimizer': self.optimizer,
            'loss_fn': self.loss_fn,
            'device': self.device,
            'competition_restrictions': {
                'allowed_pretrained': ['imagenet'],
                'disallowed_datasets': ['coco', 'places365', 'openimages', 'custom'],
                'model_limitations': '只能使用标准架构，不能使用外部预训练'
            }
        }
    
    def save_config(self, filepath: str):
        """保存配置到文件"""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"📁 配置已保存到: {filepath}")

# 预定义配置模板
def get_default_config() -> CompetitionConfig:
    """获取默认配置"""
    return CompetitionConfig()

def get_rtx4060_config() -> CompetitionConfig:
    """获取RTX 4060优化配置"""
    return CompetitionConfig(
        batch_size=16,      # RTX 4060 8GB适合的批次大小
        mixed_precision=True,
        num_workers=8       # 充分利用CPU
    )

def get_debug_config() -> CompetitionConfig:
    """获取调试配置"""
    return CompetitionConfig(
        epochs=2,
        batch_size=4,
        debug=True,
        log_level="DEBUG"
    )

def validate_competition_compliance(config: CompetitionConfig) -> bool:
    """验证配置是否符合比赛要求"""
    try:
        config._validate_competition_rules()
        return True
    except ValueError as e:
        print(f"❌ 配置不符合比赛要求: {e}")
        return False

if __name__ == "__main__":
    # 测试配置
    config = get_default_config()
    print("默认配置:")
    print(config.to_dict())
    
    # 保存配置
    config.save_config("competition_config.json")
    
    # 验证符合性
    if validate_competition_compliance(config):
        print("🎯 配置完全符合AIC挑战赛要求!")
    else:
        print("❌ 配置需要调整以符合比赛要求")