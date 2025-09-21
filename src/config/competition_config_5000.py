#!/usr/bin/env python3
"""
AIC挑战赛5000类别配置文件
专门针对Webinat5000数据集的配置参数
"""

class CompetitionConfig5000:
    """5000类别比赛配置类"""
    
    # 模型配置
    MODEL_CONFIG = {
        'name': 'CompetitionResNet50_5000',
        'backbone': 'resnet50',
        'pretrained': True,
        'num_classes': 5000,
        'freeze_layers': 20,  # 冻结更多层以适应5000类别
        'classifier': {
            'hidden_layers': [4096, 2048, 1024],
            'dropout_rates': [0.5, 0.4, 0.3, 0.2],
            'batch_norm': True
        }
    }
    
    # 训练配置
    TRAINING_CONFIG = {
        'default_data_dir': 'data/raw/webinat5000_train/train',
        'default_output_dir': './output_5000',
        'batch_size': 8,  # 5000类别需要更小的批次大小
        'epochs': 50,     # 更多轮次适应5000类别
        'learning_rate': 1e-4,  # 更低的学习率
        'weight_decay': 1e-4,
        'label_smoothing': 0.2,  # 更高的标签平滑
        'gradient_clip': 0.5,
        'num_workers': 6,
        'optimizer': 'AdamW',
        'scheduler': 'CosineAnnealingLR',
        'early_stopping_patience': 10
    }
    
    # 数据增强配置
    DATA_AUGMENTATION = {
        'train': {
            'resize': 224,
            'scale': [0.7, 1.0],
            'horizontal_flip': 0.5,
            'rotation': 15,
            'color_jitter': {
                'brightness': 0.2,
                'contrast': 0.2,
                'saturation': 0.2,
                'hue': 0.1
            }
        },
        'val': {
            'resize': 256,
            'center_crop': 224
        },
        'test': {
            'resize': 256,
            'center_crop': 224
        }
    }
    
    # 鲁棒加载配置
    ROBUST_LOADING = {
        'max_corrupted_per_class': 3,
        'noise_detection_threshold': 0.15,
        'placeholder_image': True
    }
    
    # 预测配置
    PREDICTION_CONFIG = {
        'batch_size': 32,
        'num_workers': 0,
        'default_model_path': 'output_5000/best_model.pth',
        'default_output_csv': 'submission_webinat5000.csv'
    }
    
    # 硬件配置预设
    HARDWARE_PROFILES = {
        'default': {
            'batch_size': 8,
            'num_workers': 6
        },
        'rtx4060': {
            'batch_size': 6,
            'num_workers': 4
        },
        'rtx4090': {
            'batch_size': 16,
            'num_workers': 8
        },
        'debug': {
            'batch_size': 4,
            'num_workers': 2,
            'epochs': 5
        }
    }
    
    @classmethod
    def get_config(cls, profile='default'):
        """获取指定硬件配置的完整配置"""
        config = {
            'model': cls.MODEL_CONFIG,
            'training': cls.TRAINING_CONFIG.copy(),
            'data_augmentation': cls.DATA_AUGMENTATION,
            'robust_loading': cls.ROBUST_LOADING,
            'prediction': cls.PREDICTION_CONFIG
        }
        
        # 应用硬件配置
        if profile in cls.HARDWARE_PROFILES:
            hardware_config = cls.HARDWARE_PROFILES[profile]
            config['training'].update(hardware_config)
        
        return config
    
    @classmethod
    def get_training_config(cls, profile='default'):
        """获取训练配置"""
        return cls.get_config(profile)['training']
    
    @classmethod
    def get_model_config(cls):
        """获取模型配置"""
        return cls.MODEL_CONFIG

# 配置实例
config_5000 = CompetitionConfig5000()

if __name__ == "__main__":
    # 测试配置
    config = CompetitionConfig5000.get_config('default')
    print("5000类别默认配置:")
    import json
    print(json.dumps(config, indent=2, ensure_ascii=False))