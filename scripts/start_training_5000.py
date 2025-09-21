#!/usr/bin/env python3
"""
5000类别训练启动脚本 - 专门针对Webinat5000数据集
"""

import os
import sys
import argparse

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.train_5000 import train_competition_model_5000

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='AIC挑战赛5000类别训练启动脚本')
    parser.add_argument('--config', type=str, default='default',
                       help='配置名称: default, rtx4060, debug')
    parser.add_argument('--data_dir', type=str, 
                       default='data/raw/webinat5000_train/train',
                       help='数据集路径')
    parser.add_argument('--output_dir', type=str, 
                       default='./output_5000',
                       help='输出目录')
    
    args = parser.parse_args()
    
    print("🚀 启动AIC挑战赛5000类别训练")
    print(f"📁 数据集: {args.data_dir}")
    print(f"📂 输出目录: {args.output_dir}")
    print(f"⚙️  配置: {args.config}")
    
    # 开始训练
    train_competition_model_5000(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        config_name=args.config
    )

if __name__ == "__main__":
    main()