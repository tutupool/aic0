#!/usr/bin/env python3
"""
训练启动脚本 - 统一入口
"""

import os
import sys
import argparse

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.training.train import train_competition_model

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='AIC挑战赛训练启动脚本')
    parser.add_argument('--config', type=str, default='default',
                       help='配置名称: default, rtx4060, debug')
    parser.add_argument('--data_dir', type=str, 
                       default='data/raw/webfg400_train/train',
                       help='数据集路径')
    parser.add_argument('--output_dir', type=str, 
                       default='./output',
                       help='输出目录')
    
    args = parser.parse_args()
    
    print("🚀 启动AIC挑战赛训练")
    print(f"📁 数据集: {args.data_dir}")
    print(f"📂 输出目录: {args.output_dir}")
    print(f"⚙️  配置: {args.config}")
    
    # 开始训练
    train_competition_model()

if __name__ == "__main__":
    main()