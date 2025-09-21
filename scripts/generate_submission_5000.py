#!/usr/bin/env python3
"""
AIC挑战赛5000类别提交文件生成脚本
为Webinat5000测试集生成符合比赛要求的CSV提交文件
"""

import os
import torch
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data.data_loader import create_test_dataloader
from src.training.train_5000 import create_competition_model_5000

def load_best_model_5000(model_path, num_classes=5000, device='cuda'):
    """加载5000类别最佳模型"""
    print(f"加载5000类别最佳模型: {model_path}")
    
    # 创建5000类别模型架构
    model = create_competition_model_5000(num_classes=num_classes, pretrained=False)
    
    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    print("✓ 5000类别模型加载成功")
    return model

def predict_test_set_5000(model, test_loader, device='cuda'):
    """在5000类别测试集上进行预测"""
    print("开始5000类别测试集预测...")
    
    all_preds = []
    all_probs = []
    all_filenames = []
    
    with torch.no_grad():
        for batch_idx, (data, filenames) in enumerate(tqdm(test_loader, desc='预测进度')):
            data = data.to(device)
            
            # 获取预测结果
            output = model(data)
            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)
            
            # 收集结果
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_filenames.extend(filenames)
    
    return all_filenames, all_preds, all_probs

def create_submission_csv_5000(filenames, predictions, confidences, output_path):
    """创建5000类别比赛提交CSV文件"""
    print("生成5000类别提交文件...")
    
    # 将类别数格式化为4位数，不足补零
    formatted_predictions = [f"{pred:04d}" for pred in predictions]
    
    # 创建DataFrame - 只包含图片名称和预测类别
    submission_df = pd.DataFrame({
        'image_id': filenames,  # 保留完整文件名（包括.jpg扩展名）
        'predicted_label': formatted_predictions
    })
    
    # 保存为CSV文件（不包含索引和表头）
    submission_df.to_csv(output_path, index=False, header=False, encoding='utf-8')
    print(f"✓ 5000类别提交文件已保存到: {output_path}")
    
    return submission_df

def main():
    parser = argparse.ArgumentParser(description='AIC挑战赛5000类别提交文件生成')
    parser.add_argument('--model_path', type=str, default='output_5000/best_model.pth',
                       help='5000类别最佳模型文件路径')
    parser.add_argument('--test_dir', type=str, default='data/raw/webinat5000_test_A/test_A',
                       help='5000类别测试集目录路径')
    parser.add_argument('--output_csv', type=str, default='submission_webinat5000.csv',
                       help='输出CSV文件名')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='预测批次大小')
    parser.add_argument('--img_size', type=int, default=224,
                       help='图像尺寸')
    parser.add_argument('--num_classes', type=int, default=5000,
                       help='类别数量')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("AIC挑战赛 - Webinat5000 提交文件生成")
    print("=" * 70)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 检查模型文件
    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件不存在: {args.model_path}")
        return
    
    # 检查测试目录
    if not os.path.exists(args.test_dir):
        print(f"错误: 测试目录不存在: {args.test_dir}")
        return
    
    # 加载5000类别模型
    model = load_best_model_5000(args.model_path, args.num_classes, device=device)
    
    # 创建测试数据加载器
    print(f"加载5000类别测试数据: {args.test_dir}")
    test_loader = create_test_dataloader(
        data_dir=args.test_dir,
        batch_size=args.batch_size,
        img_size=args.img_size
    )
    print(f"5000类别测试集样本数: {len(test_loader.dataset)}")
    
    # 进行预测
    filenames, predictions, probs = predict_test_set_5000(model, test_loader, device)
    
    # 提取最大置信度
    confidences = [np.max(prob) for prob in probs]
    
    # 创建提交文件
    submission_df = create_submission_csv_5000(filenames, predictions, confidences, args.output_csv)
    
    # 显示统计信息
    print(f"\n📊 5000类别预测统计:")
    print(f"总样本数: {len(submission_df)}")
    print(f"平均置信度: {np.mean(confidences):.4f}")
    print(f"置信度范围: [{np.min(confidences):.4f}, {np.max(confidences):.4f}]")
    
    # 显示预测类别分布
    unique_preds, counts = np.unique(predictions, return_counts=True)
    print(f"预测类别数量: {len(unique_preds)}")
    print(f"最频繁预测类别: {unique_preds[np.argmax(counts)]} (出现{np.max(counts)}次)")
    
    print("\n" + "=" * 70)
    print("✅ 5000类别提交文件生成完成！")
    print("请将 submission_webinat5000.csv 文件上传到比赛平台")
    print("=" * 70)

if __name__ == "__main__":
    main()