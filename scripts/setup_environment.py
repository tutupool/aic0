#!/usr/bin/env python3
"""
环境设置脚本
"""

import os
import subprocess
import sys

def check_python_version():
    """检查Python版本"""
    print("🐍 检查Python版本...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} 符合要求")
        return True
    else:
        print(f"❌ 需要Python 3.8+，当前版本: {version.major}.{version.minor}.{version.micro}")
        return False

def install_requirements():
    """安装依赖包"""
    print("📦 安装依赖包...")
    
    requirements_file = "requirements.txt"
    if os.path.exists(requirements_file):
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", requirements_file])
            print("✓ 依赖包安装完成")
            return True
        except subprocess.CalledProcessError:
            print("❌ 依赖包安装失败")
            return False
    else:
        print("❌ 未找到requirements.txt文件")
        return False

def check_gpu():
    """检查GPU可用性"""
    print("🎮 检查GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            print(f"✓ GPU可用: {gpu_name} (数量: {gpu_count})")
            return True
        else:
            print("⚠️  未检测到GPU，将使用CPU训练")
            return False
    except ImportError:
        print("❌ 未安装PyTorch")
        return False

def main():
    """主函数"""
    print("=" * 50)
    print("🔧 AIC挑战赛环境设置")
    print("=" * 50)
    
    # 检查Python版本
    if not check_python_version():
        return
    
    # 安装依赖
    if not install_requirements():
        return
    
    # 检查GPU
    check_gpu()
    
    print("\n" + "=" * 50)
    print("✅ 环境设置完成!")
    print("运行以下命令开始训练:")
    print("python scripts/start_training.py")
    print("=" * 50)

if __name__ == "__main__":
    main()