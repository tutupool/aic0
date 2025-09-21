# 🏆 AIC1 - WebFG 细粒度图像分类挑战赛

## 📁 项目结构

```
e:\AIC1/
├── 📂 src/                          # 源代码目录
│   ├── 📂 config/                   # 配置管理
│   │   ├── competition_config.py    # 400类别比赛配置
│   │   └── competition_config_5000.py # 5000类别比赛配置
│   ├── 📂 data/                     # 数据处理
│   │   └── data_loader.py           # 鲁棒数据加载器
│   ├── 📂 models/                   # 模型定义
│   │   └── model.py                 # ResNet-50模型
│   ├── 📂 training/                 # 训练模块
│   │   ├── train.py                 # 400类别训练脚本
│   │   └── train_5000.py            # 5000类别训练脚本
│   ├── 📂 inference/                # 推理模块
│   │   ├── kaggle_predict.py        # Kaggle预测
│   │   └── predict.py               # 本地预测
│   └── 📂 utils/                    # 工具函数
│       ├── test_setup.py            # 测试设置
│       └── validate_code.py         # 代码验证
├── 📂 scripts/                      # 脚本目录
│   ├── setup_environment.py         # 环境设置
│   ├── setup_local_env.bat          # Windows环境设置
│   ├── start_training.py            # 400类别训练启动
│   ├── start_training_5000.py       # 5000类别训练启动
│   ├── generate_submission.py       # 400类别提交生成
│   └── generate_submission_5000.py  # 5000类别提交生成
├── 📂 data/                         # 数据目录
│   ├── 📂 raw/                      # 原始数据
│   │   ├── webfg400_train/          # 400类别训练集
│   │   ├── webfg400_test_A/         # 400类别测试集
│   │   ├── webinat5000_train/       # 5000类别训练集
│   │   └── webinat5000_test_A/      # 5000类别测试集
├── 📂 output/                       # 400类别输出
│   ├── best_model.pth               # 最佳模型
│   ├── config.json                  # 训练配置
│   └── training_history.json        # 训练历史
├── 📂 output_5000/                  # 5000类别输出
│   ├── best_model.pth               # 最佳模型
│   ├── config.json                  # 训练配置
│   └── training_history.json        # 训练历史
├── 📄 requirements.txt              # Python依赖包
├── 📄 submission.csv                 # 400类别提交文件
├── 📄 submission_webinat5000.csv    # 5000类别提交文件
└── 📄 README.md                     # 本文件
```

## 🏗️ 代码结构

### 核心模块
- **数据加载** (`src/data/data_loader.py`): 处理干扰和损坏图片的鲁棒加载器
- **模型架构** (`src/models/model.py`): 基于ResNet-50的优化模型
- **训练流程** (`src/training/`): 完整的训练循环和验证
- **推理预测** (`src/inference/`): 生成测试集预测结果

### 配置管理
- **400类别配置**: `competition_config.py` - WebFG-400数据集
- **5000类别配置**: `competition_config_5000.py` - Webinat5000数据集
- **硬件适配**: 自动优化不同GPU的配置参数
- **预训练限制**: 严格遵守比赛规则要求

## 🚀 训练步骤

### 1. 环境设置
```bash
# 一键设置环境
python scripts/setup_environment.py

# 或手动安装依赖
pip install -r requirements.txt
```

### 2. 启动训练

#### WebFG-400 (400类别)
```bash
# 使用默认配置训练
python scripts/start_training.py

# 指定硬件配置 (RTX 4060)
python scripts/start_training.py --config rtx4060

# 自定义参数训练
python scripts/start_training.py --batch_size 16 --lr 0.0002 --epochs 40
```

#### Webinat5000 (5000类别)
```bash
# 使用默认配置训练
python scripts/start_training_5000.py

# 指定硬件配置
python scripts/start_training_5000.py --config rtx4060

# 自定义参数训练
python scripts/start_training_5000.py --batch_size 6 --lr 0.0001 --epochs 50
```

### 3. 监控训练
- 训练过程中会输出每个epoch的准确率和损失
- 最佳模型自动保存为 `./output/best_model.pth` (400类别) 或 `./output_5000/best_model.pth` (5000类别)
- 训练历史保存为对应的JSON文件

### 4. 生成预测

#### WebFG-400 (400类别)
```bash
# 使用训练好的模型进行预测
python scripts/generate_submission.py --model_path ./output/best_model.pth
```

#### Webinat5000 (5000类别)
```bash
# 使用训练好的模型进行预测
python scripts/generate_submission_5000.py --model_path ./output_5000/best_model.pth
```

## ⚙️ 训练参数对比

### WebFG-400 (400类别)
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `default` | 配置名称 (default/rtx4060/debug) |
| `--batch_size` | `16` | 批次大小 |
| `--lr` | `0.0002` | 学习率 |
| `--epochs` | `40` | 训练轮数 |
| `--output_dir` | `./output` | 输出目录 |

### Webinat5000 (5000类别)
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--config` | `default` | 配置名称 (default/rtx4060/rtx4090/debug) |
| `--batch_size` | `8` | 批次大小 |
| `--lr` | `0.0001` | 学习率 |
| `--epochs` | `50` | 训练轮数 |
| `--output_dir` | `./output_5000` | 输出目录 |

## 📊 预期性能

### WebFG-400 (400类别)
- **基础准确率**: ~37%
- **优化后准确率**: 60%+
- **训练时间**: 2-4小时 (RTX 4060)
- **显存占用**: 6-7GB

### Webinat5000 (5000类别)
- **数据集规模**: 580,865张训练图像
- **训练时间**: 8-12小时 (RTX 4060)
- **显存占用**: 8-9GB
- **预处理时间**: 1-2小时 (图像质量检查和格式转换)
- **批次处理**: 每50个batch输出一次进度

## 🐛 常见问题

### 内存不足
```bash
# 减小batch_size
python scripts/start_training.py --batch_size 8
python scripts/start_training_5000.py --batch_size 4
```

### 训练不稳定
```bash
# 降低学习率
python scripts/start_training.py --lr 0.00005
python scripts/start_training_5000.py --lr 0.00005
```

### 预处理时间过长
5000类别数据集包含58万张图片，预处理阶段会：
1. 检查每张图片是否损坏
2. 过滤干扰图像
3. 转换图像格式
4. 应用数据增强

**建议**: 耐心等待预处理完成，完成后会显示epoch和batch进度信息

## 📝 数据集信息

### WebFG-400
- **类别数**: 400
- **训练集**: 约40,000张图像
- **测试集**: 约10,000张图像

### Webinat5000
- **类别数**: 5,000
- **训练集**: 580,865张图像
- **测试集**: 约125,000张图像
- **图像质量**: 包含部分损坏和干扰图像，已实现鲁棒处理

---

**开始训练**: 
- 400类别: `python scripts/start_training.py`
- 5000类别: `python scripts/start_training_5000.py`

**生成提交**:
- 400类别: `python scripts/generate_submission.py`
- 5000类别: `python scripts/generate_submission_5000.py`