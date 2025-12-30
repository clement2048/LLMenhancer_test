# LLM-Enhanced GNN 欺诈检测 - 模块化版本

## 项目结构

```
f:\pycode\
├── main.py              # 主程序入口（新）
├── config.py            # 配置文件（新）
├── dataset_utils.py     # 数据集处理模块（新）
├── models.py            # 模型定义模块（新）
├── llm_enhancer.py      # LLM 增强模块（新）
├── train_eval.py        # 训练评估模块（新）
├── utils.py             # 工具函数模块（新）
├── LLMenhancer.py       # 原始单文件版本（保留）
├── Baseline.py          # Baseline 模型
└── dataset/             # 数据集目录
    ├── DgraphFin/
    └── EllipticBitcoin/
```

## 模块说明

### 1. `config.py` - 配置管理
集中管理所有超参数和路径配置：
- 设备配置（GPU/CPU）
- 数据集选择和路径
- 训练超参数（学习率、批大小、轮数等）
- 损失函数配置（Focal Loss、类别权重）
- LLM 相关配置
- 日志和结果保存路径

### 2. `dataset_utils.py` - 数据集处理
负责数据集的加载和预处理：
- `load_dataset()`: 加载 DGraphFin 或 EllipticBitcoin 数据集
- `ensure_masks()`: 创建/补齐训练、验证、测试掩码
- `log_dataset_info()`: 记录数据集基本信息

### 3. `models.py` - 模型定义
定义神经网络模型和损失函数：
- `GNNModel`: 3 层 GraphSAGE 模型
- `FocalLoss`: 用于类别不平衡的 Focal Loss

### 4. `llm_enhancer.py` - LLM 增强
使用大语言模型增强节点特征：
- `create_llm_client()`: 创建 OpenAI 客户端
- `llm_enhance_node()`: 为单个节点生成 LLM 特征
- `enhance_dataset_with_llm()`: 批量增强数据集

### 5. `train_eval.py` - 训练与评估
训练和评估相关函数：
- `train_epoch()`: 训练一个 epoch
- `evaluate()`: 评估模型性能，返回多项指标

### 6. `utils.py` - 工具函数
日志记录和结果保存：
- `create_log_function()`: 创建日志函数
- `save_results_to_excel()`: 保存结果到 Excel
- `log_training_metrics()`: 记录训练指标
- `log_test_results()`: 记录测试结果

### 7. `main.py` - 主程序
整合所有模块的主流程：
1. 加载数据集
2. 创建掩码
3. LLM 特征增强
4. 模型训练（支持早停）
5. 测试评估
6. 结果保存

## 使用方法

### 快速开始
```powershell
# 运行新的模块化版本
python f:\pycode\main.py

# 或运行原始单文件版本
python f:\pycode\LLMenhancer.py
```

### 修改配置
编辑 `config.py` 文件调整参数：

```python
# 切换数据集
DATASET_NAME = 'dgraphfin'  # 或 'elliptic'

# 调整训练参数
EPOCHS = 100
LR = 0.005
EARLY_STOP_PATIENCE = 10

# 调整 LLM 增强样本数
ENHANCE_SAMPLES = 2000

# 切换损失函数
USE_FOCAL_LOSS = True
FOCAL_ALPHA = 0.25
```

## 优势

### 相比原始单文件版本：
1. **模块化设计** - 每个文件职责单一，易于理解和维护
2. **代码复用** - 各模块可独立导入使用
3. **配置集中** - 所有超参数统一管理在 `config.py`
4. **易于扩展** - 添加新功能只需修改对应模块
5. **便于测试** - 每个模块可独立测试
6. **团队协作** - 多人可同时编辑不同模块

### 功能保持一致：
- 所有原有功能完全保留
- 训练流程和结果完全相同
- 日志和 Excel 输出格式一致

## 依赖项

```
torch
torch-geometric
sklearn
numpy
pandas
openpyxl
openai
tqdm
```

## 注意事项

1. 首次运行需要确保数据集已下载到 `dataset/` 目录
2. LLM API 需要有效的 API Key（在 `config.py` 中配置）
3. 建议使用 GPU 加速训练（自动检测）
4. 原始 `LLMenhancer.py` 文件保留，可随时切换回单文件版本

## 文件大小对比

- 原始 `LLMenhancer.py`: ~650 行
- 新版模块化代码: 
  - `main.py`: ~200 行
  - `config.py`: ~60 行
  - `dataset_utils.py`: ~180 行
  - `models.py`: ~70 行
  - `llm_enhancer.py`: ~100 行
  - `train_eval.py`: ~180 行
  - `utils.py`: ~140 行

总行数相近，但结构更清晰，维护更容易。
