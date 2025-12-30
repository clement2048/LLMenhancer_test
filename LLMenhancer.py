import os
import torch
import torch.nn as nn
import pandas as pd
from datetime import datetime

# 放在所有 torch.load 调用前
_original_load = torch.load
def _patched_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_load(f, *args, **kwargs)
torch.load = _patched_load

import torch.nn.functional as F
from torch_geometric.datasets import DGraphFin, EllipticBitcoinDataset
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, recall_score, precision_score
import numpy as np
from tqdm import tqdm
import warnings
from openai import OpenAI
import json

warnings.filterwarnings('ignore')

# ============ 配置 ============
OPENAI_API_KEY = 'sk-b487b9f396c64ab4b1775a96c1168611'  # 替换成你的 key
LOG_DIR = './logs'
os.makedirs(LOG_DIR, exist_ok=True)

# 创建日志文件
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log_file = os.path.join(LOG_DIR, f'training_{timestamp}.log')
excel_file = os.path.join(LOG_DIR, f'results_{timestamp}.xlsx')

def write_log(msg):
    """同时写入控制台和日志文件"""
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

LLM_MODEL = 'qwen-plus' # 替换为你选择的模型名称
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # 优先使用 GPU
BATCH_SIZE = 512    # GNN 训练批大小
EPOCHS = 50         # 训练轮数
LR = 0.01           # 学习率
ENHANCE_SAMPLES = 1000  # 用 LLM 增强的节点数（测试用小量）
EVAL_EVERY = 1      # 每多少个 epoch 评估一次
EARLY_STOP = True   # 是否启用早停
EARLY_STOP_PATIENCE = 8  # 在验证指标无提升的容忍轮数
MONITOR_METRIC = 'f1'    # 监控的验证指标键：f1/recall/precision/acc/auc

# 数据集选择：'dgraphfin' 或 'elliptic'
DATASET_NAME = 'elliptic'
DATASET_ROOTS = {
    'dgraphfin': './dataset/DgraphFin/',
    'elliptic': './dataset/EllipticBitcoin/',
}

# 训练损失配置
USE_FOCAL_LOSS = False       # 方案二：启用 Focal Loss
USE_CLASS_WEIGHT = True     # 方案一：启用类别权重（当 FocalLoss 关闭时生效）
FOCAL_ALPHA = 0.10          # 少数类权重（0~1），越大越关注欺诈类
FOCAL_GAMMA = 2.0           # 难例聚焦参数，2.0 为常用取值

# 数据划分与标签过滤配置（参考 baseline 行为）
SPLIT_VAL_RATIO = 0.10      # 当缺少验证集时，从训练集中划出 10% 作为验证
SPLIT_SEED = 42             # 随机种子确保可复现
FILTER_UNKNOWN_LABEL = True # Elliptic 中过滤标签为 2 的未知类
UNKNOWN_CLASS = 2

write_log(f"Using device: {DEVICE}")
write_log(f"Log file: {log_file}")

# ============ 加载数据集 ============
def load_dataset(dataset_name: str):
    name = dataset_name.lower()
    if name not in DATASET_ROOTS:
        raise ValueError(f"Unknown dataset {dataset_name}, choose from {list(DATASET_ROOTS.keys())}")
    root = DATASET_ROOTS[name]
    if name == 'dgraphfin':
        ds = DGraphFin(root=root)
    elif name == 'elliptic':
        ds = EllipticBitcoinDataset(root=root)
    else:
        raise ValueError(f"Unsupported dataset {dataset_name}")
    return ds

# 加载数据集,并转移到设备
write_log(f"Loading dataset: {DATASET_NAME} ...")
dataset = load_dataset(DATASET_NAME)
data = dataset[0].to(DEVICE)

# 数据集基本信息
write_log(f"Nodes: {data.num_nodes:,}, Edges: {data.num_edges:,}")
write_log(f"Features: {data.x.shape[1]}, Classes: {dataset.num_classes}")
write_log(f"Train mask: {data.train_mask.sum().item():,}")
val_mask = getattr(data, 'val_mask', None)
if val_mask is not None:
    write_log(f"Valid mask: {val_mask.sum().item():,}")
else:
    write_log("Valid mask: N/A")

test_mask = getattr(data, 'test_mask', None)
if test_mask is not None:
    write_log(f"Test mask: {test_mask.sum().item():,}")
else:
    write_log("Test mask: N/A")

# ============ 掩码保障与补齐（参考 baseline） ============
def ensure_masks(data: torch.Tensor,
                 val_ratio: float = SPLIT_VAL_RATIO,
                 seed: int = SPLIT_SEED) -> torch.Tensor:
    """确保 data 上存在 train/val/test 掩码。
    若缺少 val_mask，则从 train_mask 中按比例划出验证集；
    若缺少 train_mask/test_mask，则按类别分层从全部可用样本划分。
    Elliptic 的未知类（label==2）将被保留在掩码中，但训练/评估时会过滤。
    """
    gen = np.random.default_rng(seed)

    # 检查数据集中是否存在训练/验证/测试掩码
    has_train = hasattr(data, 'train_mask') and data.train_mask is not None
    has_val = hasattr(data, 'val_mask') and getattr(data, 'val_mask') is not None
    has_test = hasattr(data, 'test_mask') and data.test_mask is not None

    # 若已存在 train/test，但缺少 val，则从 train 划分出一部分作为验证
    if has_train and has_test and not has_val:
        train_idx = data.train_mask.nonzero(as_tuple=True)[0].cpu().numpy()
        if len(train_idx) > 0 and val_ratio > 0:
            val_size = max(1, int(len(train_idx) * val_ratio))
            val_sel = gen.choice(train_idx, size=val_size, replace=False)
            val_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=DEVICE)
            val_mask[val_sel] = True
            # 从训练集中移除验证样本
            new_train_mask = data.train_mask.clone()
            new_train_mask[val_sel] = False
            data.train_mask = new_train_mask
            data.val_mask = val_mask
            write_log(f"Created val_mask from train: {int(val_mask.sum().item()):,}")
        else:
            # 退化到使用 test 作为验证（与 baseline 接近的做法）
            data.val_mask = data.test_mask.clone() if has_test else None
            write_log("No train samples for val split; using test as val.")

    # 若缺少任何掩码，则从头分层划分（剔除未知类 2）
    if not (has_train and has_test):
        y = data.y.cpu().numpy()
        known_mask = np.ones_like(y, dtype=bool)
        if FILTER_UNKNOWN_LABEL:
            known_mask = y != UNKNOWN_CLASS
        indices = np.nonzero(known_mask)[0]
        if len(indices) == 0:
            raise RuntimeError("No known labeled nodes to create masks.")

        # 分层采样：按类别分别划分训练/验证/测试
        class_to_idx = {}
        for cls in np.unique(y[indices]):
            cls_indices = np.nonzero((y == cls) & known_mask)[0]
            class_to_idx[int(cls)] = cls_indices

        train_sel = []
        val_sel = []
        test_sel = []
        for cls, cls_indices in class_to_idx.items():
            n = len(cls_indices)
            if n == 0:
                continue
            # 70/10/20 分布（与常见实践一致）
            n_train = int(n * 0.7)
            n_val = int(n * 0.1)
            n_test = n - n_train - n_val
            perm = gen.permutation(cls_indices)
            train_sel.append(perm[:n_train])
            val_sel.append(perm[n_train:n_train + n_val])
            test_sel.append(perm[n_train + n_val:])

        # 
        train_sel = np.concatenate(train_sel) if len(train_sel) else np.array([], dtype=int)
        val_sel = np.concatenate(val_sel) if len(val_sel) else np.array([], dtype=int)
        test_sel = np.concatenate(test_sel) if len(test_sel) else np.array([], dtype=int)

        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=DEVICE)
        val_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=DEVICE)
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=DEVICE)
        train_mask[torch.tensor(train_sel, device=DEVICE)] = True
        val_mask[torch.tensor(val_sel, device=DEVICE)] = True
        test_mask[torch.tensor(test_sel, device=DEVICE)] = True
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        write_log(
            f"Created masks (stratified) -> Train: {int(train_mask.sum().item()):,}, "
            f"Val: {int(val_mask.sum().item()):,}, Test: {int(test_mask.sum().item()):,}"
        )

    return data

# 补齐/创建掩码
data = ensure_masks(data)
write_log(f"Final Train mask: {int(data.train_mask.sum().item()):,}")
write_log(f"Final Val mask: {int(getattr(data, 'val_mask', torch.zeros(data.num_nodes, dtype=torch.bool)).sum().item()):,}")
write_log(f"Final Test mask: {int(getattr(data, 'test_mask', torch.zeros(data.num_nodes, dtype=torch.bool)).sum().item()):,}")

# ============ LLM Enhancer ============

def llm_enhance_node(node_idx, x, y=None):
    """用 LLM 生成节点的文本描述/增强特征"""
    features = x[node_idx].cpu().tolist()
    
    top_features = features
    
    prompt = f"""You are analyzing a financial transaction node.
Features (first 10 dims): {top_features}
Task: Describe this node in 1-2 sentences focusing on fraud risk patterns.
Output format: "This node shows [pattern description]." """
    
    try:

        response = client.chat.completions.create(
            # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
            model="qwen-plus",
            messages=[{"role": "user", "content": prompt}]
        )
         # 改这里：用点操作符访问对象属性，而非字典方括号
        description = response.choices[0].message.content.strip()
        
        # 简单编码：用描述长度和关键词作为额外特征
        extra_feat = [
            len(description) / 100.0,  # 归一化长度
            1.0 if 'fraud' in description.lower() else 0.0,
            1.0 if 'risk' in description.lower() else 0.0,
        ]
        return torch.tensor(extra_feat, dtype=torch.float)
    except Exception as e:
        print(f"LLM error for node {node_idx}: {e}")
        return torch.zeros(3, dtype=torch.float)

def enhance_dataset_with_llm(data, num_samples=ENHANCE_SAMPLES):
    """对训练集中的部分节点用 LLM 增强"""
    train_indices = data.train_mask.nonzero(as_tuple=True)[0]
    # 选择部分训练节点（平衡正负样本）
    pos_indices = train_indices[data.y[train_indices] == 1][:num_samples//2]
    neg_indices = train_indices[data.y[train_indices] == 0][:num_samples//2]
    enhance_indices = torch.cat([pos_indices, neg_indices])
    
    llm_features = []
    write_log(f"Enhancing {len(enhance_indices)} nodes with LLM...")
    for idx in tqdm(enhance_indices):
        feat = llm_enhance_node(idx.item(), data.x, data.y)
        llm_features.append(feat)
    
    # 拼接 LLM 特征到原始特征
    llm_features = torch.stack(llm_features).to(DEVICE)
    enhanced_x = data.x.clone()
    
    # 为所有节点添加零填充的 LLM 特征维度
    padding = torch.zeros(data.num_nodes, 3, device=DEVICE)
    padding[enhance_indices] = llm_features
    enhanced_x = torch.cat([enhanced_x, padding], dim=1)
    
    return enhanced_x, enhance_indices

# ============ GNN 模型 ============
class GNNModel(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, out_channels)
        self.dropout = 0.5      
    
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)



class FocalLoss(nn.Module):
    """Focal Loss for addressing extreme class imbalance."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs: log-probabilities from log_softmax
        ce_loss = F.nll_loss(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # predicted probability for the true class
        focal_weight = (1 - pt) ** self.gamma

        # alpha re-weighting: assign higher weight to positive (fraud) class
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = alpha_weight * focal_weight * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss

def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    # 过滤未知类（参考 baseline）
    full_train_y = data.y[data.train_mask]
    if FILTER_UNKNOWN_LABEL:
        valid_train_mask = full_train_y != UNKNOWN_CLASS
        train_y = full_train_y[valid_train_mask]
        out_train = out[data.train_mask][valid_train_mask]
    else:
        train_y = full_train_y
        out_train = out[data.train_mask]

    # 计算类别权重（方案一），仅当未使用 FocalLoss 时启用
    class_weights = None
    if USE_CLASS_WEIGHT and not USE_FOCAL_LOSS:
        class_counts = torch.bincount(train_y)
        class_weights = torch.sqrt(1.0 / class_counts.float())
        class_weights = class_weights / class_weights.sum() * len(class_counts)
        class_weights = class_weights.to(DEVICE)

    # 选择损失函数
    if USE_FOCAL_LOSS:
        focal_loss_fn = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA).to(DEVICE)
        loss = focal_loss_fn(out_train, train_y)
    elif class_weights is not None:
        loss = F.nll_loss(out_train, train_y, weight=class_weights)
    else:
        loss = F.nll_loss(out_train, train_y)

    loss.backward()
    optimizer.step()
    
    # 统计训练集预测情况
    with torch.no_grad():
        pred = out_train.argmax(dim=1)
        y_true = train_y
        correct = (pred == y_true).sum().item()
        total = len(y_true)
        
    return {
        'loss': loss.item(),
        'total': total,
        'correct': correct,
        'wrong': total - correct
    }

@torch.no_grad()
def evaluate(model, data, mask):
    """方案 2：全局准确率 + 欺诈类 Precision/Recall/F1"""
    model.eval()    # 评估模式
    out_log_prob = model(data.x, data.edge_index)   # 输出对数概率
    out_prob = torch.exp(out_log_prob)              # 转为概率
    # 过滤未知类（参考 baseline）
    eval_labels = data.y[mask]
    if FILTER_UNKNOWN_LABEL:
        valid_mask_local = eval_labels != UNKNOWN_CLASS
    else:
        valid_mask_local = torch.ones_like(eval_labels, dtype=torch.bool)

    num_classes = out_prob.shape[1]
    if num_classes == 2:
        y_score = out_prob[:, 1][mask][valid_mask_local].cpu().numpy()  # 欺诈类概率
    else:
        y_score = out_prob[mask][valid_mask_local].cpu().numpy()

    pred = out_log_prob[mask].argmax(dim=1)[valid_mask_local] # 预测类别
    y_true = eval_labels[valid_mask_local].cpu().numpy()      # 真实标签
    y_pred = pred.cpu().numpy()                               # 计算指标

    # 方案 2：全局准确率（所有节点）
    global_acc = accuracy_score(y_true, y_pred)
    # 计算方式：(TP + TN) / (TP + TN + FP + FN)
    
    # 欺诈类精准率
    precision_fraud = precision_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    # 计算方式：TP / (TP + FP)
    
    # 欺诈类召回率
    recall_fraud = recall_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    # 计算方式：TP / (TP + FN)
    
    # 欺诈类 F1（精准率和召回率的调和平均）
    f1_fraud = f1_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    # 计算方式：2 * (Precision * Recall) / (Precision + Recall)
    
    # AUC（基于欺诈类概率）
    try:
        if num_classes == 2:
            auc = roc_auc_score(y_true, y_score)
        else:
            auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    except ValueError:
        auc = float('nan')

    # 统计预测情况
    total = len(y_true)
    correct = (y_pred == y_true).sum()
    wrong = total - correct
    
    # 各类别预测统计
    class_stats = {}
    unique_classes = np.unique(y_true)
    for cls in unique_classes:
        cls_mask = (y_true == cls)
        cls_total = cls_mask.sum()
        cls_correct = ((y_pred == y_true) & cls_mask).sum()
        
        if cls == 1:  # 欺诈类
            tp = ((y_true == 1) & (y_pred == 1)).sum()
            fp = ((y_true == 0) & (y_pred == 1)).sum()
            fn = ((y_true == 1) & (y_pred == 0)).sum()
            
            class_stats[int(cls)] = {
                'total': int(cls_total),
                'correct': int(cls_correct),
                'wrong': int(cls_total - cls_correct),
                'tp': int(tp),
                'fp': int(fp),
                'fn': int(fn),
                'precision': float(precision_fraud),
                'recall': float(recall_fraud),
            }
        else:
            class_stats[int(cls)] = {
                'total': int(cls_total),
                'correct': int(cls_correct),
                'wrong': int(cls_total - cls_correct)
            }

    return {
        'acc': global_acc,  # 全局准确率
        'precision': precision_fraud,  # 欺诈类精准率
        'recall': recall_fraud,  # 欺诈类召回率
        'auc': auc,
        'f1': f1_fraud,  # 欺诈类 F1
        'total': total,
        'correct': correct,
        'wrong': wrong,
        'class_stats': class_stats,
    }

# ============ 实验 2: LLM Enhanced ============
write_log("\n=== LLM Enhanced GNN ===")
enhanced_x, enhanced_indices = enhance_dataset_with_llm(data, num_samples=ENHANCE_SAMPLES)
data_enhanced = data.clone()
data_enhanced.x = enhanced_x

# 确保增强数据也携带掩码
data_enhanced.train_mask = data.train_mask.clone()
data_enhanced.val_mask = getattr(data, 'val_mask', None)
data_enhanced.test_mask = getattr(data, 'test_mask', None)

model_enhanced = GNNModel(
    in_channels=enhanced_x.shape[1],
    hidden_channels=128,
    out_channels=dataset.num_classes
).to(DEVICE)
optimizer = torch.optim.Adam(model_enhanced.parameters(), lr=LR)
checkpoint_path = f"enhanced_best_{DATASET_NAME}_{enhanced_x.shape[1]}d.pth"
write_log(f"Checkpoint path: {checkpoint_path}")

# 记录训练过程
train_history = []
best_val_f1 = 0
best_val_metric = -1.0
best_epoch = 0
no_improve = 0

for epoch in range(1, EPOCHS + 1):
    train_result = train_epoch(model_enhanced, data_enhanced, optimizer)
    if epoch % EVAL_EVERY == 0:
        # 选择验证掩码：优先 val，其次 test（参考 baseline）
        current_val_mask = getattr(data_enhanced, 'val_mask', None)
        if current_val_mask is None:
            current_val_mask = getattr(data_enhanced, 'test_mask', None)
        if current_val_mask is None:
            # 退化为使用训练掩码进行监控（仅日志用途）
            current_val_mask = data_enhanced.train_mask
        val_metrics = evaluate(model_enhanced, data_enhanced, current_val_mask)
        
        # 训练集统计
        train_msg = (
            f"Epoch {epoch:03d}, Loss: {train_result['loss']:.4f}\n"
            f"  Train: {train_result['total']:,} 节点, "
            f"正确: {train_result['correct']:,}, "
            f"错误: {train_result['wrong']:,} "
            f"({train_result['correct']/train_result['total']*100:.2f}%)"
        )
        
        # 验证集统计
        val_msg = (
            f"  Val: {val_metrics['total']:,} 节点, "
            f"正确: {val_metrics['correct']:,}, "
            f"错误: {val_metrics['wrong']:,} "
            f"({val_metrics['correct']/val_metrics['total']*100:.2f}%)\n"
            f"  Val Metrics (全局 Acc + 欺诈类指标):\n"
            f"    全局 Acc: {val_metrics['acc']:.4f}\n"
            f"    欺诈类 Precision: {val_metrics['precision']:.4f}, "
            f"Recall: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}\n"
            f"    AUC: {val_metrics['auc']:.4f}"
        )
        
        # 欺诈类详细统计
        fraud_stats = val_metrics['class_stats'].get(1, {})
        if fraud_stats:
            class_msg = (
                f"  欺诈类详情: TP={fraud_stats.get('tp', 0)}, "
                f"FP={fraud_stats.get('fp', 0)}, "
                f"FN={fraud_stats.get('fn', 0)}"
            )
        else:
            class_msg = "  欺诈类详情: 无数据"
        
        write_log(train_msg)
        write_log(val_msg)
        write_log(class_msg)
        write_log("-" * 80)
        
        # 保存到列表
        train_history.append({
            'Epoch': epoch,
            'Loss': train_result['loss'],
            'Train_Total': train_result['total'],
            'Train_Correct': train_result['correct'],
            'Train_Wrong': train_result['wrong'],
            'Val_Total': val_metrics['total'],
            'Val_Correct': val_metrics['correct'],
            'Val_Wrong': val_metrics['wrong'],
            'Val_Acc': val_metrics['acc'],
            'Val_Precision': val_metrics['precision'],
            'Val_Recall': val_metrics['recall'],
            'Val_F1': val_metrics['f1'],
            'Val_AUC': val_metrics['auc'],
        })
        
        current_metric = val_metrics.get(MONITOR_METRIC, val_metrics['f1'])
        if current_metric > best_val_metric:
            best_val_metric = current_metric
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch
            no_improve = 0
            torch.save(model_enhanced.state_dict(), checkpoint_path)
            write_log(f"[Best @ Epoch {epoch}] {MONITOR_METRIC}={current_metric:.4f} (checkpoint saved)")
        else:
            no_improve += 1

        if EARLY_STOP and EARLY_STOP_PATIENCE > 0 and no_improve >= EARLY_STOP_PATIENCE:
            write_log(f"Early stopping at epoch {epoch} (no improvement in {no_improve} evals)")
            break

if os.path.exists(checkpoint_path):
    model_enhanced.load_state_dict(torch.load(checkpoint_path))
else:
    write_log(f"No checkpoint found at {checkpoint_path}, using current model weights.")
# 选择测试掩码：优先 test，其次 val，最后全部已知样本
final_test_mask = getattr(data_enhanced, 'test_mask', None)
if final_test_mask is None:
    final_test_mask = getattr(data_enhanced, 'val_mask', None)
if final_test_mask is None:
    # 使用所有非未知类样本作为评估集合
    all_mask = torch.ones(data_enhanced.num_nodes, dtype=torch.bool, device=DEVICE)
    if FILTER_UNKNOWN_LABEL:
        all_mask[data_enhanced.y == UNKNOWN_CLASS] = False
    final_test_mask = all_mask
test_metrics = evaluate(model_enhanced, data_enhanced, final_test_mask)

write_log("\n=== Final Test Results ===")
write_log(f"Best epoch (by {MONITOR_METRIC}): {best_epoch}, best val {MONITOR_METRIC}: {best_val_metric:.4f}, best val F1: {best_val_f1:.4f}")
write_log(f"Test: {test_metrics['total']:,} 节点")
write_log(f"  全局正确预测: {test_metrics['correct']:,} ({test_metrics['correct']/test_metrics['total']*100:.2f}%)")
write_log(f"  全局错误预测: {test_metrics['wrong']:,} ({test_metrics['wrong']/test_metrics['total']*100:.2f}%)")
write_log(f"\n全局 Acc + 欺诈类指标:")
write_log(f"  全局 Acc: {test_metrics['acc']:.4f}")
write_log(f"  欺诈类 Precision: {test_metrics['precision']:.4f}")
write_log(f"  欺诈类 Recall: {test_metrics['recall']:.4f}")
write_log(f"  欺诈类 F1: {test_metrics['f1']:.4f}")
write_log(f"  AUC: {test_metrics['auc']:.4f}")

fraud_stats = test_metrics['class_stats'].get(1, {})
if fraud_stats:
    write_log(f"\n欺诈类详细统计:")
    write_log(f"  真实欺诈节点: {fraud_stats['total']:,}")
    write_log(f"  True Positive (正确识别): {fraud_stats['tp']:,}")
    write_log(f"  False Positive (误报): {fraud_stats['fp']:,}")
    write_log(f"  False Negative (漏报): {fraud_stats['fn']:,}")
    write_log(f"  Precision: {fraud_stats['precision']:.4f} (预测为欺诈中实际欺诈的比例)")
    write_log(f"  Recall: {fraud_stats['recall']:.4f} (实际欺诈中被识别的比例)")

# ============ 保存结果到 Excel ============
write_log(f"\nSaving results to {excel_file}...")

# 创建两个 Sheet：训练历史 + 最终测试结果
with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
    # Sheet1: 训练历史
    df_history = pd.DataFrame(train_history)
    df_history.to_excel(writer, sheet_name='Training History', index=False)
    
    # Sheet2: 最终测试结果
    df_test = pd.DataFrame([{
        'Model': 'LLM Enhanced GNN',
        'Best_Epoch': best_epoch,
        f'Best_Val_{MONITOR_METRIC.upper()}': best_val_metric,
        'Best_Val_F1': best_val_f1,
        'Test_Total': test_metrics['total'],
        'Test_Correct': test_metrics['correct'],
        'Test_Wrong': test_metrics['wrong'],
        'Global_Acc': test_metrics['acc'],
        'Fraud_Precision': test_metrics['precision'],
        'Fraud_Recall': test_metrics['recall'],
        'Fraud_F1': test_metrics['f1'],
        'AUC': test_metrics['auc'],
    }])
    df_test.to_excel(writer, sheet_name='Test Results', index=False)
    
    # Sheet3: 测试集各类别统计
    class_stats_list = []
    for cls, stats in test_metrics['class_stats'].items():
        class_stats_list.append({
            'Class': cls,
            'Total': stats['total'],
            'Correct': stats['correct'],
            'Wrong': stats['wrong'],
            'Accuracy': stats['correct'] / stats['total']
        })
    df_class = pd.DataFrame(class_stats_list)
    df_class.to_excel(writer, sheet_name='Class Statistics', index=False)

write_log(f"Results saved to {excel_file}")
write_log("Done!")