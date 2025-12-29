import os
import torch
import pandas as pd
from datetime import datetime

# 放在所有 torch.load 调用前
_original_load = torch.load
def _patched_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_load(f, *args, **kwargs)
torch.load = _patched_load

import torch.nn.functional as F
from torch_geometric.datasets import DGraphFin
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

write_log(f"Using device: {DEVICE}")
write_log(f"Log file: {log_file}")

# ============ 加载数据集 ============
write_log("Loading DGraphFin dataset...")
dataset = DGraphFin(root='./dataset/DgraphFin/')
data = dataset[0].to(DEVICE)

write_log(f"Nodes: {data.num_nodes:,}, Edges: {data.num_edges:,}")
write_log(f"Features: {data.x.shape[1]}, Classes: {dataset.num_classes}")
write_log(f"Train mask: {data.train_mask.sum().item():,}")
write_log(f"Valid mask: {data.val_mask.sum().item():,}")
write_log(f"Test mask: {data.test_mask.sum().item():,}")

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

def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    
    # 计算类别权重（与样本数成反比）
    train_y = data.y[data.train_mask]
    class_counts = torch.bincount(train_y)
    class_weights = 1.0 / class_counts.float()
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights = class_weights.to(DEVICE)
    
    # 使用加权损失
    loss = F.nll_loss(out[data.train_mask], train_y, weight=class_weights)
    loss.backward()
    optimizer.step()
    
    # 统计训练集预测情况
    with torch.no_grad():
        pred = out[data.train_mask].argmax(dim=1)
        y_true = data.y[data.train_mask]
        correct = (pred == y_true).sum().item()
        total = data.train_mask.sum().item()
        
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

    num_classes = out_prob.shape[1]
    if num_classes == 2:
        y_score = out_prob[:, 1][mask].cpu().numpy()  # 欺诈类概率
    else:
        y_score = out_prob[mask].cpu().numpy()

    pred = out_log_prob[mask].argmax(dim=1) # 预测类别
    y_true = data.y[mask].cpu().numpy()     # 真实标签
    y_pred = pred.cpu().numpy()             # 计算指标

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

model_enhanced = GNNModel(
    in_channels=enhanced_x.shape[1],
    hidden_channels=128,
    out_channels=dataset.num_classes
).to(DEVICE)
optimizer = torch.optim.Adam(model_enhanced.parameters(), lr=LR)

# 记录训练过程
train_history = []
best_val_f1 = 0

for epoch in range(1, EPOCHS + 1):
    train_result = train_epoch(model_enhanced, data_enhanced, optimizer)
    if epoch % 10 == 0:
        val_metrics = evaluate(model_enhanced, data_enhanced, data.val_mask)
        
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
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save(model_enhanced.state_dict(), 'enhanced_best.pth')

model_enhanced.load_state_dict(torch.load('enhanced_best.pth'))
test_metrics = evaluate(model_enhanced, data_enhanced, data.test_mask)

write_log("\n=== Final Test Results ===")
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