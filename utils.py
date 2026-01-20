import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
# --- 极简工具函数 ---



def split_val_from_train_and_save(data, save_path, val_ratio=0.2, seed=42):
    """
    仅从现有的 train_mask 中划分出验证集，test_mask 保持不变。
    """
    print(f"正在从训练集中划分验证集... (Seed={seed}, Val Ratio={val_ratio})")
    
    # 固定随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 1. 获取当前被标记为训练的节点索引
    # 注意：这里前提是 data.train_mask 已经是布尔类型
    if not hasattr(data, 'train_mask') or data.train_mask is None:
        raise ValueError("数据对象中缺少 train_mask，无法从中划分验证集！")

    # 获取所有当前训练节点的索引
    current_train_indices = torch.where(data.train_mask)[0].cpu().numpy()
    current_train_labels = data.y[current_train_indices].cpu().numpy()
    
    print(f"原始训练集数量: {len(current_train_indices)}")
    
    # 2. 从训练集中切分出验证集
    # stratify 保证欺诈样本在训练和验证集中比例一致
    train_idx, val_idx = train_test_split(
        current_train_indices,
        test_size=val_ratio,
        stratify=current_train_labels,
        random_state=seed
    )
    
    # 3. 更新 Mask
    # 先重置 train_mask (设为全False，稍后只把新的 train_idx 设为 True)
    # 注意：我们必须保持 tensor 的 device 和 dtype 一致
    new_train_mask = torch.zeros_like(data.train_mask)
    new_val_mask = torch.zeros_like(data.train_mask)
    
    # 赋值
    new_train_mask[train_idx] = True
    new_val_mask[val_idx] = True
    
    # 更新 data 对象
    data.train_mask = new_train_mask
    data.val_mask = new_val_mask
    
    # test_mask 保持不变 (如果原数据有的话)
    if not hasattr(data, 'test_mask') or data.test_mask is None:
        print("警告: 原数据没有 test_mask")
    
    # 4. 打印统计
    y_full = data.y.cpu().numpy()
    print("-" * 30)
    print(f"划分后 Train 数量: {len(train_idx)} | 欺诈比例: {y_full[train_idx].sum()/len(train_idx):.2%}")
    print(f"划分后 Val   数量: {len(val_idx)} | 欺诈比例: {y_full[val_idx].sum()/len(val_idx):.2%}")
    if hasattr(data, 'test_mask') and data.test_mask is not None:
         test_count = data.test_mask.sum().item()
         print(f"保持   Test  数量: {test_count}")
    print("-" * 30)

    # 5. 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(data, save_path)
    print(f"✓ 带有验证集的数据已保存至: {save_path}")
    
    return data




def get_edge_attr(data):
    """通用获取边属性方法"""
    edge_attr = getattr(data, 'edge_attr', None)
    if edge_attr is not None:
        return edge_attr.to(dtype=data.x.dtype, device=data.x.device)
    return None

def _get_val(metrics, keys, default=float('nan')):
    """智能获取指标值 (兼容不同命名习惯)"""
    if isinstance(keys, str): keys = [keys]
    for k in keys:
        if k in metrics: return metrics[k]
    return default

def print_epoch_progress(epoch, total_epochs, train_res, val_metrics, newline=False):
    """
    终端只显示一行进度条 (含Recall和欺诈类详细预测)
    格式: [Epoch 010/200] Loss: 0.4523 | Acc: 95% | F1: 0.85 | AUC: 0.90 | Rec: 0.80 | Fraud(Pred/True): 150/120 | Total Corr: 3000/4000
    """
    tr_loss = train_res.get('loss', 0.0)
    val_acc = val_metrics.get('acc', 0.0)
    
    # 自动获取 F1, AUC, Recall
    f1 = _get_val(val_metrics, ['f1', 'f1_illegal'])
    auc = _get_val(val_metrics, ['auc'])
    rec = _get_val(val_metrics, ['recall', 'recall_illegal'])
    
    # 获取欺诈类(或label=1)的详细统计
    # 获取预测为欺诈的总数 (Pred Count)
    pred_fraud_total = val_metrics.get('pred_fraud')
    if pred_fraud_total is None:
        # 兼容 evaluate_dgraph 的返回格式
        pred_counts = val_metrics.get('pred_counts', {})
        pred_fraud_total = pred_counts.get(1, 0)
    
    # 获取真实为欺诈且预测正确的数量 (True Positive)
    class_stats = val_metrics.get('class_stats', {})
    fraud_stats = class_stats.get(1, {}) # 假设 1 是欺诈类
    correct_fraud = fraud_stats.get('correct', 0)
    
    # 如果 class_stats 结构不同(dataset_utils里定义的)，尝试用 TP
    if not correct_fraud and 'tp' in fraud_stats:
        correct_fraud = fraud_stats['tp']
        
    # 如果没有 class_stats, 尝试直接从 val_metrics 找 (兼容旧代码逻辑)
    if not correct_fraud:
        # 有时 metrics 直接带有 'tp' 或类似字段，视具体实现而定
        # 这里做一个简单的回退显示
        pass

    # 获取总体正确预测数
    total_correct = val_metrics.get('correct', 0)
    total_samples = val_metrics.get('total', 0)

    # 构造消息
    msg = (f"[Epoch {epoch:03d}/{total_epochs}] "
           f"Loss:{tr_loss:.4f} | "
           f"Acc:{val_acc:.2%} | "
           f"F1:{f1:.4f} | "
           f"AUC:{auc:.4f} | "
           f"Rec:{rec:.4f} | "
           f"Fraud(Pred/Corr): {pred_fraud_total}/{correct_fraud} | "
           f"Total Corr: {total_correct}/{total_samples}")

    if newline:
        print(msg)
    else:
        # 使用 \r 实现单行刷新
        print(f"\r{msg}      ", end="", flush=True)

def save_results_to_excel(excel_file, train_history, test_metrics, best_info, hyperparams=None):
    """
    将所有详细数据保存到 Excel
    """
    os.makedirs(os.path.dirname(excel_file), exist_ok=True)
    
    # 提取关键指标
    auc = _get_val(test_metrics, ['auc'])
    f1 = _get_val(test_metrics, ['f1', 'f1_illegal'])
    prec = _get_val(test_metrics, ['precision', 'precision_illegal'])
    rec = _get_val(test_metrics, ['recall', 'recall_illegal'])
    class_stats = test_metrics.get('class_stats', {})

    try:
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            # Sheet1: 训练历史 (Loss, Acc, F1 曲线)
            pd.DataFrame(train_history).to_excel(writer, sheet_name='Training History', index=False)
            
            # Sheet2: 最终结果摘要
            summary_data = {
                'Model': best_info.get('model_name'),
                'Best_Epoch': best_info.get('epoch'),
                'Best_Val_Score': best_info.get('val_score'),
                'Test_AUC': auc,
                'Test_F1': f1,
                'Test_Precision': prec,
                'Test_Recall': rec,
                'Global_Acc': test_metrics.get('acc'),
                'Total_Nodes': test_metrics.get('total')
            }
            
            # 如果提供了超参数，合并到 Summary
            if hyperparams:
                summary_data.update(hyperparams)

            pd.DataFrame([summary_data]).to_excel(writer, sheet_name='Summary', index=False)
            
            # Sheet3: 详细类别数据 (混淆矩阵)
            if class_stats:
                stats_list = []
                for cls, s in class_stats.items():
                    row = {'Class': cls, **s}
                    stats_list.append(row)
                pd.DataFrame(stats_list).to_excel(writer, sheet_name='Detailed Stats', index=False)
                
        print(f"\n[Success] 结果已保存至: {excel_file}")
        
    except Exception as e:
        print(f"\n[Error] Excel保存失败: {e}")

# --- 占位符 (防止旧代码报错，直到你修改完所有文件) ---
def create_log_function(log_file): return lambda x: None
def log_training_metrics(*args, **kwargs): pass
def log_training_metrics_dgraph(*args, **kwargs): pass
def log_test_results(*args, **kwargs): pass
def log_test_results_dgraph(*args, **kwargs): pass
def write_log(msg): print(msg) # Simple print fallback



