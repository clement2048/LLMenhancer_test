import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split


# elliptic数据集划分验证集
def elliptic_random_split(data, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    忽略时间戳，对所有有标签节点进行随机划分。
    Args:
        data: PyG data object
        train_ratio: 训练集比例
        val_ratio: 验证集比例 (剩下的给测试集)
        seed: 随机种子，保证可复现
    """
    # 设置随机种子
    torch.manual_seed(seed)
    
    # 1. 找出所有有标签的节点 (0: Licit, 1: Illicit)
    # data.y == 2 是 Unknown，必须排除
    labeled_mask = (data.y == 0) | (data.y == 1)
    labeled_indices = torch.where(labeled_mask)[0]
    total_labeled = len(labeled_indices)
    
    print(f"Total labeled nodes: {total_labeled}")
    
    # 2. 随机打乱索引 (Ignoring Time)
    perm = torch.randperm(total_labeled)
    shuffled_indices = labeled_indices[perm]
    
    # 3. 计算划分数量
    num_train = int(train_ratio * total_labeled)
    num_val   = int(val_ratio * total_labeled)
    # num_test  = total_labeled - num_train - num_val
    
    # 4. 切分索引
    train_idx = shuffled_indices[:num_train]
    val_idx   = shuffled_indices[num_train : num_train + num_val]
    test_idx  = shuffled_indices[num_train + num_val :]
    
    # 5. 生成 PyG 需要的 Boolean Mask
    # 初始化全为 False
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.val_mask   = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.test_mask  = torch.zeros(data.num_nodes, dtype=torch.bool)
    
    # 赋值
    data.train_mask[train_idx] = True
    data.val_mask[val_idx]     = True
    data.test_mask[test_idx]   = True
    
    # 6. 打印统计信息
    print("-" * 30)
    print(f"Random Split Created (Seed={seed}):")
    print(f"  Train : {len(train_idx)} nodes ({len(train_idx)/total_labeled:.1%})")
    print(f"  Val   : {len(val_idx)} nodes ({len(val_idx)/total_labeled:.1%})")
    print(f"  Test  : {len(test_idx)} nodes ({len(test_idx)/total_labeled:.1%})")
    
    # 检查是否有重叠（理论上不应该有）
    assert (data.train_mask & data.val_mask).sum() == 0
    assert (data.train_mask & data.test_mask).sum() == 0
    assert (data.val_mask & data.test_mask).sum() == 0
    print("-" * 30)
    
    return data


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

"""
终端只显示一行进度条 (含Recall和欺诈类详细预测)
格式: [Epoch 010/200] Loss: 0.4523 | Acc: 95% | F1: 0.85 | AUC: 0.90 | Rec: 0.80 | Fraud(Pred/True): 150/120 | Total Corr: 3000/4000
"""
def print_epoch_progress(epoch, total_epochs, train_res, val_metrics, newline=False):
    tr_loss = train_res.get('loss', 0.0)
    val_acc = val_metrics.get('acc', 0.0)
    
    # 获取 F1, AUC, Recall
    f1 = _get_val(val_metrics, ['f1_illegal'])
    auc = _get_val(val_metrics, ['auc'])
    rec = _get_val(val_metrics, ['recall_illegal'])
    
    # 获取欺诈类(或label=1)的详细统计
    # 获取预测为欺诈的总数 (Pred Count)
    pred_fraud_total = val_metrics.get('pred_label_counts', {}).get(1, 0)
    
    # 获取真实为欺诈且预测正确的数量 (True Positive)
    true_label = val_metrics.get('true_label', {})
    true_fraud_label = true_label.get(1, {}) # 假设 1 是欺诈类
    correct_fraud = true_fraud_label.get('correct', 0)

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



"""
将所有详细数据保存到 Excel
"""
def save_results_to_excel(excel_file, train_history, test_metrics, best_info, hyperparams=None):
   
    os.makedirs(os.path.dirname(excel_file), exist_ok=True)
    
    # 提取关键指标
    auc = _get_val(test_metrics, ['auc'])
    f1 = _get_val(test_metrics, ['f1_illegal'])
    prec = _get_val(test_metrics, ['precision_illegal'])
    rec = _get_val(test_metrics, ['recall_illegal'])
    true_label = test_metrics.get('true_label', {})

    try:
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            # Sheet1: 训练历史 (Loss, Acc, F1 曲线)
            pd.DataFrame(train_history).to_excel(writer, sheet_name='Training History', index=False)
            
            # Sheet2: 最终结果摘要
            summary_data = {
                'Model': best_info.get('model_name'),
                'Illigal_AUC': auc,
                'Illigal_F1': f1,
                'Illigal_Precision': prec,
                'Illigal_Recall': rec,
                'Global_Acc': test_metrics.get('acc'),
                'Total_Nodes': test_metrics.get('total')
            }
            
            # 如果提供了超参数，合并到 Summary
            if hyperparams:
                summary_data.update(hyperparams)

            pd.DataFrame([summary_data]).to_excel(writer, sheet_name='Summary', index=False)
            
            # Sheet3: 详细类别数据 (混淆矩阵)
            if true_label:
                stats_list = []
                for cls, s in true_label.items():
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



