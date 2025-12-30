"""
训练和评估模块
"""
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, recall_score, precision_score
import numpy as np
from models import FocalLoss


def train_epoch(model, data, optimizer, device,
                use_focal_loss=False, use_class_weight=False,
                focal_alpha=0.25, focal_gamma=2.0,
                filter_unknown=True, unknown_class=2):
    """
    训练一个 epoch
    
    Args:
        model: GNN 模型
        data: PyG Data 对象
        optimizer: 优化器
        device: torch 设备
        use_focal_loss: 是否使用 Focal Loss
        use_class_weight: 是否使用类别权重
        focal_alpha: Focal Loss alpha 参数
        focal_gamma: Focal Loss gamma 参数
        filter_unknown: 是否过滤未知类
        unknown_class: 未知类标签
    
    Returns:
        dict: 训练统计信息 (loss, total, correct, wrong)
    """
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    
    # 过滤未知类
    full_train_y = data.y[data.train_mask]
    if filter_unknown:
        valid_train_mask = full_train_y != unknown_class
        train_y = full_train_y[valid_train_mask]
        out_train = out[data.train_mask][valid_train_mask]
    else:
        train_y = full_train_y
        out_train = out[data.train_mask]
    
    # 计算类别权重
    class_weights = None
    if use_class_weight and not use_focal_loss:
        class_counts = torch.bincount(train_y)
        class_weights = torch.sqrt(1.0 / class_counts.float())
        class_weights = class_weights / class_weights.sum() * len(class_counts)
        class_weights = class_weights.to(device)
    
    # 选择损失函数
    if use_focal_loss:
        focal_loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma).to(device)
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
def evaluate(model, data, mask, filter_unknown=True, unknown_class=2):
    """
    评估模型性能
    
    Args:
        model: GNN 模型
        data: PyG Data 对象
        mask: 评估掩码
        filter_unknown: 是否过滤未知类
        unknown_class: 未知类标签
    
    Returns:
        dict: 评估指标字典
    """
    model.eval()
    out_log_prob = model(data.x, data.edge_index)
    out_prob = torch.exp(out_log_prob)
    
    # 过滤未知类
    eval_labels = data.y[mask]
    if filter_unknown:
        valid_mask_local = eval_labels != unknown_class
    else:
        valid_mask_local = torch.ones_like(eval_labels, dtype=torch.bool)
    
    num_classes = out_prob.shape[1]
    if num_classes == 2:
        y_score = out_prob[:, 1][mask][valid_mask_local].cpu().numpy()
    else:
        y_score = out_prob[mask][valid_mask_local].cpu().numpy()
    
    pred = out_log_prob[mask].argmax(dim=1)[valid_mask_local]
    y_true = eval_labels[valid_mask_local].cpu().numpy()
    y_pred = pred.cpu().numpy()
    
    # 计算指标
    global_acc = accuracy_score(y_true, y_pred)
    precision_fraud = precision_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    recall_fraud = recall_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    f1_fraud = f1_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    
    # AUC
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
    
    # 各类别统计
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
    
    # 统计预测类别分布
    pred_normal_count = (y_pred == 0).sum()
    pred_fraud_count = (y_pred == 1).sum()
    
    return {
        'acc': global_acc,
        'precision': precision_fraud,
        'recall': recall_fraud,
        'auc': auc,
        'f1': f1_fraud,
        'total': total,
        'correct': correct,
        'wrong': wrong,
        'pred_normal': int(pred_normal_count),
        'pred_fraud': int(pred_fraud_count),
        'class_stats': class_stats,
    }
