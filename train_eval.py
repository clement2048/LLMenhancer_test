import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, recall_score, precision_score
import numpy as np
from models import FocalLoss
from utils import get_edge_attr


def _count_labels(labels: torch.Tensor):
    """统计二分类标签数量，返回(正常, 异常)。"""
    counts = torch.bincount(labels, minlength=2)
    normal = int(counts[0].item()) if counts.numel() > 0 else 0
    abnormal = int(counts[1].item()) if counts.numel() > 1 else 0
    return normal, abnormal


# 训练epoch
def train_epoch(model, data, optimizer, device,
                use_focal_loss=False, use_class_weight=False,
                focal_alpha=0.25, focal_gamma=2.0,
                class_weights=None):
    model.train()
    optimizer.zero_grad()
    edge_attr = get_edge_attr(data)
    out = model(data.x.double(), data.edge_index, edge_attr)
    train_idx = getattr(data, 'train_mask', None)
    if train_idx is None:
        train_idx = torch.arange(data.num_nodes, device=device)
    else:
        train_idx = train_idx.to(device)
    train_y = data.y[train_idx]
    out_train = out[train_idx]

    # 记录训练集标签分布
    class_counts = torch.bincount(train_y, minlength=max(2, out.shape[1]))
    train_normal = int(class_counts[0].item()) if class_counts.numel() > 0 else 0
    train_abnormal = int(class_counts[1].item()) if class_counts.numel() > 1 else 0

    # 计算类别权重
    # class_weights 可以在外部传入
    if class_weights is None and use_class_weight and not use_focal_loss:
        safe_counts = class_counts.clone()
        safe_counts[safe_counts == 0] = 1
        class_weights = torch.sqrt(1.0 / safe_counts.float())
        class_weights = class_weights / class_weights.sum() * len(safe_counts)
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
        'wrong': total - correct,
        'label_normal': train_normal,
        'label_abnormal': train_abnormal,
        'class_counts': class_counts.cpu().tolist(),
    }



# 评估模型性能
@torch.no_grad()
def evaluate_elliptic(model, data, mask, filter_unknown=True, unknown_class=2):
    model.eval()
    # 获取边属性
    edge_attr = getattr(data, 'edge_attr', None)
    if edge_attr is not None:
        edge_attr = edge_attr.to(dtype=data.x.dtype, device=data.x.device)
        print("Edge attributes found for evaluation.")
    out_log_prob = model(data.x, data.edge_index, edge_attr)
    out_prob = torch.exp(out_log_prob)
    if mask is None:
        idx = torch.arange(data.num_nodes, device=data.x.device)
    else:
        idx = mask.to(data.x.device)
    
    # 过滤未知类
    num_classes = out_prob.shape[1]
    eval_labels = data.y[idx]
    if filter_unknown:
        valid_mask_local = eval_labels != unknown_class # 过滤掉未知类
        y_score = out_prob[idx, 1][valid_mask_local].cpu().numpy()
    else:
        valid_mask_local = torch.ones_like(eval_labels, dtype=torch.bool)
        # 如果不过滤，则保留多分类逻辑
        if num_classes == 2:
             y_score = out_prob[idx, 1][valid_mask_local].cpu().numpy()
        else:
             y_score = out_prob[idx][valid_mask_local].cpu().numpy()
    
    pred = out_log_prob[idx].argmax(dim=1)[valid_mask_local]
    y_true = eval_labels[valid_mask_local].cpu().numpy()
    y_pred = pred.cpu().numpy()


    # num_classes = out_prob.shape[1]
    # if num_classes == 2:
    #     y_score = out_prob[idx, 1][valid_mask_local].cpu().numpy()
    # else:
    #     y_score = out_prob[idx][valid_mask_local].cpu().numpy()
    
    # pred = out_log_prob[idx].argmax(dim=1)[valid_mask_local]
    # y_true = eval_labels[valid_mask_local].cpu().numpy()
    # y_pred = pred.cpu().numpy()

    # 记录验证/测试集真实标签分布
    val_normal, val_abnormal = _count_labels(torch.as_tensor(y_true))
    
    # 计算指标
    global_acc = accuracy_score(y_true, y_pred)
    precision_fraud = precision_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    recall_fraud = recall_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    f1_fraud = f1_score(y_true, y_pred, pos_label=1, average='binary', zero_division=0)
    print("num_classes:", num_classes)
    # AUC
    # try:
    #     if num_classes == 2:
    #         auc = roc_auc_score(y_true, y_score)
    #     else:
    #         auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    # except ValueError:
    #     auc = float('nan')
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError as e:
        print(f"AUC Error: {e}") # 打印错误以便调试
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
        'label_normal': val_normal,
        'label_abnormal': val_abnormal,
    }

# 针对多类别 Dgraph 数据的评估函数
def evaluate_dgraph_attr(model, data, mask):
    model.eval()
    # 获取边属性
    edge_attr = getattr(data, 'edge_attr', None)
    if edge_attr is not None:
        edge_attr = edge_attr.to(dtype=data.x.dtype, device=data.x.device)
    out_log_prob = model(data.x, data.edge_index, edge_attr)
    out_prob = torch.exp(out_log_prob)

    idx = mask.to(data.x.device)

    if idx.numel() == 0:
        print("接收到空节点")

    logits_sel = out_log_prob[idx]
    prob_sel = out_prob[idx]
    labels_sel = data.y[idx]

    num_classes = prob_sel.shape[1]
    pred = logits_sel.argmax(dim=1)

    y_true = labels_sel.cpu().numpy()
    y_pred = pred.cpu().numpy()

    # AUC（多分类使用 OVR 宏平均）
    try:
        if num_classes == 2:
            y_score = prob_sel[:, 1].cpu().numpy()
            auc = roc_auc_score(y_true, y_score)
        else:
            y_score = prob_sel.detach().cpu().numpy()
            auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    except ValueError:
        auc = float('nan')

    acc = accuracy_score(y_true, y_pred)
    # 针对违法/欺诈类（标签=1）的一对多指标
    y_true_illegal = (y_true == 1).astype(int)
    y_pred_illegal = (y_pred == 1).astype(int)
    precision_illegal = precision_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)
    recall_illegal = recall_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)
    f1_illegal = f1_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)

    # 每类统计
    class_stats = {}
    uniq = np.unique(y_true)
    for cls in uniq:
        cls_mask = (y_true == cls)
        cls_total = int(cls_mask.sum())
        cls_correct = int(((y_pred == y_true) & cls_mask).sum())
        class_stats[int(cls)] = {
            'total': cls_total,
            'correct': cls_correct,
            'wrong': cls_total - cls_correct,
        }

    pred_counts = {}
    uniq_pred, cnt_pred = np.unique(y_pred, return_counts=True)
    for u, c in zip(uniq_pred.tolist(), cnt_pred.tolist()):
        pred_counts[int(u)] = int(c)

    label_counts = {}
    uniq_lbl, cnt_lbl = np.unique(y_true, return_counts=True)
    for u, c in zip(uniq_lbl.tolist(), cnt_lbl.tolist()):
        label_counts[int(u)] = int(c)

    total = len(y_true)
    correct = int((y_pred == y_true).sum())
    wrong = total - correct

    return {
        'acc': acc,
        'precision_illegal': precision_illegal,
        'recall_illegal': recall_illegal,
        'f1_illegal': f1_illegal,
        'auc': auc,
        'total': total,
        'correct': correct,
        'wrong': wrong,
        'pred_counts': pred_counts,
        'class_stats': class_stats,
        'label_counts': label_counts,
    }




# 针对多类别 Dgraph 数据的评估函数
def evaluate_dgraph(model, data, mask):
    model.eval()
    out_log_prob = model(data.x, data.edge_index)
    out_prob = torch.exp(out_log_prob)

    idx = mask.to(data.x.device)

    if idx.numel() == 0:
        print("接收到空节点")

    logits_sel = out_log_prob[idx]
    prob_sel = out_prob[idx]
    labels_sel = data.y[idx]

    num_classes = prob_sel.shape[1]
    pred = logits_sel.argmax(dim=1)

    y_true = labels_sel.cpu().numpy()
    y_pred = pred.cpu().numpy()

    # AUC
    try:
        y_score = prob_sel.detach().cpu().numpy()
        auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    except ValueError:
        auc = float('nan')

    acc = accuracy_score(y_true, y_pred)
    # 针对违法/欺诈类（标签=1）的一对多指标
    y_true_illegal = (y_true == 1).astype(int)
    y_pred_illegal = (y_pred == 1).astype(int)
    precision_illegal = precision_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)
    recall_illegal = recall_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)
    f1_illegal = f1_score(y_true_illegal, y_pred_illegal, pos_label=1, zero_division=0)

    # 每类统计
    class_stats = {}
    uniq = np.unique(y_true)
    for cls in uniq:
        cls_mask = (y_true == cls)
        cls_total = int(cls_mask.sum())
        cls_correct = int(((y_pred == y_true) & cls_mask).sum())
        class_stats[int(cls)] = {
            'total': cls_total,
            'correct': cls_correct,
            'wrong': cls_total - cls_correct,
        }

    pred_counts = {}
    uniq_pred, cnt_pred = np.unique(y_pred, return_counts=True)
    for u, c in zip(uniq_pred.tolist(), cnt_pred.tolist()):
        pred_counts[int(u)] = int(c)

    pred_label_counts = {}
    uniq_lbl, cnt_lbl = np.unique(y_pred, return_counts=True)
    for u, c in zip(uniq_lbl.tolist(), cnt_lbl.tolist()):
        pred_label_counts[int(u)] = int(c)

    total = len(y_true)
    correct = int((y_pred == y_true).sum())

    return {
        'acc': acc,
        'precision_illegal': precision_illegal,
        'recall_illegal': recall_illegal,
        'f1_illegal': f1_illegal,
        'auc': auc,
        'total': total,
        'correct': correct,
        'wrong':  total - correct,
        'pred_counts': pred_counts,
        'class_stats': class_stats,
        'pred_label_counts': pred_label_counts,
    }