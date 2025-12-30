"""
数据集处理模块 - 加载数据集、创建掩码、数据增强
"""
import torch
import numpy as np
from torch_geometric.datasets import DGraphFin, EllipticBitcoinDataset
from typing import Tuple

def load_dataset(dataset_name: str, dataset_roots: dict):
    """
    加载指定的图数据集
    
    Args:
        dataset_name: 数据集名称 ('dgraphfin' 或 'elliptic')
        dataset_roots: 数据集根目录字典
    
    Returns:
        dataset: PyG 数据集对象
    """
    name = dataset_name.lower()
    if name not in dataset_roots:
        raise ValueError(f"Unknown dataset {dataset_name}, choose from {list(dataset_roots.keys())}")
    
    root = dataset_roots[name]
    if name == 'dgraphfin':
        ds = DGraphFin(root=root)
    elif name == 'elliptic':
        ds = EllipticBitcoinDataset(root=root)
    else:
        raise ValueError(f"Unsupported dataset {dataset_name}")
    
    return ds


def ensure_masks(data, 
                 dataset_name: str,
                 device,
                 val_ratio: float = 0.10,
                 seed: int = 42,
                 filter_unknown: bool = True,
                 unknown_class: int = 2,
                 log_fn=None) -> torch.Tensor:
    """
    确保数据上存在 train/val/test 掩码
    
    Args:
        data: PyG Data 对象
        dataset_name: 数据集名称
        device: torch 设备
        val_ratio: 验证集比例
        seed: 随机种子
        filter_unknown: 是否过滤未知类
        unknown_class: 未知类标签值
        log_fn: 日志函数
    
    Returns:
        data: 添加了掩码的 Data 对象
    """
    gen = np.random.default_rng(seed)
    
    def log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)
    
    # 检查是否存在掩码
    has_train = hasattr(data, 'train_mask') and data.train_mask is not None
    has_val = hasattr(data, 'val_mask') and getattr(data, 'val_mask', None) is not None
    has_test = hasattr(data, 'test_mask') and data.test_mask is not None
    
    # 若已存在 train/test，但缺少 val，则从 train 划分
    if has_train and has_test and not has_val:
        train_idx = data.train_mask.nonzero(as_tuple=True)[0].cpu().numpy()
        if len(train_idx) > 0 and val_ratio > 0:
            val_size = max(1, int(len(train_idx) * val_ratio))
            val_sel = gen.choice(train_idx, size=val_size, replace=False)
            val_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
            val_mask[val_sel] = True
            
            new_train_mask = data.train_mask.clone()
            new_train_mask[val_sel] = False
            data.train_mask = new_train_mask
            data.val_mask = val_mask
            log(f"Created val_mask from train: {int(val_mask.sum().item()):,}")
        else:
            data.val_mask = data.test_mask.clone() if has_test else None
            log("No train samples for val split; using test as val.")
    
    # 若缺少任何掩码，则从头分层划分
    if not (has_train and has_test):
        log(f"{dataset_name} dataset: creating stratified splits...")
        
        y = data.y.cpu().numpy()
        known_mask = np.ones_like(y, dtype=bool)
        if filter_unknown:
            known_mask = y != unknown_class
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
            # 70/10/20 分布
            n_train = int(n * 0.7)
            n_val = int(n * 0.1)
            n_test = n - n_train - n_val
            perm = gen.permutation(cls_indices)
            train_sel.append(perm[:n_train])
            val_sel.append(perm[n_train:n_train + n_val])
            test_sel.append(perm[n_train + n_val:])
        
        # 合并所有类别的索引
        train_sel = np.concatenate(train_sel) if len(train_sel) else np.array([], dtype=int)
        val_sel = np.concatenate(val_sel) if len(val_sel) else np.array([], dtype=int)
        test_sel = np.concatenate(test_sel) if len(test_sel) else np.array([], dtype=int)
        
        # 创建掩码
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        val_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        train_mask[torch.tensor(train_sel, device=device)] = True
        val_mask[torch.tensor(val_sel, device=device)] = True
        test_mask[torch.tensor(test_sel, device=device)] = True
        
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        
        log(
            f"Created stratified splits -> Train: {int(train_mask.sum().item()):,}, "
            f"Val: {int(val_mask.sum().item()):,}, Test: {int(test_mask.sum().item()):,}"
        )
    
    return data


def log_dataset_info(data, dataset, log_fn=None):
    """
    记录数据集基本信息
    
    Args:
        data: PyG Data 对象
        dataset: PyG Dataset 对象
        log_fn: 日志函数
    """
    def log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)
    
    log(f"Nodes: {data.num_nodes:,}, Edges: {data.num_edges:,}")
    log(f"Features: {data.x.shape[1]}, Classes: {dataset.num_classes}")
    log(f"Train mask: {data.train_mask.sum().item():,}")
    
    val_mask = getattr(data, 'val_mask', None)
    if val_mask is not None:
        log(f"Valid mask: {val_mask.sum().item():,}")
    else:
        log("Valid mask: N/A")
    
    test_mask = getattr(data, 'test_mask', None)
    if test_mask is not None:
        log(f"Test mask: {test_mask.sum().item():,}")
    else:
        log("Test mask: N/A")
