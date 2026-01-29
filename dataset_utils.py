import torch
import os
import numpy as np
from torch_geometric.datasets import DGraphFin, EllipticBitcoinDataset
from typing import Tuple
from torch_geometric.data import Data



# 加载npz文件函数
def load_npz(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f'NPZ 文件不存在: {path}')
    try:
        npz = np.load(path, allow_pickle=False)
    except(ValueError, TypeError) as e:
        print(f"警告: 文件可能包含对象数组或需要 pickle，改用 allow_pickle=True 加载。原因: {e}")
        npz = np.load(path, allow_pickle=True)
    print(f"成功加载 {path}")
    print(f"文件包含的键: {list(npz.files)}")
    return npz



# 加载指定的图数据集Returns:dataset: PyG 数据集对象  
def load_dataset(dataset_name: str, dataset_roots: dict):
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

# 加载指定的图数据集Returns:dataset: PyG 数据集对象
def load_elliptic_dataset(dataset_name: str, dataset_roots: dict):
    name = dataset_name.lower()
    if name not in dataset_roots:
        raise ValueError(f"Unknown dataset {dataset_name}, choose from {list(dataset_roots.keys())}")
    root = dataset_roots[name]
    ds = EllipticBitcoinDataset(root=root)
    return ds



# 确保数据上存在 train/val/test 掩码,Returns:data: 添加了掩码的 Data 对象
def ensure_masks(data, 
                 dataset_name: str,
                 device,
                 val_ratio: float = 0.10,
                 seed: int = 42,
                 filter_unknown: bool = True,
                 unknown_class: int = 2,
                 log_fn=None) -> torch.Tensor:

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




# ============ 加载已划分的数据集 ============
# def load_npz_as_pyg(path: str, device):
#     npz = np.load(path, allow_pickle=False)
#     x = torch.tensor(npz['x'], dtype=torch.double, device=device)
#     edge_index = torch.tensor(npz['edge_index'], dtype=torch.long, device=device)
#     if edge_index.dim() != 2 or edge_index.shape[0] != 2:
#         edge_index = edge_index.t().contiguous()
#     y = torch.tensor(npz['y'], dtype=torch.long, device=device)
#     if y.dim() > 1:
#         y = y.view(-1)
#     data = Data(x=x, edge_index=edge_index, y=y)

#     # 附加边属性：优先使用 edge_attr，如果不存在则使用 edge_type 与 edge_timestamp
#     if 'edge_attr' in npz.files:
#         ea = npz['edge_attr']
#         edge_attr = torch.tensor(ea, dtype=torch.double, device=device)
#         if edge_attr.dim() == 1:
#             edge_attr = edge_attr.view(-1, 1)
#         data.edge_attr = edge_attr
#     else:
#         # 如果没有 edge_attr，则分别加载 edge_type 与 edge_timestamp
#         if 'edge_type' in npz.files:
#             et = npz['edge_type']
#             edge_type = torch.tensor(et, dtype=torch.long, device=device)
#             if edge_type.dim() == 1:
#                 edge_type = edge_type.view(-1, 1)
#             elif edge_type.dim() == 2 and edge_type.shape[1] == 1:
#                 edge_type = edge_type.contiguous()
#             data.edge_type = edge_type
#         if 'edge_timestamp' in npz.files:
#             ts = npz['edge_timestamp']
#             edge_timestamp = torch.tensor(ts, dtype=torch.long, device=device)
#             if edge_timestamp.dim() == 1:
#                 edge_timestamp = edge_timestamp.view(-1, 1)
#             elif edge_timestamp.dim() == 2 and edge_timestamp.shape[1] == 1:
#                 edge_timestamp = edge_timestamp.contiguous()
#             data.edge_timestamp = edge_timestamp

#     # 加载掩码
#     for key in ['train_mask', 'val_mask', 'test_mask']:
#         if key in npz.files:
#             raw = npz[key]
#             idx = torch.tensor(raw, dtype=torch.long, device=device).view(-1)
#             setattr(data, key, idx)

#     # 检查掩码是否加载成功
#     if hasattr(data, 'train_mask') and data.train_mask is not None:
#         print(f"Training nodes: {len(data.train_mask):,}")
#     if hasattr(data, 'val_mask') and data.val_mask is not None:
#         print(f"Validation nodes: {len(data.val_mask):,}")
#     if hasattr(data, 'test_mask') and data.test_mask is not None:
#         print(f"Test nodes: {len(data.test_mask):,}")
#     return data



def load_npz_as_pyg(path: str, device):
    print(f"Loading data from {path} to {device}...")
    npz = np.load(path, allow_pickle=False)
    
    # 1. 优化：使用 float (float32) 而非 double (float64) 以节省一半显存
    x = torch.tensor(npz['x'], dtype=torch.float, device=device)
    
    edge_index = torch.tensor(npz['edge_index'], dtype=torch.long, device=device)
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        edge_index = edge_index.t().contiguous()
        
    y = torch.tensor(npz['y'], dtype=torch.long, device=device)
    if y.dim() > 1:
        y = y.view(-1)
        
    data = Data(x=x, edge_index=edge_index, y=y)

    # 2. 关键修改：加载节点时间属性 (用于物理模型)
    # 优先加载归一化后的时间，如果没有则加载原始时间戳
    if 'node_time_norm' in npz.files:
        print("Found 'node_time_norm', loading as data.node_time...")
        # 确保形状是 [N, 1] 以便后续计算
        nt = torch.tensor(npz['node_time_norm'], dtype=torch.float, device=device)
        data.node_time = nt.view(-1, 1)
        
    elif 'node_timestamp' in npz.files:
        print("Found 'node_timestamp' (un-normalized)...")
        nt = torch.tensor(npz['node_timestamp'], dtype=torch.float, device=device)
        # 如果没有归一化，建议在这里做个简单的处理，或者后续在模型里处理
        # 这里为了安全，先加载进去
        data.node_timestamp = nt.view(-1, 1)
        # 简单的自动归一化兜底
        t_min = nt.min()
        t_max = nt.max()
        data.node_time = (nt - t_min) / (t_max - t_min + 1e-5) + 1.0
        data.node_time = data.node_time.view(-1, 1)

    # 3. 边属性加载 (优化为 float32)
    if 'edge_attr' in npz.files:
        ea = npz['edge_attr']
        edge_attr = torch.tensor(ea, dtype=torch.float, device=device) # float32
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        data.edge_attr = edge_attr
    else:
        if 'edge_type' in npz.files:
            et = npz['edge_type']
            edge_type = torch.tensor(et, dtype=torch.long, device=device)
            if edge_type.dim() == 1:
                edge_type = edge_type.view(-1, 1)
            data.edge_type = edge_type
            
        if 'edge_timestamp' in npz.files:
            ts = npz['edge_timestamp']
            edge_timestamp = torch.tensor(ts, dtype=torch.long, device=device)
            if edge_timestamp.dim() == 1:
                edge_timestamp = edge_timestamp.view(-1, 1)
            data.edge_timestamp = edge_timestamp

    # 4. 加载掩码 (兼容索引数组和布尔掩码)
    for key in ['train_mask', 'val_mask', 'test_mask']:
        if key in npz.files:
            raw = npz[key]
            # 简单判断：如果是 bool 类型，直接加载；如果是 int/long，视为索引
            if raw.dtype == bool or raw.dtype == np.bool_:
                print("检测到掩码为布尔类型，加载为布尔掩码。")
                mask = torch.tensor(raw, dtype=torch.bool, device=device)
                setattr(data, key, mask)
            else:
                # 索引转掩码 (为了 PyG 标准化) 或 保持索引 (NeighborLoader 更喜欢索引)
                # 你的代码后续使用的是 NeighborLoader 接受 input_nodes，所以保持索引是没问题的
                # 但为了 data.train_mask 的通用性，通常建议转为 mask，或者明确这是一个 idx
                print("检测到掩码为索引类型，加载为索引列表。")
                idx = torch.tensor(raw, dtype=torch.long, device=device).view(-1)
                setattr(data, key, idx)

    # 打印统计
    if hasattr(data, 'train_mask'):
        print(f"Training nodes: {len(data.train_mask):,}")
    if hasattr(data, 'val_mask'):
        print(f"Validation nodes: {len(data.val_mask):,}")
    if hasattr(data, 'test_mask'):
        print(f"Test nodes: {len(data.test_mask):,}")
        
    return data



# 参考了统计npz信息的方法，这里写一个统计data信息的函数
def analyze_pyg_data(data):
    # 基本信息
    print(f"\n数据概览：")
    print(f"  节点数: {data.num_nodes:,}")
    print(f"  边数: {data.num_edges:,}")
    print(f"  特征维度: {data.num_features}")

    print(f"\n【x】")
    print(f"  形状: {tuple(data.x.shape)}")
    print(f"  数据类型: {data.x.dtype}")

    y = data.y
    if y.dim() > 1:
        y = y.view(-1)
    print(f"\n【y】")
    print(f"  形状: {tuple(y.shape)}")
    print(f"  数据类型: {y.dtype}")
    uniq, cnt = torch.unique(y, return_counts=True)
    print(f"  类别数: {int(uniq.numel())}")
    print(f"  标签分布:")
    total_y = y.numel()
    for u, c in zip(uniq.tolist(), cnt.tolist()):
        pct = c / total_y * 100
        print(f"    类别 {int(u)}: {c:,} 个 ({pct:.2f}%)")

    # edge_index
    print(f"\n【edge_index】")
    ei = data.edge_index
    print(f"  形状: {tuple(ei.shape)}")
    print(f"  数据类型: {ei.dtype}")
    if ei.dim() == 2 and ei.shape[0] == 2:
        print(f"  边数: {ei.shape[1]:,}")
    else:
        print("  说明: 非标准形状，期望 (2, E)")

    # 边属性
    if hasattr(data, 'edge_type'):
        et = data.edge_type
        print(f"\n【edge_type】")
        print(f"  形状: {tuple(et.shape)}")
        print(f"  数据类型: {et.dtype}")
    if hasattr(data, 'edge_timestamp'):
        ts = data.edge_timestamp
        if ts is not None:
            print(f"\n【edge_timestamp】")
            print(f"  形状: {tuple(ts.shape)}")
            print(f"  数据类型: {ts.dtype}")
    if hasattr(data, 'edge_attr'):
        ts = data.edge_attr
        if ts is not None:
            print(f"\n【edge_attr】")
            print(f"  形状: {tuple(ts.shape)}")
            print(f"  数据类型: {ts.dtype}")

    # 掩码（索引列表）
    def report_split(idx_tensor, name):
        print(f"\n【{name}】")
        if idx_tensor is None:
            print("  说明: 不存在")
            return
        if isinstance(idx_tensor, torch.Tensor) and idx_tensor.dtype == torch.bool:
            idx_list = torch.nonzero(idx_tensor, as_tuple=False).view(-1)
            print(f"  类型: 布尔掩码 (True 数量: {idx_list.numel():,})")
        else:
            idx_list = idx_tensor.view(-1)
            print(f"  类型: 索引列表 (长度: {idx_list.numel():,})")
        # 标签分布（在该子集内）
        sub_labels = y[idx_list]
        su, sc = torch.unique(sub_labels, return_counts=True)
        print(f"  标签分布:")
        for u, c in zip(su.tolist(), sc.tolist()):
            pct = c / idx_list.numel() * 100 if idx_list.numel() > 0 else 0.0
            print(f"    类别 {int(u)}: {c:,} 个 ({pct:.2f}%)")

    report_split(getattr(data, 'train_mask', None), 'train_mask')
    report_split(getattr(data, 'val_mask', None), 'val_mask')
    report_split(getattr(data, 'test_mask', None), 'test_mask')
