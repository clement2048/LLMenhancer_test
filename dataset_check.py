import torch
from torch_geometric.data import Data
import numpy as np

torch.serialization.add_safe_globals([Data])
obj = torch.load("dataset/DgraphFin/processed/data.pt", map_location="cpu", weights_only=False)
data = obj if isinstance(obj, Data) else obj[0]

# 查看 mask 的内容
print(f"train_mask shape: {data.train_mask.shape}")
print(f"train_mask dtype: {data.train_mask.dtype}")
print(f"train_mask 中 True 的个数: {data.train_mask.sum()}")

# 用 mask 提取对应节点
train_nodes = data.x[data.train_mask]  # 训练集节点特征
train_labels = data.y[data.train_mask]  # 训练集标签

# 查看各集合的节点数
print(f"\n=== 数据集划分 ===")
print(f"训练节点数: {data.train_mask.sum().item()}")
print(f"验证节点数: {data.val_mask.sum().item()}")
print(f"测试节点数: {data.test_mask.sum().item()}")

# 验证节点无重叠
all_masks = data.train_mask | data.val_mask | data.test_mask
print(f"所有节点被覆盖: {all_masks.sum().item() == data.num_nodes}")

# ============ 查看类别信息 ============
print(f"\n=== 类别信息 ===")
print(f"标签张量形状: {data.y.shape}")
print(f"标签数据类型: {data.y.dtype}")

# 获取所有唯一类别
unique_classes = torch.unique(data.y)
print(f"类别列表: {unique_classes.tolist()}")
print(f"类别数量: {len(unique_classes)}")

# 各类别的节点数
print(f"\n=== 全局类别分布 ===")
for cls in unique_classes:
    count = (data.y == cls).sum().item()
    percentage = count / len(data.y) * 100
    print(f"类别 {cls.item()}: {count:,} 个节点 ({percentage:.2f}%)")

# 各类别在训练集中的分布
print(f"\n=== 训练集类别分布 ===")
train_y = data.y[data.train_mask]
for cls in unique_classes:
    count = (train_y == cls).sum().item()
    percentage = count / len(train_y) * 100
    print(f"类别 {cls.item()}: {count:,} 个节点 ({percentage:.2f}%)")

# 各类别在验证集中的分布
print(f"\n=== 验证集类别分布 ===")
val_y = data.y[data.val_mask]
for cls in unique_classes:
    count = (val_y == cls).sum().item()
    percentage = count / len(val_y) * 100
    print(f"类别 {cls.item()}: {count:,} 个节点 ({percentage:.2f}%)")

# 各类别在测试集中的分布
print(f"\n=== 测试集类别分布 ===")
test_y = data.y[data.test_mask]
for cls in unique_classes:
    count = (test_y == cls).sum().item()
    percentage = count / len(test_y) * 100
    print(f"类别 {cls.item()}: {count:,} 个节点 ({percentage:.2f}%)")

print(f"\n=== 节点特征信息 ===")
print(f"特征维度: {data.x.shape[1]}")
print(f"特征统计 (全局):")
print(f"  最小值: {data.x.min():.4f}")
print(f"  最大值: {data.x.max():.4f}")
print(f"  平均值: {data.x.mean():.4f}")
print(f"  标准差: {data.x.std():.4f}")



# 分析npz文件内容函数
def analyze_npz(npz_data):
    # 分析每个键的信息
    for key in npz_data.files:
        data = npz_data[key]
        print(f"\n【{key}】")
        print(f"  形状: {data.shape}")
        print(f"  数据类型: {data.dtype}")
        if key == 'x':  # 节点特征信息
            print(f"  节点数: {data.shape[0]}")
            print(f"  特征维度: {data.shape[1]}")
        elif key == 'edge_index':
            print(f"  说明: 边索引")
            print(f"  边数: {data.shape[0] if data.shape[0] < data.shape[1] else data.shape[1]}")
        elif key == 'y':
            unique_labels, counts = np.unique(data, return_counts=True)
            print(f"  类别数: {len(unique_labels)}")
            print(f"  标签分布:")
            for label, count in zip(unique_labels, counts):
                percentage = count / len(data) * 100
                print(f"    类别 {label}: {count:,} 个 ({percentage:.2f}%)")
        elif key in ['train_mask', 'train', 'val_mask', 'val', 'valid_mask', 'test_mask', 'test']:
            print(f"  说明: 数据集掩码")
            if data.dtype == bool or data.dtype == np.bool_:
                print(f"  True 数量: {data.sum():,}")
                print(f"  占比: {data.sum() / len(data) * 100:.2f}%")
            else:
                print(f"  唯一值: {np.unique(data)}")
        else:
            print(f"  说明: 未知键，需进一步分析")