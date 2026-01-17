import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
import sklearn.metrics as skm

# ============================================================
# 1. 加载数据
# ============================================================
data = np.load("phase1_gdata.npz", allow_pickle=True)

x = data['x'].astype(np.float32)                # (N_node, 17)
y = data['y'].astype(np.int64).ravel()          # (N_node,)
edge_index = data['edge_index'].astype(np.int64)  # (N_edge, 2)
train_mask = data['train_mask'].astype(np.int64)
test_mask = data['test_mask'].astype(np.int64)

# 转换为 PyG 图结构
edge_index_t = torch.tensor(edge_index.T, dtype=torch.long)
x_t = torch.tensor(x, dtype=torch.float)
y_t = torch.tensor(y, dtype=torch.long)


# 过滤未知标签 (-100)
train_idx = torch.tensor(train_mask, dtype=torch.long)
test_idx = torch.tensor(test_mask, dtype=torch.long)

valid_train_mask = (y_t[train_idx] != -100)
train_idx = train_idx[valid_train_mask]

# 构造 PyG Data 对象
graph_data = Data(x=x_t, edge_index=edge_index_t, y=y_t)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 2. 二分类标签 (label == 1 vs others)
# ============================================================
binary_label = (y_t == 1).long()

# ============================================================
# 3. GraphSAGE 模型定义
# ============================================================
class GraphSAGEModel(nn.Module):
    def __init__(self, in_channels, hidden):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin = nn.Linear(hidden, 1)  # binary logit

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return self.lin(x).squeeze(-1)

# ============================================================
# 4. NeighborLoader 子图采样器
# ============================================================
train_loader = NeighborLoader(
    graph_data,
    num_neighbors=[20,15],     # 每层邻居采样数
    input_nodes=train_idx,      # 只采训练节点
    batch_size=4096,            # 可调：CPU 建议 512~2048
    shuffle=True
)

# ============================================================
# 5. 初始化模型与优化器
# ============================================================
model = GraphSAGEModel(in_channels=x_t.size(1), hidden=128).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

# ============================================================
# 6. 训练与评估函数
# ============================================================
def evaluate(model, x_all, edge_index_all, label_all, mask_idx):
    model.eval()
    with torch.no_grad():
        logits = model(x_all, edge_index_all)
        probs = torch.sigmoid(logits.cpu())
        y_true = label_all.cpu().numpy()
        auc = skm.roc_auc_score(y_true[mask_idx], probs.numpy()[mask_idx])
    return auc, probs.numpy()

# ============================================================
# 7. 训练循环
# ============================================================
best_auc = 0.0
binary_label_device = binary_label.to(device)
max_epochs = 100 # 训练参数
early_stop_count = 0
patience = 10

print(f"训练节点数量: {len(train_idx)}")

for epoch in range(1, max_epochs+1):  # 多轮训练
    model.train()
    total_loss = 0

    for batch in train_loader:
        optimizer.zero_grad()
        batch = batch.to(device)

        logits = model(batch.x, batch.edge_index)

        # 对应 batch 内节点的二分类标签
        target = (batch.y == 1).float()

        # 计算加权 BCE，缓解类别不平衡
        pos_weight = (len(target) - target.sum()) / (target.sum() + 1e-8)
        loss = F.binary_cross_entropy_with_logits(
            logits.float(),
            target,
            pos_weight=pos_weight.to(device)
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # 每轮训练后用全图评估
    auc, _ = evaluate(model, graph_data.x.to(device),
                      graph_data.edge_index.to(device),
                      binary_label_device, train_idx)
    
    if auc > best_auc:
        best_auc = auc
        early_stop_count = 0
    else:
        early_stop_count += 1
        if early_stop_count >= patience:
            print("早停触发")
            break
    print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_loader):.4f} | Train AUC: {auc:.4f} | Best AUC: {best_auc:.4f}")

# ============================================================
# 8. 推理与提交文件生成
# ============================================================
model.eval()
with torch.no_grad():
    logits_all = model(graph_data.x.to(device), graph_data.edge_index.to(device)).cpu().numpy()
    probs_all = 1.0 / (1.0 + np.exp(-logits_all))  # Sigmoid

# 提取测试节点预测概率并生成 (N, 2)
submission_array = np.vstack([1 - probs_all[test_idx], probs_all[test_idx]]).T.astype(np.float32)

np.save("submission.npy", submission_array)
print("Saved submission.npy shape:", submission_array.shape)
print("✅ 提交文件已生成，可直接上传比赛平台。")
