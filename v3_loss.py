import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GCNConv
from torch_geometric.datasets import EllipticBitcoinDataset


epochs=200
# ==========================================
# 1. 简化的演替感知图神经网络
# ==========================================
class MSGNN(nn.Module):
    def __init__(self, num_features, hidden_dim, num_classes):
        super(MSGNN, self).__init__()
        
        # A. 图编码器
        self.gcn1 = GCNConv(num_features, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        
        # B. 演替参数预测头
        self.eta_net = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, hidden_dim),
            nn.Softplus()
        )
        self.tau_net = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, hidden_dim),
            nn.Softplus()
        )
        
        # C. 分类器
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)

    def ode_step(self, t, h, eta, tau):
        # 演替方程: dh/dt = (eta/t)*h - (1/tau)*h
        t_safe = torch.clamp(t, min=1e-4)   # 防止t为0
        tau_safe = tau + 1e-4   # 防止tau为0
        dh_dt = (eta / t_safe) * h - (1.0 / tau_safe) * h
        return dh_dt

    def forward(self, x, edge_index,node_time=None):
        # 1. GCN 提取特征
        h = self.gcn1(x, edge_index)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.gcn2(h, edge_index)
        h0 = F.relu(h) 
        
        # 2. 预测动力学参数
        eta = self.eta_net(h0)
        tau = self.tau_net(h0)
        
        # 3. 手动 Euler 积分
        h_curr = h0
        t_start = 1.0
        steps = 5

        # === 修改点 2: 动态计算步长 dt ===
        if node_time is not None:
            # node_time 形状 [Batch, 1]
            # 每个节点的积分终点不同，因此 dt 也不同
            # dt = (T_end - T_start) / steps
            dt = (node_time - t_start) / steps
        else:
            # 兜底：如果没有时间列，使用固定时间 T_end = 2.0
            dt = torch.tensor((2.0 - t_start) / steps, device=x.device).view(1, 1)
        
        current_t = torch.full((x.size(0), 1), t_start, device=x.device)

        for _ in range(steps):
            grads = self.ode_step(current_t, h_curr, eta, tau)
            h_curr = h_curr + dt * grads
            current_t += dt
            
        h_final = h_curr
        
        # 4. 分类
        out = self.classifier(h_final)
        return F.log_softmax(out, dim=1),eta,tau


# ==========================================


def train_lite_version():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载数据
    try:
        # dataset = EllipticBitcoinDataset(root='./dataset/EllipticBitcoin')
        dataset = EllipticBitcoinDataset(root='./dataset/EllipticBitcoin')
    except Exception as e:
        print("Error loading dataset.")
        raise e

    data = dataset[0].to(device)
    
    
    # 仅选择标签为 0 (Licit) 或 1 (Illicit) 的节点
    # 忽略标签为 2 (Unknown) 的节点
    labeled_mask = (data.y == 0) | (data.y == 1)
    
    labeled_indices = torch.where(labeled_mask)[0]
    print(f"Total labeled nodes: {len(labeled_indices)}")
    
    # 划分训练集和测试集
    perm = torch.randperm(labeled_indices.size(0))
    train_idx = labeled_indices[perm[:int(0.7 * len(labeled_indices))]]
    test_idx = labeled_indices[perm[int(0.7 * len(labeled_indices)):]]
    
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool).to(device)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool).to(device)
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    
    # 初始化模型
    model = MSGNN(
        num_features=data.num_features,
        hidden_dim=64,
        num_classes=2 # 只有 0 和 1 两类
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    
    print("\nStart Training (Fixed Version)...")
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        # 计算 Loss (确保只用 train_mask 里的节点)
        loss = F.nll_loss(out[train_mask], data.y[train_mask].long())
        

        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                # ---  Accuracy 计算 ---
                pred = out.argmax(dim=1)
                acc = (pred[test_mask] == data.y[test_mask]).sum().item() / test_mask.sum().item()
                
                # --- Recall 计算 ---
                target = data.y[test_mask]
                pred_test = pred[test_mask]
                illicit_mask_test = (target == 1)
                
                if illicit_mask_test.sum() > 0:
                    recall_illicit = (pred_test[illicit_mask_test] == 1).sum().item() / illicit_mask_test.sum().item()
                else:
                    recall_illicit = 0.0

                # --- 【新增】AUC 计算代码 ---
                # 1. 因为模型输出是 log_softmax，取 exp 得到概率分布
                probs_all = torch.exp(out)
                
                # 2. 取出 Class 1 (Illicit) 的概率值
                probs_illicit = probs_all[:, 1]
                
                # 3. 转为 CPU numpy 格式供 sklearn 使用
                y_true_np = data.y[test_mask].cpu().numpy()
                y_score_np = probs_illicit[test_mask].cpu().numpy()
                
                try:
                    auc = roc_auc_score(y_true_np, y_score_np)
                except ValueError:
                    # 如果测试集中只有一类样本（极少情况），AUC无法计算
                    auc = 0.0

            # --- 修改打印信息，加入 AUC ---
            print(f'Epoch {epoch:03d} | Loss: {loss.item():.4f} | Acc: {acc:.4f} | Recall(1): {recall_illicit:.4f} | AUC: {auc:.4f}')
            
            model.train()

if __name__ == "__main__":
    train_lite_version()