import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入所有需要的图神经网络层
try:
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv, TransformerConv
except ImportError as e:
    print(f"Error importing from torch_geometric.nn: {e}")
    raise


class FocalLoss(nn.Module):
    """
    Focal Loss - 用于处理极端类别不平衡
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 计算交叉熵损失
        ce_loss = F.nll_loss(inputs, targets, reduction='none')
        
        # 计算预测概率
        pt = torch.exp(-ce_loss)
        
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weight (为正类分配更高权重)
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        loss = alpha_weight * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss



# 支持边属性的加权 GNN（GCNConv + 边属性映射为 edge_weight）
class GNNModelEdgeWeighted(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout
        # 将 2 维边属性映射为 [0,1] 的权重
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_attr=None):
        edge_weight = None
        if edge_attr is not None:
            ew = self.edge_mlp(edge_attr)
            edge_weight = ew.view(-1)

        x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_weight=edge_weight))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)



#带边属性的 GCN 模型
class GCNattr(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_attr):
        edge_weight = self.edge_mlp(edge_attr).view(-1)
        x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)




# GAT 模型
class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = torch.nn.Dropout(dropout)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, edge_index, edge_attr=None):
        x = self.dropout(x)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
        # return x



# GAT_attr 模型
class GATattr(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        x = self.dropout(x)
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
        # return x



# GraphSAGE 模型
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)



# # GraphSAGE 模型（带边属性）
# class GraphSAGEEdgeAttr(torch.nn.Module):
#     def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
#         super().__init__()
#         self.conv1 = SAGEConv(in_channels, hidden_channels)
#         self.conv2 = SAGEConv(hidden_channels, out_channels)
#         self.dropout = torch.nn.Dropout(dropout)
#         self.edge_mlp = nn.Sequential(
#             nn.Linear(2, 16),
#             nn.ReLU(),
#             nn.Linear(16, 1),
#             nn.Sigmoid(),
#         )

#     def forward(self, x, edge_index, edge_attr):
#         edge_weight = self.edge_mlp(edge_attr).view(-1)
#         x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
#         x = self.dropout(x)
#         x = self.conv2(x, edge_index, edge_weight=edge_weight)
#         return F.log_softmax(x, dim=1)

# GraphTransformer 模型
class GraphTransformerAttr(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.6):
        super().__init__()
        # 设定边特征的嵌入维度，通常建议与 hidden_channels 保持一定比例或一致，这里设为 16 以保持与你之前 MLP 中间层一致
        self.edge_dim = 16
        
        # 1. 边属性编码器：将原始 2 维边属性映射为高维特征向量
        # 注意：这里不需要 Sigmoid，因为它是特征，不是权重
        self.edge_encoder = nn.Sequential(
            nn.Linear(2, self.edge_dim),
            nn.ReLU(),
            nn.Linear(self.edge_dim, self.edge_dim)
        )

        # 2. 在 TransformerConv 中显式声明 edge_dim
        self.conv1 = TransformerConv(in_channels, hidden_channels, heads=heads, dropout=dropout, edge_dim=self.edge_dim)
        self.conv2 = TransformerConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout, edge_dim=self.edge_dim)
        self.conv3 = TransformerConv(hidden_channels * heads, hidden_channels, heads=1, dropout=dropout, edge_dim=self.edge_dim)
        
        self.lin = torch.nn.Linear(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        # 3. 处理边属性：必须确保传入 edge_attr
        if edge_attr is None:
            raise ValueError("Edge attributes are required for GraphTransformerAttr")
        
        # 将原始边属性编码为特征向量 [num_edges, edge_dim]
        edge_embedding = self.edge_encoder(edge_attr)

        x = self.dropout(x)
        
        # 4. 传入 edge_attr (而非 edge_weight)
        x = self.conv1(x, edge_index, edge_attr=edge_embedding)
        x = F.elu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index, edge_attr=edge_embedding)
        x = F.elu(x)
        x = self.dropout(x)
        
        x = self.conv3(x, edge_index, edge_attr=edge_embedding)
        x = F.elu(x)
        
        x = self.lin(x)
        return F.log_softmax(x, dim=1)
    