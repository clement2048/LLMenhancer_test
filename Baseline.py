import torch
import torch.nn.functional as F
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.datasets import DGraphFin
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from sklearn.metrics import f1_score, roc_auc_score, recall_score
from sklearn.metrics import roc_curve,auc
import numpy as np
from tqdm import tqdm
import warnings
from torch_geometric.nn import TransformerConv
import torch.nn as nn

warnings.filterwarnings('ignore')

# 检查是否有GPU可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 1. load dataset
print("Loading EllipticBitcoinDataset...")
dataset = EllipticBitcoinDataset(root='./dataset/EllipticBitcoin/')
Dgraghdataset = DGraphFin(root='./dataset/DgraphFin/')
data = dataset.to(device)

# 打印数据集基本信息
print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(f"Number of features: {dataset.num_features}")
print(f"Number of classes: {dataset.num_classes}")

# 打印标签分布（原始标签）
print("\nLabel distribution (original labels):")
print(f"  - Class 0 (normal): {(data.y == 0).sum().item():,} nodes")
print(f"  - Class 1 (anomaly): {(data.y == 1).sum().item():,} nodes")
print(f"  - Class 2 (unknown): {(data.y == 2).sum().item():,} nodes")

# 划分训练/测试掩码
train_mask = data.train_mask
test_mask = data.test_mask

print(f"Training nodes: {train_mask.sum().item()}")
print(f"Test nodes: {test_mask.sum().item()}")

# 2. baseline
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.6)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=0.6)
        self.dropout = torch.nn.Dropout(0.6)

    def forward(self, x, edge_index):
        x = self.dropout(x)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


class GraphTransformer(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = TransformerConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = TransformerConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
        self.conv3 = TransformerConv(hidden_channels * heads, hidden_channels, heads=1, dropout=dropout)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.dropout(x)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv3(x, edge_index)
        x = F.elu(x)
        x = self.lin(x)
        return x

# 结合预训练特征的LLM-Enhancer (如果可用)
class LLMEnhancer(torch.nn.Module):
    def __init__(self, original_dim, llm_dim, hidden_channels, out_channels, dropout=0.5):
        """
        Args:
            original_dim: 原始特征维度
            llm_dim: LLM特征维度（如果使用预训练LLM特征）
            hidden_channels: 隐藏层维度
            out_channels: 输出维度
        """
        super().__init__()

        # 如果LLM特征不可用，可以使用一个投影层来模拟
        if llm_dim == 0:
            llm_dim = 128  # 模拟的LLM特征维度

        # 特征融合层
        total_dim = original_dim + llm_dim
        self.feature_fusion = nn.Sequential(
            nn.Linear(total_dim, hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels)
        )

        # GNN部分
        self.conv1 = TransformerConv(hidden_channels, hidden_channels, heads=8, dropout=dropout)
        self.conv2 = TransformerConv(hidden_channels * 8, hidden_channels, heads=1, dropout=dropout)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(dropout)

        # 模拟LLM特征生成器（实际中应该使用真实的LLM）
        self.llm_simulator = nn.Linear(original_dim, llm_dim) if llm_dim > 0 else None

    def forward(self, x, edge_index):
        # 如果LLM模拟器存在，生成LLM特征
        if self.llm_simulator is not None:
            llm_features = self.llm_simulator(x)
            # 融合原始特征和LLM特征
            x = torch.cat([x, llm_features], dim=1)

        # 特征融合
        x = self.feature_fusion(x)

        # GNN处理
        x = self.dropout(x)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = self.lin(x)
        return x

# 3. train and evaluate
def train_model(model, data, optimizer, criterion, train_mask):
    model.train()
    optimizer.zero_grad()

    # 前向传播
    out = model(data.x, data.edge_index)

    # 计算训练损失
    train_labels = data.y[train_mask]
    train_out = out[train_mask]

    # 过滤掉标签为2的节点
    valid_train_mask = train_labels != 2
    if valid_train_mask.sum() == 0:
        return 0.0

    loss = criterion(train_out[valid_train_mask], train_labels[valid_train_mask])

    # 反向传播
    loss.backward()
    optimizer.step()

    return loss.item()


def evaluate_model(model, data, test_mask, label_mapping=None):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        out = out[test_mask]
        test_labels = data.y[test_mask]

        # 过滤掉标签为2的节点(unknown)
        valid_test_mask = test_labels != 2
        if valid_test_mask.sum() == 0:
            return None, None, None, None

        out = out[valid_test_mask]
        test_labels = test_labels[valid_test_mask]

        # 获取预测结果
        pred = out.argmax(dim=1)
        pred_proba = F.softmax(out, dim=1)

        # 转换为numpy
        y_true = test_labels.cpu().numpy()
        y_pred = pred.cpu().numpy()
        y_pred_proba = pred_proba[:, 1].cpu().numpy()  # 异常类别的概率

        # 计算整体指标
        try:
            overall_f1 = f1_score(y_true, y_pred, average='macro')

            '''
            fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba, pos_label=0)
            Auc0 = auc(fpr, tpr)
            fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba, pos_label=1)
            Auc1 = auc(fpr, tpr)
            '''

            overall_auc = roc_auc_score(y_true, y_pred_proba)
        except:
            overall_f1 = 0.0
            overall_auc = 0.5

        if (y_true == 1).sum() > 0:
            anomaly_f1 = f1_score(y_true, y_pred, pos_label=1)
            anomaly_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        else:
            anomaly_f1 = 0.0
            anomaly_recall = 0.0

        return overall_f1, overall_auc, anomaly_f1, anomaly_recall


# 4. train and test
def train_and_test(model_class, model_name, data, epochs=200, lr=0.01):
    print(f"\n{'=' * 50}")
    print(f"Training {model_name}")
    print(f"{'=' * 50}")

    # 初始化模型
    if model_name == 'GAT':
        model = model_class(in_channels=dataset.num_features,
                            hidden_channels=64,
                            out_channels=2,
                            heads=8).to(device)
    elif model_name == 'GraphTransformer':
        model = model_class(in_channels=dataset.num_features,
                            hidden_channels=64,
                            out_channels=2,
                            heads=8,
                            dropout=0.6).to(device)
    elif model_name == 'LLMEnhancer':
        # 使用第三个版本的LLM-Enhancer
        # 假设没有真实的LLM特征，使用模拟
        model = model_class(original_dim=dataset.num_features,
                            llm_dim=128,  # 模拟LLM特征维度
                            hidden_channels=64,
                            out_channels=2,
                            dropout=0.5).to(device)
    else:
        # 默认模型 (GCN, GraphSAGE)
        model = model_class(in_channels=dataset.num_features,
                            hidden_channels=64,
                            out_channels=2).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()

    # 训练循环
    best_anomaly_f1 = 0
    best_epoch = 0
    results = {'overall_f1': [], 'overall_auc': [], 'anomaly_f1': [], 'anomaly_recall': []}

    for epoch in range(epochs):
        # 训练
        loss = train_model(model, data, optimizer, criterion, train_mask)

        # 每隔10个epoch评估一次
        if epoch % 10 == 0:
            overall_f1, overall_auc, anomaly_f1, anomaly_recall = evaluate_model(
                model, data, test_mask)

            if overall_f1 is not None:
                results['overall_f1'].append(overall_f1)
                results['overall_auc'].append(overall_auc)
                results['anomaly_f1'].append(anomaly_f1)
                results['anomaly_recall'].append(anomaly_recall)

                if anomaly_f1 > best_anomaly_f1:
                    best_anomaly_f1 = anomaly_f1
                    best_epoch = epoch

                print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, "
                      f"Overall F1: {overall_f1:.4f}, AUC: {overall_auc:.4f}, "
                      f"Anomaly F1: {anomaly_f1:.4f}, Recall: {anomaly_recall:.4f}")

    # 最终评估
    print(f"\nFinal evaluation for {model_name}:")
    overall_f1, overall_auc, anomaly_f1, anomaly_recall = evaluate_model(
        model, data, test_mask)

    if overall_f1 is not None:
        print(f"Overall F1: {overall_f1:.4f}")
        print(f"Overall AUC: {overall_auc:.4f}")
        print(f"Anomaly F1: {anomaly_f1:.4f}")
        print(f"Anomaly Recall: {anomaly_recall:.4f}")

        return {
            'model_name': model_name,
            'overall_f1': overall_f1,
            'overall_auc': overall_auc,
            'anomaly_f1': anomaly_f1,
            'anomaly_recall': anomaly_recall,
            'best_epoch': best_epoch,
            'best_anomaly_f1': best_anomaly_f1
        }
    else:
        print(f"No valid test samples for evaluation!")
        return None


# 5. run models
all_results = []

# GCN
gcn_result = train_and_test(GCN, 'GCN', data, epochs=400, lr=0.01)
if gcn_result:
    all_results.append(gcn_result)

# GAT
gat_result = train_and_test(GAT, 'GAT', data, epochs=200, lr=0.005)
if gat_result:
    all_results.append(gat_result)

# GraphSAGE
sage_result = train_and_test(GraphSAGE, 'GraphSAGE', data, epochs=200, lr=0.01)
if sage_result:
    all_results.append(sage_result)

# GraphTransformer
transformer_result = train_and_test(GraphTransformer, 'GraphTransformer', data, epochs=200, lr=0.001)
if transformer_result:
    all_results.append(transformer_result)

# LLM-Enhancer
llm_v3_result = train_and_test(LLMEnhancer, 'LLMEnhancer', data, epochs=200, lr=0.005)
if llm_v3_result:
    all_results.append(llm_v3_result)

# 6. print and save results
if all_results:
    print(f"\n{'=' * 60}")
    print("FINAL COMPARISON RESULTS")
    print(f"{'=' * 60}")

    # 表头
    print(f"{'Model':<20} {'Overall F1':<12} {'Overall AUC':<12} "
          f"{'Anomaly F1':<12} {'Anomaly Recall':<15} {'Best Epoch':<10}")
    print(f"{'-' * 80}")

    for result in all_results:
        print(f"{result['model_name']:<15} "
              f"{result['overall_f1']:<12.4f} "
              f"{result['overall_auc']:<12.4f} "
              f"{result['anomaly_f1']:<12.4f} "
              f"{result['anomaly_recall']:<15.4f} "
              f"{result['best_epoch']:<10}")

    # 保存结果到文件
    import pandas as pd

    df_results = pd.DataFrame(all_results)
    df_results.to_csv('./results/elliptic_bitcoin_results.csv', index=False)
    print("\nResults saved to './results/elliptic_bitcoin_results.csv'")
else:
    print("\nNo valid results obtained from any model!")