"""
LLM 特征增强模块
"""
import torch
from tqdm import tqdm
from openai import OpenAI


# 创建 OpenAI 客户端
def create_llm_client(api_key: str, base_url: str):
    return OpenAI(api_key=api_key, base_url=base_url)


"""
使用 LLM 为单个节点生成增强特征
Returns:
    extra_feat: 3 维增强特征张量
"""
def llm_enhance_node(node_idx, x, client, model='qwen-plus', y=None, feature_dim=17):
    features = x[node_idx].cpu().tolist()
    
    prompt = f"""You are analyzing a financial transaction node.
                    Features: {features[:feature_dim]}
                    Task: Describe this node in 1-2 sentences focusing on fraud risk patterns.
                    Output format: "This node shows [pattern description]." """
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        description = response.choices[0].message.content.strip()
        
        # 简单编码：描述长度和关键词
        extra_feat = [
            len(description) / 100.0,  # 归一化长度
            1.0 if 'fraud' in description.lower() else 0.0,
            1.0 if 'risk' in description.lower() else 0.0,
        ]
        return torch.tensor(extra_feat, dtype=torch.float)
    except Exception as e:
        print(f"LLM error for node {node_idx}: {e}")
        return torch.zeros(3, dtype=torch.float)


"""
使用 LLM 增强数据集的部分节点
Returns:
    enhanced_x: 增强后的特征矩阵
    enhance_indices: 被增强的节点索引
"""
def enhance_dataset_with_llm(data, client, model='qwen-plus', num_samples=100, device='cpu'):
    
    # train_mask 为索引列表
    train_indices = data.train_mask
    
    # 平衡采样正负样本
    pos_indices = train_indices[data.y[train_indices] == 1][:num_samples//2]
    neg_indices = train_indices[data.y[train_indices] == 0][:num_samples//2]
    enhance_indices = torch.cat([pos_indices, neg_indices])
    
    llm_features = []
    print(f"Enhancing {len(enhance_indices)} nodes with LLM...")
    
    for idx in tqdm(enhance_indices, desc="LLM Enhancement"):
        feat = llm_enhance_node(idx.item(), data.x, client, model, data.y)
        llm_features.append(feat)
    
    # 拼接 LLM 特征
    llm_features = torch.stack(llm_features).to(device)
    enhanced_x = data.x.clone()
    
    # 为所有节点添加零填充的 LLM 特征维度
    padding = torch.zeros(data.num_nodes, 3, device=device)
    padding[enhance_indices] = llm_features
    enhanced_x = torch.cat([enhanced_x, padding], dim=1)
    
    return enhanced_x, enhance_indices

"""
使用 LLM 增强数据集的全部节点
Returns:
    enhanced_x: 增强后的特征矩阵
    enhance_indices: 被增强的节点索引
"""
def enhanced_alldata_with_llm(data, client, model='qwen-plus', device='cpu'):
    # train_mask 为索引列表
    train_indices = torch.where(data.train_mask)[0]
    
    llm_features = []
    for idx in tqdm(train_indices, desc="LLM Enhancement"):
        feat = llm_enhance_node(idx.item(), data.x, client, model, data.y)
        llm_features.append(feat)
    
    # 拼接 LLM 特征
    llm_features = torch.stack(llm_features).to(device)
    enhanced_x = data.x.clone()
    
    # 为所有节点添加零填充的 LLM 特征维度
    padding = torch.zeros(data.num_nodes, 3, device=device)
    padding[train_indices] = llm_features
    enhanced_x = torch.cat([enhanced_x, padding], dim=1)
    
    return enhanced_x, train_indices


"""
针对 Dgraph 场景的多类别增强版本，按类别均衡抽样节点后生成 LLM 特征。
Returns:
    enhanced_x: 增强后的特征矩阵
    enhance_indices: 被增强的节点索引（tensor）
"""
def enhance_dataset_with_llm_dgraph(data, client, model='qwen-plus',  num_samples=100, device='cpu', log_fn=None):
    def log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    raw_train = data.train_mask.to(device)  # 原始训练数据掩码
    train_indices = raw_train.view(-1).long()   #训练集索引列表
    labels = data.y.to(device)  # 节点标签
    class_values = torch.unique(labels) # 所有类别标签

    # 按类别平均分配配额，不足部分顺延填充
    base_quota = max(1, num_samples // class_values.numel())
    remaining = num_samples
    selected = []

    print("train_indices:", train_indices.shape)
    print("labels:", labels.shape)

    # 先按配额逐类采样
    for c in class_values:
        cls_idx = train_indices[labels[train_indices] == c]
        if cls_idx.numel() == 0:
            continue
        k = min(base_quota, cls_idx.numel())
        remaining -= k
        perm = torch.randperm(cls_idx.numel(), device=device)[:k]
        selected.append(cls_idx[perm])

    # 如果还有剩余名额，按样本量从大到小补充
    if remaining > 0:
        class_sizes = []
        for c in class_values:
            cls_idx = train_indices[labels[train_indices] == c]
            class_sizes.append((c, cls_idx))
        class_sizes.sort(key=lambda t: t[1].numel(), reverse=True)
        for _, cls_idx in class_sizes:
            if remaining <= 0 or cls_idx.numel() == 0:
                break
            k = min(remaining, cls_idx.numel())
            perm = torch.randperm(cls_idx.numel(), device=device)[:k]
            selected.append(cls_idx[perm])
            remaining -= k

    if len(selected) == 0:
        log("No nodes selected for enhancement.")
        return data.x, torch.tensor([], device=device, dtype=torch.long)
    
    # 增强节点索引
    enhance_indices = torch.unique(torch.cat(selected))

    llm_features = []
    log(f"Enhancing {len(enhance_indices)} nodes with LLM (Dgraph multi-class)...")
    for idx in tqdm(enhance_indices, desc="LLM Enhancement"):
        feat = llm_enhance_node(idx.item(), data.x, client, model, data.y)
        llm_features.append(feat)
    # 拼接 LLM 特征
    llm_features = torch.stack(llm_features).to(device)
    enhanced_x = data.x.clone()

    padding = torch.zeros(data.num_nodes, llm_features.shape[1], device=device)
    padding[enhance_indices] = llm_features
    enhanced_x = torch.cat([enhanced_x, padding], dim=1)

    return enhanced_x, enhance_indices
