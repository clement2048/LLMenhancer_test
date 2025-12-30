"""
LLM 特征增强模块
"""
import torch
from tqdm import tqdm
from openai import OpenAI


def create_llm_client(api_key: str, base_url: str):
    """
    创建 OpenAI 客户端
    
    Args:
        api_key: API 密钥
        base_url: API 基础 URL
    
    Returns:
        client: OpenAI 客户端对象
    """
    return OpenAI(api_key=api_key, base_url=base_url)


def llm_enhance_node(node_idx, x, client, model='qwen-plus', y=None):
    """
    使用 LLM 为单个节点生成增强特征
    
    Args:
        node_idx: 节点索引
        x: 节点特征矩阵
        client: OpenAI 客户端
        model: LLM 模型名称
        y: 节点标签（可选）
    
    Returns:
        extra_feat: 3 维增强特征张量
    """
    features = x[node_idx].cpu().tolist()
    
    prompt = f"""You are analyzing a financial transaction node.
Features (first 10 dims): {features[:10]}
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


def enhance_dataset_with_llm(data, client, model='qwen-plus', num_samples=100, device='cpu', log_fn=None):
    """
    使用 LLM 增强数据集的部分节点
    
    Args:
        data: PyG Data 对象
        client: OpenAI 客户端
        model: LLM 模型名称
        num_samples: 增强的节点总数
        device: torch 设备
        log_fn: 日志函数
    
    Returns:
        enhanced_x: 增强后的特征矩阵
        enhance_indices: 被增强的节点索引
    """
    def log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)
    
    train_indices = data.train_mask.nonzero(as_tuple=True)[0]
    
    # 平衡采样正负样本
    pos_indices = train_indices[data.y[train_indices] == 1][:num_samples//2]
    neg_indices = train_indices[data.y[train_indices] == 0][:num_samples//2]
    enhance_indices = torch.cat([pos_indices, neg_indices])
    
    llm_features = []
    log(f"Enhancing {len(enhance_indices)} nodes with LLM...")
    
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
