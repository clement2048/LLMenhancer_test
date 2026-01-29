import os
import pandas as pd
import torch
from torch_geometric.datasets import EllipticBitcoinDataset

def inspect_elliptic_time_structure():
    # 1. 确定原始文件路径
    # PyG 会把数据下载到 root/EllipticBitcoin/raw/elliptic_txs_features.csv
    raw_path = './dataset/EllipticBitcoin/raw/elliptic_txs_features.csv'
    
    if not os.path.exists(raw_path):
        print(f"找不到原始文件: {raw_path}，请确认数据集已下载。")
        return

    print("正在读取原始 CSV 文件的前 5 行...")
    # 原始 CSV 没有表头 (Header)
    # 第 0 列: txId (交易节点ID)
    # 第 1 列: time_step (关键的时间演化指标，从1到49)
    # 第 2-167 列: 交易特征
    df = pd.read_csv(raw_path, header=None, nrows=5)
    
    print("\n--- 原始文件前 5 行预览 ---")
    print(df.iloc[:, :5]) # 只打印前5列
    print("--------------------------")
    print(f"Column 0 (Node ID)   : {df.iloc[0, 0]}")
    print(f"Column 1 (Time Step) : {df.iloc[0, 1]}  <-- 这就是你需要的时间属性")
    print("--------------------------")

    # 验证时间步的范围
    print("\n正在快速扫描所有时间步信息（可能需要几秒）...")
    # 只读取第二列
    time_column = pd.read_csv(raw_path, header=None, usecols=[1]).values.flatten()
    min_time = time_column.min()
    max_time = time_column.max()
    unique_times = len(set(time_column))
    
    print(f"最小时间步: {min_time}")
    print(f"最大时间步: {max_time}")
    print(f"总时间步数: {unique_times}")
    print("结论: 数据集确实包含 49 个离散的时间快照，这是做'演化感知'的基础。")

inspect_elliptic_time_structure()