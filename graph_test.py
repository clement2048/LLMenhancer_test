import torch
import torch_geometric as pyg

# 验证PyTorch和CUDA
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")

# 验证PYG
print(f"PYG版本: {pyg.__version__}")
