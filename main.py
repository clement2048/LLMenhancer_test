"""
主程序 - LLM 增强的图神经网络欺诈检测
"""
import os
import torch
import torch.serialization
from torch_geometric.data.data import DataEdgeAttr
torch.serialization.add_safe_globals([DataEdgeAttr])

# 修复 torch.load 的 weights_only 问题
_original_load = torch.load
def _patched_load(f, *args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_load(f, *args, **kwargs)
torch.load = _patched_load

# 导入配置
from config import *

# 导入各功能模块
from dataset_utils import load_dataset, ensure_masks, log_dataset_info
from models import GNNModel, RPRL_Substitution_Lite
from llm_enhancer import create_llm_client, enhance_dataset_with_llm
from train_eval import train_epoch, evaluate
from utils import (create_log_function, save_results_to_excel, 
                   log_training_metrics, log_test_results)


def main():
    """主流程"""
    print(f"Using device: {DEVICE}")
    
    model_name = "GraphSAGE"
    enhancement_info = "WITHOUT LLM Enhancement" if not USE_LLM_ENHANCEMENT else "WITH LLM Enhancement"
    print(f"GNN model: {model_name}, Dataset: {DATASET_NAME}, {enhancement_info}")
    
    # ============ 加载数据集 ============
    print(f"Loading dataset: {DATASET_NAME} ...")
    dataset = load_dataset(DATASET_NAME, DATASET_ROOTS)
    data = dataset[0].to(DEVICE)
    
    # ============ 确保掩码存在 ============
    data = ensure_masks(
        data, 
        dataset_name=DATASET_NAME,
        device=DEVICE,
        val_ratio=SPLIT_VAL_RATIO,
        seed=SPLIT_SEED,
        log_fn=print
    )
    
    print(f"Final Train mask: {int(data.train_mask.sum().item()):,}")
    
    # ============ 数据准备 (是否使用 LLM 增强) ============
    print("\n=== Using Original Data (No LLM Enhancement) ===")
    data_train = data.clone()
    input_features = data.num_features
    
    # ============ 构建模型 ============
    if USE_LLM_ENHANCEMENT:
        # 使用 GraphSAGE
        model = GNNModel(
            in_channels=input_features,
            hidden_channels=HIDDEN_CHANNELS,
            out_channels=dataset.num_classes,
            dropout=DROPOUT
        ).to(DEVICE)
        checkpoint_path = f"enhanced_best_{DATASET_NAME}_{input_features}d.pth"
    else:
        # 使用 RPRL 模型
        model = RPRL_Substitution_Lite(
            num_features=input_features,
            hidden_dim=HIDDEN_CHANNELS,
            num_classes=dataset.num_classes
        ).to(DEVICE)
        checkpoint_path = f"rprl_best_{DATASET_NAME}.pth"
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    # ============ 训练循环 ============
    train_history = []
    best_val_metric = -1.0
    best_val_f1 = 0
    best_epoch = 0
    
    # 引入新工具
    from utils import print_epoch_progress, save_results_to_excel
    
    for epoch in range(1, EPOCHS + 1):
        train_result = train_epoch(
            model, 
            data_train, 
            optimizer,
            device=DEVICE,
            use_focal_loss=USE_FOCAL_LOSS,
            use_class_weight=USE_CLASS_WEIGHT,
            focal_alpha=FOCAL_ALPHA,
            focal_gamma=FOCAL_GAMMA
        )
        
        if epoch % EVAL_EVERY == 0:
            # 选择验证掩码
            current_val_mask = getattr(data_train, 'val_mask', None)
            if current_val_mask is None:
                current_val_mask = getattr(data_train, 'test_mask', None)
            if current_val_mask is None:
                current_val_mask = data_train.train_mask
            
            val_metrics = evaluate(
                model, 
                data_train, 
                current_val_mask
            )
            
            # 使用更简洁的进度打印
            print_epoch_progress(epoch, EPOCHS, train_result, val_metrics)
            
            # 保存训练历史
            train_history.append({
                'Epoch': epoch,
                'Loss': train_result['loss'],
                'Train_Total': train_result['total'],
                'Train_Correct': train_result['correct'],
                'Val_Acc': val_metrics['acc'],
                'Val_AUC': val_metrics['auc'],
                'Val_F1': val_metrics['f1']
            })
            
            # 检查是否为最佳模型
            current_metric = val_metrics.get(MONITOR_METRIC, val_metrics['f1'])
            if current_metric > best_val_metric:
                best_val_metric = current_metric
                best_val_f1 = val_metrics['f1']
                best_epoch = epoch
                torch.save(model.state_dict(), checkpoint_path)

    print("\nTraining Finished!")
    
    # ============ 最终测试 ============
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"Loaded best model from {checkpoint_path}")
    
    # 测试集评估
    final_mask = getattr(data, 'test_mask', torch.zeros(data.num_nodes, dtype=torch.bool))
    test_metrics = evaluate(model, data_train, final_mask)
    
    print(f"\n=== Final Test Results (Best Epoch {best_epoch}) ===")
    print(f"Test Acc: {test_metrics['acc']:.4f}, AUC: {test_metrics['auc']:.4f}, F1: {test_metrics['f1']:.4f}")
    
    # 保存结果到Excel
    excel_path = f"experiment_results/results_{DATASET_NAME}_{model_name}.xlsx"
    best_info = {'model_name': model_name, 'epoch': best_epoch, 'val_score': best_val_metric}
    save_results_to_excel(excel_path, train_history, test_metrics, best_info)
if __name__ == "__main__":
    main()
