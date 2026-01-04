"""
主程序 - LLM 增强的图神经网络欺诈检测
"""
import os
import torch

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
from models import GNNModel
from llm_enhancer import create_llm_client, enhance_dataset_with_llm
from train_eval import train_epoch, evaluate
from utils import (create_log_function, save_results_to_excel, 
                   log_training_metrics, log_test_results)


def main():
    """主流程"""
    # ============ 初始化日志 ============
    write_log = create_log_function(LOG_FILE)
    write_log(f"Using device: {DEVICE}")
    write_log(f"Log file: {LOG_FILE}")
    write_log(f"Using LLM model: {LLM_MODEL}, GNN model: GraphSAGE(3-layer), Dataset: {DATASET_NAME}")
    
    # ============ 加载数据集 ============
    write_log(f"Loading dataset: {DATASET_NAME} ...")
    dataset = load_dataset(DATASET_NAME, DATASET_ROOTS)
    data = dataset[0].to(DEVICE)
    
    # 记录数据集信息
    log_dataset_info(data, dataset, write_log)
    
    # ============ 确保掩码存在 ============
    data = ensure_masks(
        data, 
        dataset_name=DATASET_NAME,
        device=DEVICE,
        val_ratio=SPLIT_VAL_RATIO,
        seed=SPLIT_SEED,
        filter_unknown=FILTER_UNKNOWN_LABEL,
        unknown_class=UNKNOWN_CLASS,
        log_fn=write_log
    )
    
    write_log(f"Final Train mask: {int(data.train_mask.sum().item()):,}")
    write_log(f"Final Val mask: {int(getattr(data, 'val_mask', torch.zeros(data.num_nodes, dtype=torch.bool)).sum().item()):,}")
    write_log(f"Final Test mask: {int(getattr(data, 'test_mask', torch.zeros(data.num_nodes, dtype=torch.bool)).sum().item()):,}")
    
    # ============ LLM 增强 ============
    write_log("\n=== LLM Enhanced GNN ===")
    client = create_llm_client(OPENAI_API_KEY, OPENAI_BASE_URL)
    
    enhanced_x, enhanced_indices = enhance_dataset_with_llm(
        data, 
        client, 
        model=LLM_MODEL,
        num_samples=ENHANCE_SAMPLES,
        device=DEVICE,
        log_fn=write_log
    )
    
    # 创建增强后的数据副本
    data_enhanced = data.clone()
    data_enhanced.x = enhanced_x
    data_enhanced.train_mask = data.train_mask.clone()
    data_enhanced.val_mask = getattr(data, 'val_mask', None)
    data_enhanced.test_mask = getattr(data, 'test_mask', None)
    
    # ============ 构建模型 ============
    model_enhanced = GNNModel(
        in_channels=enhanced_x.shape[1],
        hidden_channels=HIDDEN_CHANNELS,
        out_channels=dataset.num_classes,
        dropout=DROPOUT
    ).to(DEVICE)
    
    optimizer = torch.optim.Adam(model_enhanced.parameters(), lr=LR)
    checkpoint_path = f"enhanced_best_{DATASET_NAME}_{enhanced_x.shape[1]}d.pth"
    write_log(f"Checkpoint path: {checkpoint_path}")
    
    # ============ 训练循环 ============
    train_history = []
    best_val_metric = -1.0
    best_val_f1 = 0
    best_epoch = 0
    no_improve = 0
    
    for epoch in range(1, EPOCHS + 1):
        train_result = train_epoch(
            model_enhanced, 
            data_enhanced, 
            optimizer,
            device=DEVICE,
            use_focal_loss=USE_FOCAL_LOSS,
            use_class_weight=USE_CLASS_WEIGHT,
            focal_alpha=FOCAL_ALPHA,
            focal_gamma=FOCAL_GAMMA,
            filter_unknown=FILTER_UNKNOWN_LABEL,
            unknown_class=UNKNOWN_CLASS
        )
        
        if epoch % EVAL_EVERY == 0:
            # 选择验证掩码
            current_val_mask = getattr(data_enhanced, 'val_mask', None)
            if current_val_mask is None:
                current_val_mask = getattr(data_enhanced, 'test_mask', None)
            if current_val_mask is None:
                current_val_mask = data_enhanced.train_mask
            
            val_metrics = evaluate(
                model_enhanced, 
                data_enhanced, 
                current_val_mask,
                filter_unknown=FILTER_UNKNOWN_LABEL,
                unknown_class=UNKNOWN_CLASS
            )
            
            # 记录日志
            log_training_metrics(epoch, train_result, val_metrics, write_log)
            
            # 保存训练历史
            train_history.append({
                'Epoch': epoch,
                'Loss': train_result['loss'],
                'Train_Total': train_result['total'],
                'Train_Correct': train_result['correct'],
                'Train_Wrong': train_result['wrong'],
                'Val_Total': val_metrics['total'],
                'Val_Correct': val_metrics['correct'],
                'Val_Wrong': val_metrics['wrong'],
                'Val_Acc': val_metrics['acc'],
                'Val_Precision': val_metrics['precision'],
                'Val_Recall': val_metrics['recall'],
                'Val_F1': val_metrics['f1'],
                'Val_AUC': val_metrics['auc'],
            })
            
            # 检查是否为最佳模型
            current_metric = val_metrics.get(MONITOR_METRIC, val_metrics['f1'])
            if current_metric > best_val_metric:
                best_val_metric = current_metric
                best_val_f1 = val_metrics['f1']
                best_epoch = epoch
                no_improve = 0
                torch.save(model_enhanced.state_dict(), checkpoint_path)
                write_log(f"[Best @ Epoch {epoch}] {MONITOR_METRIC}={current_metric:.4f} (checkpoint saved)")
            else:
                no_improve += 1
            
            # 早停检查
            if EARLY_STOP and EARLY_STOP_PATIENCE > 0 and no_improve >= EARLY_STOP_PATIENCE:
                write_log(f"Early stopping at epoch {epoch} (no improvement in {no_improve} evals)")
                break
    
    # ============ 加载最佳模型并测试 ============
    if os.path.exists(checkpoint_path):
        model_enhanced.load_state_dict(torch.load(checkpoint_path))
    else:
        write_log(f"No checkpoint found at {checkpoint_path}, using current model weights.")
    
    # 选择测试掩码
    final_test_mask = getattr(data_enhanced, 'test_mask', None)
    # 原始数据集没有测试掩码时，使用验证掩码
    if final_test_mask is None:
        final_test_mask = getattr(data_enhanced, 'val_mask', None)
    # 如果仍然没有掩码，则使用所有节点（过滤未知类）
    if final_test_mask is None:
        all_mask = torch.ones(data_enhanced.num_nodes, dtype=torch.bool, device=DEVICE)
        if FILTER_UNKNOWN_LABEL:
            all_mask[data_enhanced.y == UNKNOWN_CLASS] = False
        final_test_mask = all_mask
    
    test_metrics = evaluate(
        model_enhanced, 
        data_enhanced, 
        final_test_mask,
        filter_unknown=FILTER_UNKNOWN_LABEL,
        unknown_class=UNKNOWN_CLASS
    )
    
    # ============ 记录测试结果 ============
    log_test_results(test_metrics, best_epoch, best_val_metric, best_val_f1, MONITOR_METRIC, write_log)
    
    # ============ 保存结果到 Excel ============
    write_log(f"\nSaving results to {EXCEL_FILE}...")
    save_results_to_excel(
        EXCEL_FILE, 
        train_history, 
        test_metrics,
        best_epoch,
        best_val_metric,
        best_val_f1,
        MONITOR_METRIC
    )
    write_log(f"Results saved to {EXCEL_FILE}")
    write_log("Done!")


if __name__ == "__main__":
    main()
