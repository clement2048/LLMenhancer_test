import os
import torch
import pandas as pd
from config import *
from utils import *
from dataset_utils import load_dataset, ensure_masks    
from train_eval import train_epoch, evaluate_dgraph


# 创建baseline专用的日志文件 (已移除详细文本日志，改为Excel记录)
print(f"Using device: {DEVICE}")
print(f"Dataset: {DATASET_NAME}")
print("=== Baseline GNN Models Experiment ===")
print("Baseline models imported: GCN, GAT, GraphSAGE, GraphTransformer")

def train_and_test_baseline(model_class, model_name, data, 
                           in_channels, hidden_channels, out_channels,
                           epochs=200, lr=0.01, dropout=0.5, 
                           heads=8, eval_every=10, save_excel=True):
    print(f"\nTraining {model_name}...")
    
    # 初始化模型
    if model_name in ['GAT', 'GraphTransformer']:  
        model = model_class(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            heads=heads,
            dropout=dropout
        ).to(DEVICE)
    else:
        model = model_class(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            dropout=dropout
        ).to(DEVICE)
    
    # 如果数据是double类型，转换模型为double
    if data.x.dtype == torch.float64:
        model = model.double()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    # 设置checkpoint路径
    ckpt_dir = os.path.join('pth', 'baseline')
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_path = os.path.join(ckpt_dir, f"{model_name.lower()}_{DATASET_NAME}_best.pth")
    
    # 训练循环
    train_history = []
    best_val_metric = -1.0
    best_val_f1 = 0.0
    best_epoch = 0
    
    for epoch in range(1, epochs + 1):
        # 训练
        train_result = train_epoch(
            model, data, optimizer,
            device=DEVICE,
            use_focal_loss=USE_FOCAL_LOSS,
            use_class_weight=USE_CLASS_WEIGHT,
            focal_alpha=FOCAL_ALPHA,
            focal_gamma=FOCAL_GAMMA
        )
        
        # 每隔eval_every个epoch评估一次
        if epoch % eval_every == 0:
            val_metrics = evaluate_dgraph(model, data, data.val_mask)
            
            # 记录训练历史
            train_history.append({
                'Epoch': epoch,
                'Loss': train_result['loss'],
                'Train_Total': train_result['total'],
                'Train_Correct': train_result['correct'],
                'Val_Total': val_metrics['total'],
                'Val_Correct': val_metrics['correct'],
                'Val_Acc': val_metrics['acc'],
                'Val_Precision_Illegal': val_metrics['precision_illegal'],
                'Val_Recall_Illegal': val_metrics['recall_illegal'],
                'Val_F1_Illegal': val_metrics['f1_illegal'],
                'Val_AUC': val_metrics['auc'],
            })
            
            # 打印进度 (只显示一行)
            print_epoch_progress(epoch, epochs, train_result, val_metrics)
            
            # 检查是否是最佳模型
            current_metric = val_metrics.get(MONITOR_METRIC, val_metrics.get('f1_illegal', 0))
            if current_metric > best_val_metric:
                best_val_metric = current_metric
                best_val_f1 = val_metrics['f1_illegal']
                best_epoch = epoch
                torch.save(model.state_dict(), checkpoint_path)
                # print(f" [Best] {MONITOR_METRIC}={current_metric:.4f}") # 也可以选择不打印，保持界面清爽
    
    print("\n") # 训练结束后换行
    
    # 加载最佳模型并测试
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"Loaded best model from {checkpoint_path}")
    else:
        print(f"No checkpoint found, using current model weights")
    
    # 最终测试
    test_metrics = evaluate_dgraph(model, data, data.test_mask)
    
    print(f"\n=== Final Test Results for {model_name} ===")
    print(f"Test Acc: {test_metrics['acc']:.4f} | "
          f"F1: {test_metrics['f1_illegal']:.4f} | "
          f"AUC: {test_metrics['auc']:.4f}")

    # 保存结果到 Excel
    best_info = {
        'model_name': model_name,
        'epoch': best_epoch,
        'val_score': best_val_metric
    }
    excel_file = os.path.join('experiment_results', 'baseline', f'results_{model_name}_{DATASET_NAME}.xlsx')
    save_results_to_excel(excel_file, train_history, test_metrics, best_info)
    
    result = {
        'model_name': model_name,
        'train_history': train_history,
        'test_metrics': test_metrics,
        'best_epoch': best_epoch,
        'best_val_metric': best_val_metric,
        'best_val_f1': best_val_f1,
        'checkpoint_path': checkpoint_path
    }
    
    # 立即保存该模型的结果到Excel
    if save_excel:
        results_dir = os.path.join('experiment_results', 'baseline')
        os.makedirs(results_dir, exist_ok=True)
        # 使用“实验模型+实验时间+实验数据集.xlsx”的命名规范
        excel_path = os.path.join(results_dir, f'{model_name}_{timestamp}_{DATASET_NAME}.xlsx')
        
        # 读取现有的Excel文件（如果存在）
        existing_summary = pd.DataFrame()
        existing_sheets = []
        try:
            if os.path.exists(excel_path):
                with pd.ExcelFile(excel_path, engine='openpyxl') as xls:
                    existing_summary = pd.read_excel(xls, sheet_name='Summary')
                    existing_sheets = xls.sheet_names
        except Exception as e:
            # 如果文件损坏或读取失败，删除并重新创建
            write_log(f"Warning: Excel文件损坏或无法读取，将重新创建: {e}")
            if os.path.exists(excel_path):
                os.remove(excel_path)
            existing_summary = pd.DataFrame()
            existing_sheets = []
        
        # 创建当前模型的汇总数据
        summary_row = pd.DataFrame([{
            'Model': result['model_name'],
            'Best_Epoch': result['best_epoch'],
            f'Best_Val_{MONITOR_METRIC}': result['best_val_metric'],
            'Best_Val_F1_Illegal': result['best_val_f1'],
            'Test_Acc': result['test_metrics']['acc'],
            'Test_Precision_Illegal': result['test_metrics']['precision_illegal'],
            'Test_Recall_Illegal': result['test_metrics']['recall_illegal'],
            'Test_F1_Illegal': result['test_metrics']['f1_illegal'],
            'Test_AUC': result['test_metrics']['auc'],
        }])
        
        # 合并现有的汇总和新的行
        if not existing_summary.empty:
            df_summary = pd.concat([existing_summary, summary_row], ignore_index=True)
        else:
            df_summary = summary_row
        
        # 写入Excel
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 保存更新后的汇总表
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
            
            # 保存当前模型的训练历史
            if result['train_history']:
                df_history = pd.DataFrame(result['train_history'])
                sheet_name = f'{result["model_name"]}_History'
                if len(sheet_name) > 31:
                    sheet_name = sheet_name[:31]
                df_history.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # 保留其他模型的历史记录
            for sheet_name in existing_sheets:
                if sheet_name != 'Summary' and sheet_name not in [f'{result["model_name"]}_History']:
                    try:
                        df_existing = pd.read_excel(excel_path, sheet_name=sheet_name, engine='openpyxl')
                        df_existing.to_excel(writer, sheet_name=sheet_name, index=False)
                    except:
                        pass
        
        write_log(f"Results saved to {excel_path}")
        print(f"✓ 已保存 {model_name} 的结果到 {excel_path}")
        # 返回保存路径，便于后续汇总/打印
        result['excel_path'] = excel_path
    
    return result
