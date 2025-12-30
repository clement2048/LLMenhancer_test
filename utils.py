"""
工具函数模块 - 日志、结果保存等
"""
import os
import pandas as pd


def create_log_function(log_file):
    """
    创建日志函数
    
    Args:
        log_file: 日志文件路径
    
    Returns:
        log_fn: 日志函数
    """
    def write_log(msg):
        print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    return write_log


def save_results_to_excel(excel_file, train_history, test_metrics, 
                          best_epoch, best_val_metric, best_val_f1, monitor_metric):
    """
    保存训练历史和测试结果到 Excel
    
    Args:
        excel_file: Excel 文件路径
        train_history: 训练历史列表
        test_metrics: 测试指标字典
        best_epoch: 最佳 epoch
        best_val_metric: 最佳验证指标值
        best_val_f1: 最佳验证 F1 值
        monitor_metric: 监控的指标名称
    """
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        # Sheet1: 训练历史
        df_history = pd.DataFrame(train_history)
        df_history.to_excel(writer, sheet_name='Training History', index=False)
        
        # Sheet2: 最终测试结果
        df_test = pd.DataFrame([{
            'Model': 'LLM Enhanced GNN',
            'Best_Epoch': best_epoch,
            f'Best_Val_{monitor_metric.upper()}': best_val_metric,
            'Best_Val_F1': best_val_f1,
            'Test_Total': test_metrics['total'],
            'Test_Correct': test_metrics['correct'],
            'Test_Wrong': test_metrics['wrong'],
            'Pred_Normal': test_metrics['pred_normal'],
            'Pred_Fraud': test_metrics['pred_fraud'],
            'Global_Acc': test_metrics['acc'],
            'Fraud_Precision': test_metrics['precision'],
            'Fraud_Recall': test_metrics['recall'],
            'Fraud_F1': test_metrics['f1'],
            'AUC': test_metrics['auc'],
        }])
        df_test.to_excel(writer, sheet_name='Test Results', index=False)
        
        # Sheet3: 测试集各类别统计
        class_stats_list = []
        for cls, stats in test_metrics['class_stats'].items():
            class_stats_list.append({
                'Class': cls,
                'Total': stats['total'],
                'Correct': stats['correct'],
                'Wrong': stats['wrong'],
                'Accuracy': stats['correct'] / stats['total']
            })
        df_class = pd.DataFrame(class_stats_list)
        df_class.to_excel(writer, sheet_name='Class Statistics', index=False)


def log_training_metrics(epoch, train_result, val_metrics, write_log):
    """
    记录单个 epoch 的训练和验证指标
    
    Args:
        epoch: 当前 epoch
        train_result: 训练结果字典
        val_metrics: 验证指标字典
        write_log: 日志函数
    """
    # 训练集统计
    train_msg = (
        f"Epoch {epoch:03d}, Loss: {train_result['loss']:.4f}\n"
        f"  Train: {train_result['total']:,} 节点, "
        f"正确: {train_result['correct']:,}, "
        f"错误: {train_result['wrong']:,} "
        f"({train_result['correct']/train_result['total']*100:.2f}%)"
    )
    
    # 验证集统计
    val_msg = (
        f"  Val: {val_metrics['total']:,} 节点, "
        f"正确: {val_metrics['correct']:,}, "
        f"错误: {val_metrics['wrong']:,} "
        f"({val_metrics['correct']/val_metrics['total']*100:.2f}%)\n"
        f"  Val Metrics (全局 Acc + 欺诈类指标):\n"
        f"    全局 Acc: {val_metrics['acc']:.4f}\n"
        f"    欺诈类 Precision: {val_metrics['precision']:.4f}, "
        f"Recall: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}\n"
        f"    AUC: {val_metrics['auc']:.4f}"
    )
    
    # 欺诈类详细统计
    fraud_stats = val_metrics['class_stats'].get(1, {})
    if fraud_stats:
        class_msg = (
            f"  欺诈类详情: TP={fraud_stats.get('tp', 0)}, "
            f"FP={fraud_stats.get('fp', 0)}, "
            f"FN={fraud_stats.get('fn', 0)}"
        )
    else:
        class_msg = "  欺诈类详情: 无数据"
    
    write_log(train_msg)
    write_log(val_msg)
    write_log(class_msg)
    write_log("-" * 80)


def log_test_results(test_metrics, best_epoch, best_val_metric, best_val_f1, monitor_metric, write_log):
    """
    记录最终测试结果
    
    Args:
        test_metrics: 测试指标字典
        best_epoch: 最佳 epoch
        best_val_metric: 最佳验证指标值
        best_val_f1: 最佳验证 F1 值
        monitor_metric: 监控的指标名称
        write_log: 日志函数
    """
    write_log("\n=== Final Test Results ===")
    write_log(f"Best epoch (by {monitor_metric}): {best_epoch}, best val {monitor_metric}: {best_val_metric:.4f}, best val F1: {best_val_f1:.4f}")
    write_log(f"Test: {test_metrics['total']:,} 节点")
    write_log(f"  全局正确预测: {test_metrics['correct']:,} ({test_metrics['correct']/test_metrics['total']*100:.2f}%)")
    write_log(f"  全局错误预测: {test_metrics['wrong']:,} ({test_metrics['wrong']/test_metrics['total']*100:.2f}%)")
    write_log(f"\n预测类别分布:")
    write_log(f"  预测为正常的节点数: {test_metrics['pred_normal']:,}")
    write_log(f"  预测为异常的节点数: {test_metrics['pred_fraud']:,}")
    write_log(f"\n全局 Acc + 欺诈类指标:")
    write_log(f"  全局 Acc: {test_metrics['acc']:.4f}")
    write_log(f"  欺诈类 Precision: {test_metrics['precision']:.4f}")
    write_log(f"  欺诈类 Recall: {test_metrics['recall']:.4f}")
    write_log(f"  欺诈类 F1: {test_metrics['f1']:.4f}")
    write_log(f"  AUC: {test_metrics['auc']:.4f}")
    
    fraud_stats = test_metrics['class_stats'].get(1, {})
    if fraud_stats:
        write_log(f"\n欺诈类详细统计:")
        write_log(f"  真实欺诈节点: {fraud_stats['total']:,}")
        write_log(f"  True Positive (正确识别): {fraud_stats['tp']:,}")
        write_log(f"  False Positive (误报): {fraud_stats['fp']:,}")
        write_log(f"  False Negative (漏报): {fraud_stats['fn']:,}")
        write_log(f"  Precision: {fraud_stats['precision']:.4f} (预测为欺诈中实际欺诈的比例)")
        write_log(f"  Recall: {fraud_stats['recall']:.4f} (实际欺诈中被识别的比例)")
