"""
基于高斯过程回归的合金材料弹性模量预测系统
演示脚本
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from gpr_alloy import (
    generate_alloy_data,
    create_kernel,
    GaussianProcessRegressor,
    train_gpr,
    evaluate_model,
    compare_kernels,
    analyze_extrapolation,
    calculate_sample_density,
    analyze_ci_density_correlation,
    analyze_prediction_uncertainty_quality,
    plot_prediction_ci,
    plot_prediction_vs_actual,
    plot_kernel_comparison,
    plot_density_ci_relation,
    plot_feature_importance,
    plot_uncertainty_calibration,
    plot_2d_decision_surface,
    save_figure
)


def main():
    """
    主函数：演示整个系统的功能
    """
    print("=" * 70)
    print("基于高斯过程回归的合金材料弹性模量预测系统")
    print("=" * 70)
    print()
    
    np.random.seed(42)
    
    print("1. 生成合金材料成分-工艺数据...")
    print("-" * 50)
    
    n_samples = 60
    dataset = generate_alloy_data(n_samples=n_samples, noise=0.05, random_state=42)
    
    X = dataset.X
    y = dataset.y.flatten()
    feature_names = dataset.feature_names
    
    print(f"  样本数量: {n_samples}")
    print(f"  特征数量: {len(feature_names)}")
    print(f"  特征名称: {feature_names}")
    print(f"  弹性模量范围: {y.min():.2f} - {y.max():.2f} GPa")
    print()
    
    print("2. 数据标准化...")
    print("-" * 50)
    
    X_scaled, y_scaled = dataset.scale_data()
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.3, random_state=42
    )
    
    print(f"  训练集大小: {X_train.shape[0]}")
    print(f"  测试集大小: {X_test.shape[0]}")
    print()
    
    print("3. 生成外延测试点（用于评估外延预测能力）...")
    print("-" * 50)
    
    X_extra, y_extra = dataset.generate_extrapolation_points(n_points=20)
    
    X_extra_scaled = dataset.scaler_X.transform(X_extra)
    y_extra_scaled = dataset.scaler_y.transform(y_extra.reshape(-1, 1)).flatten()
    
    print(f"  外延测试点数量: {X_extra.shape[0]}")
    print()
    
    print("4. 比较不同核函数的性能（RBF, Matérn, 组合核）...")
    print("-" * 50)
    
    kernel_types = ['rbf', 'matern', 'composite']
    
    kernel_results = compare_kernels(
        X_train, y_train,
        X_test, y_test,
        kernel_types=kernel_types,
        ard=True,
        n_splits=5,
        random_state=42,
        X_extra=X_extra_scaled,
        y_extra=y_extra_scaled
    )
    
    print()
    
    print("5. 详细分析最佳模型...")
    print("-" * 50)
    
    best_r2 = -np.inf
    best_kernel = None
    best_model = None
    
    for kernel_type, result in kernel_results.items():
        r2 = result['final_evaluation']['interpolation']['r2']
        if r2 > best_r2:
            best_r2 = r2
            best_kernel = kernel_type
            best_model = result['model']
    
    print(f"  最佳核函数: {best_kernel.upper()}")
    print(f"  最佳 R² (测试集): {best_r2:.4f}")
    print()
    
    feature_importance = best_model.get_feature_importance()
    if feature_importance is not None:
        print("  特征重要性（ARD）:")
        for name, imp in zip(feature_names, feature_importance):
            print(f"    {name}: {imp:.4f}")
        print()
    
    print("6. 外延预测可靠性分析...")
    print("-" * 50)
    
    extra_analysis = analyze_extrapolation(
        best_model, X_train, X_extra_scaled, y_extra_scaled
    )
    
    print(f"  外延 RMSE: {extra_analysis['metrics']['rmse']:.4f}")
    print(f"  外延 R²: {extra_analysis['metrics']['r2']:.4f}")
    print(f"  距离-误差相关性: {extra_analysis['correlation_distance_error']:.4f}")
    print(f"  距离-置信区间宽度相关性: {extra_analysis['correlation_distance_ci_width']:.4f}")
    print()
    
    print("7. 置信区间与样本密度相关性分析...")
    print("-" * 50)
    
    y_pred_test, y_std_test = best_model.predict(X_test, return_std=True)
    
    ci_widths_test = 2 * 1.96 * y_std_test
    
    y_test_original = dataset.inverse_transform_y(y_test)
    y_pred_test_original = dataset.inverse_transform_y(y_pred_test)
    y_std_test_original = dataset.inverse_transform_y_std(y_std_test)
    ci_widths_test_original = 2 * 1.96 * y_std_test_original
    
    ci_analysis = analyze_ci_density_correlation(
        X_train, X_test,
        ci_widths_test,
        y_true=y_test,
        y_pred=y_pred_test
    )
    
    for method, analysis in ci_analysis['density_analyses'].items():
        print(f"  方法: {method.upper()}")
        corr = analysis['correlations']['ci_width_vs_density']['pearson']
        print(f"    置信区间宽度与密度相关性 (Pearson): {corr['correlation']:.4f} (p={corr['p_value']:.4f})")
        
        corr_dist = analysis['correlations']['ci_width_vs_distance']['pearson']
        print(f"    置信区间宽度与距离相关性 (Pearson): {corr_dist['correlation']:.4f} (p={corr_dist['p_value']:.4f})")
    print()
    
    print("8. 不确定性校准分析...")
    print("-" * 50)
    
    calibration = analyze_prediction_uncertainty_quality(
        X_train, X_test, y_test, y_pred_test, y_std_test
    )
    
    print(f"  期望覆盖率: {calibration['expected_coverage']:.2%}")
    print(f"  实际覆盖率: {calibration['actual_coverage']:.2%}")
    print(f"  校准误差: {calibration['calibration_error']:.4f}")
    print()
    
    print("9. 生成可视化结果...")
    print("-" * 50)
    
    output_dir = os.path.join(os.path.dirname(__file__), 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    print("  绘制预测置信区间图...")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    plot_prediction_ci(
        y_test_original, y_pred_test_original, y_std_test_original,
        title='测试集预测值与95%置信区间',
        ax=ax1
    )
    save_figure(fig1, os.path.join(output_dir, 'prediction_ci.png'))
    
    print("  绘制预测值vs真实值图...")
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    plot_prediction_vs_actual(
        y_test_original, y_pred_test_original, y_std_test_original,
        title='预测值 vs 真实值（测试集）',
        ax=ax2
    )
    save_figure(fig2, os.path.join(output_dir, 'prediction_vs_actual.png'))
    
    print("  绘制核函数比较图...")
    fig3 = plot_kernel_comparison(
        kernel_results,
        metrics=['r2', 'rmse', 'coverage_95'],
        title='不同核函数性能比较'
    )
    save_figure(fig3, os.path.join(output_dir, 'kernel_comparison.png'))
    
    print("  绘制置信区间与密度关系图...")
    kde_analysis = ci_analysis['density_analyses']['kde']
    fig4 = plot_density_ci_relation(
        ci_widths_test_original,
        kde_analysis['test_densities'],
        kde_analysis['distances_to_train'],
        title='置信区间宽度与样本密度/训练点距离的关系'
    )
    save_figure(fig4, os.path.join(output_dir, 'ci_density_relation.png'))
    
    if feature_importance is not None:
        print("  绘制特征重要性图...")
        fig5 = plot_feature_importance(
            feature_importance,
            feature_names,
            title='特征重要性（ARD自动相关性确定）'
        )
        save_figure(fig5, os.path.join(output_dir, 'feature_importance.png'))
    
    print("  绘制不确定性校准图...")
    fig6 = plot_uncertainty_calibration(
        y_test, y_pred_test, y_std_test,
        title='不确定性校准分析'
    )
    save_figure(fig6, os.path.join(output_dir, 'uncertainty_calibration.png'))
    
    print("  绘制2D决策面图...")
    fig7 = plot_2d_decision_surface(
        best_model, X_train, y_train,
        feature_indices=(0, 1),
        feature_names=feature_names,
        title='2D决策面与不确定性（Al vs Cu）'
    )
    save_figure(fig7, os.path.join(output_dir, 'decision_surface.png'))
    
    print(f"  所有图表已保存到: {output_dir}")
    print()
    
    print("10. 新合金配方筛选示例...")
    print("-" * 50)
    
    n_candidates = 100
    X_candidates_scaled = np.random.uniform(-3, 3, (n_candidates, X_train.shape[1]))
    
    y_candidates_pred, y_candidates_std = best_model.predict(X_candidates_scaled, return_std=True)
    
    y_candidates_pred_original = dataset.inverse_transform_y(y_candidates_pred)
    y_candidates_std_original = dataset.inverse_transform_y_std(y_candidates_std)
    
    target_E = 90
    target_tolerance = 5
    
    suitable_mask = (y_candidates_pred_original >= target_E - target_tolerance) & \
                     (y_candidates_pred_original <= target_E + target_tolerance)
    
    suitable_indices = np.where(suitable_mask)[0]
    
    if len(suitable_indices) > 0:
        suitable_preds = y_candidates_pred_original[suitable_indices]
        suitable_stds = y_candidates_std_original[suitable_indices]
        
        low_uncertainty_idx = np.argsort(suitable_stds)[:5]
        
        print(f"  找到 {len(suitable_indices)} 个候选配方接近目标弹性模量 ({target_E} ± {target_tolerance} GPa)")
        print(f"  不确定性最低的前5个候选配方:")
        for i, idx in enumerate(low_uncertainty_idx):
            pred = suitable_preds[idx]
            std = suitable_stds[idx]
            ci_lower = pred - 1.96 * std
            ci_upper = pred + 1.96 * std
            print(f"    候选 {i+1}: 预测值 = {pred:.2f} GPa, "
                  f"95% CI = [{ci_lower:.2f}, {ci_upper:.2f}] GPa, "
                  f"不确定性 = {std:.2f} GPa")
    else:
        print(f"  未找到接近目标弹性模量 ({target_E} ± {target_tolerance} GPa) 的候选配方")
        print(f"  候选配方预测范围: {y_candidates_pred_original.min():.2f} - {y_candidates_pred_original.max():.2f} GPa")
    
    print()
    
    print("=" * 70)
    print("演示完成！")
    print("=" * 70)
    print()
    print("主要功能总结:")
    print("  1. 小样本成分-工艺数据生成（元素配比、热处理温度、冷却速率）")
    print("  2. 多种核函数支持: RBF、Matérn、组合核（RBF + Matérn）")
    print("  3. 自动相关性确定（ARD）特征选择")
    print("  4. 高斯过程回归建模，天然提供置信区间")
    print("  5. 不同核函数的泛化误差比较")
    print("  6. 外延预测可靠性分析")
    print("  7. 置信区间宽度与样本密度相关性分析")
    print("  8. 丰富的可视化功能")
    print("  9. 新合金配方快速筛选支持")
    print()


if __name__ == '__main__':
    main()
