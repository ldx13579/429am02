import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from typing import Dict, List, Tuple, Optional, Any


def plot_prediction_ci(y_true: np.ndarray,
                        y_pred: np.ndarray,
                        y_std: np.ndarray,
                        confidence: float = 0.95,
                        title: str = '预测值与置信区间',
                        ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    绘制预测值、真实值和置信区间
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        y_std: 预测标准差
        confidence: 置信水平
        title: 图表标题
        ax: 可选的Matplotlib坐标轴对象
    
    返回:
        Matplotlib坐标轴对象
    """
    from scipy.stats import norm
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    z_score = norm.ppf((1 + confidence) / 2)
    ci_lower = y_pred - z_score * y_std
    ci_upper = y_pred + z_score * y_std
    
    sorted_indices = np.argsort(y_pred)
    y_true_sorted = y_true[sorted_indices]
    y_pred_sorted = y_pred[sorted_indices]
    ci_lower_sorted = ci_lower[sorted_indices]
    ci_upper_sorted = ci_upper[sorted_indices]
    
    x = np.arange(len(y_pred))
    
    ax.scatter(x, y_true_sorted, color='red', alpha=0.6, label='真实值', s=30)
    ax.plot(x, y_pred_sorted, color='blue', linewidth=2, label='预测均值')
    ax.fill_between(x, ci_lower_sorted, ci_upper_sorted, 
                    color='blue', alpha=0.2, label=f'{int(confidence*100)}% 置信区间')
    
    ax.set_xlabel('样本索引（按预测值排序）')
    ax.set_ylabel('弹性模量 (GPa)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_prediction_vs_actual(y_true: np.ndarray,
                               y_pred: np.ndarray,
                               y_std: Optional[np.ndarray] = None,
                               title: str = '预测值 vs 真实值',
                               ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    绘制预测值与真实值的散点图
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        y_std: 预测标准差（可选，用于误差棒）
        title: 图表标题
        ax: 可选的Matplotlib坐标轴对象
    
    返回:
        Matplotlib坐标轴对象
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='理想预测线')
    
    if y_std is not None:
        ax.errorbar(y_true, y_pred, yerr=1.96*y_std, fmt='o', 
                    color='blue', alpha=0.5, capsize=3, label='预测值 (95% CI)')
    else:
        ax.scatter(y_true, y_pred, color='blue', alpha=0.6, label='预测值', s=40)
    
    ax.set_xlabel('真实弹性模量 (GPa)')
    ax.set_ylabel('预测弹性模量 (GPa)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    return ax


def plot_kernel_comparison(kernel_results: Dict[str, Dict[str, Any]],
                            metrics: List[str] = ['r2', 'rmse', 'coverage_95'],
                            title: str = '不同核函数性能比较') -> plt.Figure:
    """
    绘制不同核函数的性能比较
    
    参数:
        kernel_results: compare_kernels的输出结果
        metrics: 要比较的指标列表
        title: 图表标题
    
    返回:
        Matplotlib图形对象
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]
    
    kernel_types = list(kernel_results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(kernel_types)))
    
    for ax_idx, metric in enumerate(metrics):
        ax = axes[ax_idx]
        
        interp_values = []
        extra_values = []
        labels = []
        
        for kernel_type in kernel_types:
            result = kernel_results[kernel_type]
            interp = result['final_evaluation']['interpolation']
            
            if metric in interp:
                interp_values.append(interp[metric])
            else:
                interp_values.append(None)
            
            if 'extrapolation' in result['final_evaluation']:
                extra = result['final_evaluation']['extrapolation']
                if metric in extra:
                    extra_values.append(extra[metric])
                else:
                    extra_values.append(None)
            else:
                extra_values.append(None)
            
            labels.append(kernel_type.upper())
        
        x = np.arange(len(kernel_types))
        width = 0.35
        
        valid_interp = [v is not None for v in interp_values]
        valid_extra = [v is not None for v in extra_values]
        
        if any(valid_interp):
            interp_bars = ax.bar(x[valid_interp] - width/2, 
                                  [v for v, valid in zip(interp_values, valid_interp) if valid],
                                  width, label='内插', color='skyblue', alpha=0.8)
        
        if any(valid_extra):
            extra_bars = ax.bar(x[valid_extra] + width/2,
                                 [v for v, valid in zip(extra_values, valid_extra) if valid],
                                 width, label='外延', color='salmon', alpha=0.8)
        
        ax.set_xlabel('核函数类型')
        ax.set_ylabel(metric.upper())
        ax.set_title(f'{metric.upper()} 比较')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_density_ci_relation(ci_widths: np.ndarray,
                              densities: np.ndarray,
                              distances: Optional[np.ndarray] = None,
                              title: str = '置信区间宽度与样本密度的关系') -> plt.Figure:
    """
    绘制置信区间宽度与样本密度/距离的关系
    
    参数:
        ci_widths: 置信区间宽度
        densities: 样本密度
        distances: 到最近训练点的距离（可选）
        title: 图表标题
    
    返回:
        Matplotlib图形对象
    """
    from scipy.stats import pearsonr, spearmanr
    
    if distances is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        axes = [ax]
    
    ax1 = axes[0]
    
    corr_pearson, p_pearson = pearsonr(ci_widths, densities)
    corr_spearman, p_spearman = spearmanr(ci_widths, densities)
    
    ax1.scatter(densities, ci_widths, color='purple', alpha=0.6, s=40)
    
    z = np.polyfit(densities, ci_widths, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(densities.min(), densities.max(), 100)
    ax1.plot(x_fit, p(x_fit), 'r--', linewidth=2, label='趋势线')
    
    ax1.set_xlabel('样本密度')
    ax1.set_ylabel('置信区间宽度')
    ax1.set_title(f'置信区间宽度 vs 样本密度\n'
                  f'Pearson r = {corr_pearson:.3f} (p={p_pearson:.3f})\n'
                  f'Spearman ρ = {corr_spearman:.3f} (p={p_spearman:.3f})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    if distances is not None and len(axes) > 1:
        ax2 = axes[1]
        
        corr_pearson_d, p_pearson_d = pearsonr(ci_widths, distances)
        corr_spearman_d, p_spearman_d = spearmanr(ci_widths, distances)
        
        ax2.scatter(distances, ci_widths, color='green', alpha=0.6, s=40)
        
        z = np.polyfit(distances, ci_widths, 1)
        p = np.poly1d(z)
        x_fit = np.linspace(distances.min(), distances.max(), 100)
        ax2.plot(x_fit, p(x_fit), 'r--', linewidth=2, label='趋势线')
        
        ax2.set_xlabel('到最近训练点的距离')
        ax2.set_ylabel('置信区间宽度')
        ax2.set_title(f'置信区间宽度 vs 训练点距离\n'
                      f'Pearson r = {corr_pearson_d:.3f} (p={p_pearson_d:.3f})\n'
                      f'Spearman ρ = {corr_spearman_d:.3f} (p={p_spearman_d:.3f})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_feature_importance(feature_importance: np.ndarray,
                             feature_names: List[str],
                             title: str = '特征重要性（ARD）') -> plt.Figure:
    """
    绘制ARD特征重要性
    
    参数:
        feature_importance: 特征重要性分数
        feature_names: 特征名称列表
        title: 图表标题
    
    返回:
        Matplotlib图形对象
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sorted_indices = np.argsort(feature_importance)[::-1]
    sorted_importance = feature_importance[sorted_indices]
    sorted_names = [feature_names[i] for i in sorted_indices]
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_indices)))
    
    bars = ax.barh(range(len(sorted_indices)), sorted_importance, color=colors, alpha=0.8)
    
    ax.set_yticks(range(len(sorted_indices)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('重要性分数 (1/ℓ²)')
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    for i, (bar, imp) in enumerate(zip(bars, sorted_importance)):
        ax.text(bar.get_width() + max(sorted_importance) * 0.01, 
                bar.get_y() + bar.get_height()/2,
                f'{imp:.3f}',
                va='center')
    
    plt.tight_layout()
    
    return fig


def plot_uncertainty_calibration(y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  y_std: np.ndarray,
                                  title: str = '不确定性校准分析') -> plt.Figure:
    """
    绘制不确定性校准图（可靠性图）
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        y_std: 预测标准差
        title: 图表标题
    
    返回:
        Matplotlib图形对象
    """
    from scipy.stats import norm
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    
    expected_coverages = np.linspace(0.1, 0.95, 10)
    actual_coverages = []
    
    for conf in expected_coverages:
        z = norm.ppf((1 + conf) / 2)
        lower = y_pred - z * y_std
        upper = y_pred + z * y_std
        coverage = np.mean((y_true >= lower) & (y_true <= upper))
        actual_coverages.append(coverage)
    
    ax1.plot(expected_coverages, actual_coverages, 'bo-', linewidth=2, markersize=8, label='实际覆盖率')
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='理想校准')
    ax1.fill_between(expected_coverages, expected_coverages, actual_coverages, alpha=0.2)
    
    ax1.set_xlabel('期望覆盖率')
    ax1.set_ylabel('实际覆盖率')
    ax1.set_title('可靠性图（校准曲线）')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    ax2 = axes[1]
    
    standardized_residuals = (y_true - y_pred) / y_std
    
    ax2.hist(standardized_residuals, bins=20, color='steelblue', alpha=0.7, edgecolor='black', density=True)
    
    x = np.linspace(-4, 4, 100)
    ax2.plot(x, norm.pdf(x, 0, 1), 'r--', linewidth=2, label='标准正态分布')
    
    ax2.set_xlabel('标准化残差')
    ax2.set_ylabel('密度')
    ax2.set_title(f'标准化残差分布\n均值={np.mean(standardized_residuals):.3f}, 标准差={np.std(standardized_residuals):.3f}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_2d_decision_surface(model,
                              X_train: np.ndarray,
                              y_train: np.ndarray,
                              feature_indices: Tuple[int, int] = (0, 1),
                              feature_names: Optional[List[str]] = None,
                              n_grid: int = 50,
                              title: str = '2D决策面与不确定性') -> plt.Figure:
    """
    绘制2D决策面和不确定性（选择两个特征进行可视化）
    
    参数:
        model: 训练好的GPR模型
        X_train: 训练集特征
        y_train: 训练集目标值
        feature_indices: 要可视化的两个特征的索引
        feature_names: 特征名称列表
        n_grid: 网格点数
        title: 图表标题
    
    返回:
        Matplotlib图形对象
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    f1, f2 = feature_indices
    
    x1_min, x1_max = X_train[:, f1].min() - 1, X_train[:, f1].max() + 1
    x2_min, x2_max = X_train[:, f2].min() - 1, X_train[:, f2].max() + 1
    
    x1_grid, x2_grid = np.meshgrid(np.linspace(x1_min, x1_max, n_grid),
                                    np.linspace(x2_min, x2_max, n_grid))
    
    X_mean = np.mean(X_train, axis=0)
    X_grid = np.zeros((n_grid * n_grid, X_train.shape[1]))
    X_grid[:, f1] = x1_grid.flatten()
    X_grid[:, f2] = x2_grid.flatten()
    for i in range(X_train.shape[1]):
        if i != f1 and i != f2:
            X_grid[:, i] = X_mean[i]
    
    y_pred, y_std = model.predict(X_grid, return_std=True)
    
    y_pred_2d = y_pred.reshape(n_grid, n_grid)
    y_std_2d = y_std.reshape(n_grid, n_grid)
    
    ax1 = axes[0]
    contour1 = ax1.contourf(x1_grid, x2_grid, y_pred_2d, cmap='viridis', alpha=0.8)
    scatter1 = ax1.scatter(X_train[:, f1], X_train[:, f2], c=y_train, 
                            cmap='viridis', edgecolors='black', s=50, zorder=5)
    fig.colorbar(contour1, ax=ax1, label='预测弹性模量 (GPa)')
    
    name1 = feature_names[f1] if feature_names else f'特征 {f1}'
    name2 = feature_names[f2] if feature_names else f'特征 {f2}'
    
    ax1.set_xlabel(name1)
    ax1.set_ylabel(name2)
    ax1.set_title('预测均值')
    
    ax2 = axes[1]
    contour2 = ax2.contourf(x1_grid, x2_grid, y_std_2d, cmap='RdYlBu_r', alpha=0.8)
    scatter2 = ax2.scatter(X_train[:, f1], X_train[:, f2], color='black', 
                            edgecolors='white', s=50, zorder=5, label='训练点')
    fig.colorbar(contour2, ax=ax2, label='预测标准差 (GPa)')
    
    ax2.set_xlabel(name1)
    ax2.set_ylabel(name2)
    ax2.set_title('预测不确定性（标准差）')
    ax2.legend()
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def save_figure(fig: plt.Figure, filepath: str, dpi: int = 150, **kwargs) -> None:
    """
    保存图形到文件
    
    参数:
        fig: Matplotlib图形对象
        filepath: 保存路径
        dpi: 分辨率
        **kwargs: 其他传递给savefig的参数
    """
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', **kwargs)
    plt.close(fig)
