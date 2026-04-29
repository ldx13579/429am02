import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import KernelDensity, NearestNeighbors


def calculate_sample_density(X_train: np.ndarray, 
                              X_test: np.ndarray,
                              method: str = 'kde',
                              bandwidth: Optional[float] = None,
                              n_neighbors: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算测试点相对于训练集的样本密度
    
    参数:
        X_train: 训练集特征
        X_test: 测试集特征
        method: 密度计算方法 ('kde' 核密度估计, 'knn' k近邻距离)
        bandwidth: KDE带宽（如果为None则自动估计）
        n_neighbors: KNN方法的邻居数量
    
    返回:
        train_densities: 训练集各点的密度
        test_densities: 测试集各点的密度
    """
    if method == 'kde':
        if bandwidth is None:
            n_samples, n_features = X_train.shape
            bandwidth = n_samples ** (-1.0 / (n_features + 4))
        
        kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
        kde.fit(X_train)
        
        train_densities = np.exp(kde.score_samples(X_train))
        test_densities = np.exp(kde.score_samples(X_test))
        
    elif method == 'knn':
        nn = NearestNeighbors(n_neighbors=n_neighbors)
        nn.fit(X_train)
        
        train_distances, _ = nn.kneighbors(X_train)
        train_densities = 1.0 / (np.mean(train_distances, axis=1) + 1e-10)
        
        test_distances, _ = nn.kneighbors(X_test)
        test_densities = 1.0 / (np.mean(test_distances, axis=1) + 1e-10)
        
    else:
        raise ValueError(f"未知的密度计算方法: {method}")
    
    return train_densities, test_densities


def calculate_distance_to_nearest_train(X_train: np.ndarray, 
                                         X_test: np.ndarray) -> np.ndarray:
    """
    计算测试点到最近训练点的欧氏距离
    
    参数:
        X_train: 训练集特征
        X_test: 测试集特征
    
    返回:
        distances: 每个测试点到最近训练点的距离
    """
    distances = np.min(cdist(X_test, X_train, 'euclidean'), axis=1)
    return distances


def analyze_ci_density_correlation(X_train: np.ndarray,
                                    X_test: np.ndarray,
                                    ci_widths: np.ndarray,
                                    y_true: Optional[np.ndarray] = None,
                                    y_pred: Optional[np.ndarray] = None,
                                    density_methods: List[str] = ['kde', 'knn']) -> Dict[str, Any]:
    """
    分析置信区间宽度与样本密度之间的相关性
    
    参数:
        X_train: 训练集特征
        X_test: 测试集特征
        ci_widths: 置信区间宽度数组
        y_true: 真实目标值（可选，用于误差分析）
        y_pred: 预测值（可选，用于误差分析）
        density_methods: 密度计算方法列表
    
    返回:
        包含相关性分析结果的字典
    """
    results = {
        'ci_widths': ci_widths,
        'density_analyses': {},
        'correlations': {}
    }
    
    for method in density_methods:
        train_densities, test_densities = calculate_sample_density(
            X_train, X_test, method=method
        )
        
        distances = calculate_distance_to_nearest_train(X_train, X_test)
        
        ci_density_corr_pearson, ci_density_p_pearson = pearsonr(ci_widths, test_densities)
        ci_density_corr_spearman, ci_density_p_spearman = spearmanr(ci_widths, test_densities)
        
        ci_distance_corr_pearson, ci_distance_p_pearson = pearsonr(ci_widths, distances)
        ci_distance_corr_spearman, ci_distance_p_spearman = spearmanr(ci_widths, distances)
        
        method_results = {
            'train_densities': train_densities,
            'test_densities': test_densities,
            'distances_to_train': distances,
            'correlations': {
                'ci_width_vs_density': {
                    'pearson': {'correlation': ci_density_corr_pearson, 'p_value': ci_density_p_pearson},
                    'spearman': {'correlation': ci_density_corr_spearman, 'p_value': ci_density_p_spearman}
                },
                'ci_width_vs_distance': {
                    'pearson': {'correlation': ci_distance_corr_pearson, 'p_value': ci_distance_p_pearson},
                    'spearman': {'correlation': ci_distance_corr_spearman, 'p_value': ci_distance_p_spearman}
                }
            }
        }
        
        if y_true is not None and y_pred is not None:
            errors = np.abs(y_true - y_pred)
            
            error_density_corr_pearson, _ = pearsonr(errors, test_densities)
            error_density_corr_spearman, _ = spearmanr(errors, test_densities)
            
            error_distance_corr_pearson, _ = pearsonr(errors, distances)
            error_distance_corr_spearman, _ = spearmanr(errors, distances)
            
            method_results['error_analysis'] = {
                'errors': errors,
                'correlations': {
                    'error_vs_density': {
                        'pearson': error_density_corr_pearson,
                        'spearman': error_density_corr_spearman
                    },
                    'error_vs_distance': {
                        'pearson': error_distance_corr_pearson,
                        'spearman': error_distance_corr_spearman
                    }
                }
            }
        
        results['density_analyses'][method] = method_results
    
    return results


def analyze_prediction_uncertainty_quality(X_train: np.ndarray,
                                             X_test: np.ndarray,
                                             y_true: np.ndarray,
                                             y_pred: np.ndarray,
                                             y_std: np.ndarray,
                                             confidence: float = 0.95) -> Dict[str, Any]:
    """
    分析预测不确定性的质量（校准程度）
    
    参数:
        X_train: 训练集特征
        X_test: 测试集特征
        y_true: 真实值
        y_pred: 预测值
        y_std: 预测标准差
        confidence: 置信水平
    
    返回:
        包含不确定性质量分析的字典
    """
    from scipy.stats import norm
    
    z_score = norm.ppf((1 + confidence) / 2)
    
    ci_lower = y_pred - z_score * y_std
    ci_upper = y_pred + z_score * y_std
    ci_width = ci_upper - ci_lower
    
    coverage = np.mean((y_true >= ci_lower) & (y_true <= ci_upper))
    
    distances = calculate_distance_to_nearest_train(X_train, X_test)
    _, test_densities = calculate_sample_density(X_train, X_test, method='kde')
    
    sorted_indices = np.argsort(distances)
    n_bins = 5
    bin_size = len(sorted_indices) // n_bins
    
    bin_analyses = []
    for i in range(n_bins):
        start_idx = i * bin_size
        end_idx = (i + 1) * bin_size if i < n_bins - 1 else len(sorted_indices)
        bin_indices = sorted_indices[start_idx:end_idx]
        
        bin_y_true = y_true[bin_indices]
        bin_y_pred = y_pred[bin_indices]
        bin_y_std = y_std[bin_indices]
        bin_ci_lower = bin_y_pred - z_score * bin_y_std
        bin_ci_upper = bin_y_pred + z_score * bin_y_std
        
        bin_coverage = np.mean((bin_y_true >= bin_ci_lower) & (bin_y_true <= bin_ci_upper))
        bin_rmse = np.sqrt(np.mean((bin_y_true - bin_y_pred) ** 2))
        bin_avg_ci_width = np.mean(bin_ci_upper - bin_ci_lower)
        bin_avg_distance = np.mean(distances[bin_indices])
        bin_avg_density = np.mean(test_densities[bin_indices])
        
        bin_analyses.append({
            'bin_index': i,
            'coverage': bin_coverage,
            'rmse': bin_rmse,
            'avg_ci_width': bin_avg_ci_width,
            'avg_distance': bin_avg_distance,
            'avg_density': bin_avg_density,
            'sample_count': len(bin_indices)
        })
    
    results = {
        'expected_coverage': confidence,
        'actual_coverage': coverage,
        'calibration_error': np.abs(coverage - confidence),
        'ci_widths': ci_width,
        'distances': distances,
        'densities': test_densities,
        'bin_analyses': bin_analyses
    }
    
    return results


def identify_high_uncertainty_regions(X_train: np.ndarray,
                                       X_candidates: np.ndarray,
                                       model,
                                       uncertainty_threshold: Optional[float] = None,
                                       top_n: Optional[int] = 10) -> Dict[str, Any]:
    """
    识别高不确定性区域（用于主动学习或新配方探索）
    
    参数:
        X_train: 训练集特征
        X_candidates: 候选点特征
        model: 训练好的GPR模型
        uncertainty_threshold: 不确定性阈值（标准差）
        top_n: 返回不确定性最高的前N个点
    
    返回:
        包含高不确定性区域信息的字典
    """
    y_pred, y_std = model.predict(X_candidates, return_std=True)
    
    distances = calculate_distance_to_nearest_train(X_train, X_candidates)
    _, densities = calculate_sample_density(X_train, X_candidates, method='kde')
    
    if uncertainty_threshold is None:
        uncertainty_threshold = np.percentile(y_std, 80)
    
    high_uncertainty_mask = y_std > uncertainty_threshold
    high_uncertainty_indices = np.where(high_uncertainty_mask)[0]
    
    if top_n is not None:
        top_indices = np.argsort(y_std)[-top_n:]
        top_uncertainty = y_std[top_indices]
        top_predictions = y_pred[top_indices]
        top_distances = distances[top_indices]
        top_densities = densities[top_indices]
    else:
        top_indices = high_uncertainty_indices
        top_uncertainty = y_std[high_uncertainty_mask]
        top_predictions = y_pred[high_uncertainty_mask]
        top_distances = distances[high_uncertainty_mask]
        top_densities = densities[high_uncertainty_mask]
    
    results = {
        'all_uncertainties': y_std,
        'all_predictions': y_pred,
        'all_distances': distances,
        'all_densities': densities,
        'uncertainty_threshold': uncertainty_threshold,
        'high_uncertainty_count': np.sum(high_uncertainty_mask),
        'top_indices': top_indices,
        'top_uncertainties': top_uncertainty,
        'top_predictions': top_predictions,
        'top_distances': top_distances,
        'top_densities': top_densities
    }
    
    return results
