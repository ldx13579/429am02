import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from .gpr_model import GaussianProcessRegressor, train_gpr
from .kernels import create_kernel


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                      y_std: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    计算回归评估指标
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        y_std: 预测标准差（用于计算覆盖概率）
    
    返回:
        包含评估指标的字典
    """
    metrics = {}
    
    metrics['mse'] = mean_squared_error(y_true, y_pred)
    metrics['rmse'] = np.sqrt(metrics['mse'])
    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    metrics['r2'] = r2_score(y_true, y_pred)
    
    if y_std is not None:
        from scipy.stats import norm
        
        z_score = norm.ppf(0.975)
        lower = y_pred - z_score * y_std
        upper = y_pred + z_score * y_std
        
        coverage = np.mean((y_true >= lower) & (y_true <= upper))
        metrics['coverage_95'] = coverage
        
        avg_width = np.mean(2 * z_score * y_std)
        metrics['avg_ci_width_95'] = avg_width
        
        nll = np.mean(0.5 * np.log(2 * np.pi * y_std ** 2) + 
                      0.5 * ((y_true - y_pred) / y_std) ** 2)
        metrics['nll'] = nll
    
    return metrics


def cross_validate(model_fn, X: np.ndarray, y: np.ndarray,
                   n_splits: int = 5,
                   random_state: int = 42) -> Tuple[List[Dict[str, float]], List[GaussianProcessRegressor]]:
    """
    执行K折交叉验证
    
    参数:
        model_fn: 创建模型的函数
        X: 特征矩阵
        y: 目标值
        n_splits: 折数
        random_state: 随机种子
    
    返回:
        每折的评估指标列表和模型列表
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    metrics_list = []
    models_list = []
    
    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = model_fn()
        model.fit(X_train, y_train, optimize=True)
        
        y_pred, y_std = model.predict(X_val, return_std=True)
        
        metrics = calculate_metrics(y_val, y_pred, y_std)
        metrics_list.append(metrics)
        models_list.append(model)
    
    return metrics_list, models_list


def evaluate_model(model: GaussianProcessRegressor,
                   X_test: np.ndarray, y_test: np.ndarray,
                   X_extra: Optional[np.ndarray] = None,
                   y_extra: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    评估模型性能，包括内插和外延预测
    
    参数:
        model: 训练好的GPR模型
        X_test: 测试集特征（内插）
        y_test: 测试集目标值
        X_extra: 外延测试集特征（可选）
        y_extra: 外延测试集目标值（可选）
    
    返回:
        包含评估结果的字典
    """
    results = {}
    
    y_pred_test, y_std_test = model.predict(X_test, return_std=True)
    results['interpolation'] = calculate_metrics(y_test, y_pred_test, y_std_test)
    
    if X_extra is not None and y_extra is not None:
        y_pred_extra, y_std_extra = model.predict(X_extra, return_std=True)
        results['extrapolation'] = calculate_metrics(y_extra, y_pred_extra, y_std_extra)
    
    feature_importance = model.get_feature_importance()
    if feature_importance is not None:
        results['feature_importance'] = feature_importance
    
    results['marginal_log_likelihood'] = model.get_marginal_log_likelihood()
    results['kernel_params'] = model.get_kernel_params()
    
    return results


def compare_kernels(X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray,
                    kernel_types: List[str] = ['rbf', 'matern', 'composite'],
                    ard: bool = True,
                    n_splits: int = 5,
                    random_state: int = 42,
                    X_extra: Optional[np.ndarray] = None,
                    y_extra: Optional[np.ndarray] = None) -> Dict[str, Dict[str, Any]]:
    """
    比较不同核函数的性能
    
    参数:
        X_train: 训练集特征
        y_train: 训练集目标值
        X_test: 测试集特征
        y_test: 测试集目标值
        kernel_types: 要比较的核函数类型列表
        ard: 是否启用ARD
        n_splits: 交叉验证折数
        random_state: 随机种子
        X_extra: 外延测试集特征（可选）
        y_extra: 外延测试集目标值（可选）
    
    返回:
        每种核函数的评估结果字典
    """
    np.random.seed(random_state)
    
    n_features = X_train.shape[1]
    
    results = {}
    
    for kernel_type in kernel_types:
        print(f"正在评估核函数: {kernel_type}")
        
        def create_model():
            kernel = create_kernel(kernel_type, ard=ard, n_features=n_features)
            return GaussianProcessRegressor(kernel=kernel, random_state=random_state)
        
        cv_metrics, cv_models = cross_validate(
            create_model, X_train, y_train,
            n_splits=n_splits, random_state=random_state
        )
        
        final_model = create_model()
        final_model.fit(X_train, y_train, optimize=True)
        
        final_eval = evaluate_model(
            final_model, X_test, y_test,
            X_extra=X_extra, y_extra=y_extra
        )
        
        cv_summary = {}
        for metric in cv_metrics[0].keys():
            values = [m[metric] for m in cv_metrics]
            cv_summary[f'{metric}_mean'] = np.mean(values)
            cv_summary[f'{metric}_std'] = np.std(values)
        
        results[kernel_type] = {
            'cross_validation_summary': cv_summary,
            'cross_validation_metrics': cv_metrics,
            'final_evaluation': final_eval,
            'model': final_model,
            'cv_models': cv_models
        }
        
        print(f"  R² (测试集): {final_eval['interpolation']['r2']:.4f}")
        print(f"  RMSE (测试集): {final_eval['interpolation']['rmse']:.4f}")
        if 'extrapolation' in final_eval:
            print(f"  R² (外延): {final_eval['extrapolation']['r2']:.4f}")
            print(f"  RMSE (外延): {final_eval['extrapolation']['rmse']:.4f}")
        print()
    
    return results


def analyze_extrapolation(model: GaussianProcessRegressor,
                          X_train: np.ndarray, X_extra: np.ndarray,
                          y_extra: np.ndarray) -> Dict[str, Any]:
    """
    分析模型的外延预测可靠性
    
    参数:
        model: 训练好的GPR模型
        X_train: 训练集特征
        X_extra: 外延测试集特征
        y_extra: 外延测试集目标值
    
    返回:
        包含外延分析结果的字典
    """
    from scipy.spatial.distance import cdist
    
    y_pred, y_std = model.predict(X_extra, return_std=True)
    
    dist_to_train = np.min(cdist(X_extra, X_train, 'euclidean'), axis=1)
    
    errors = np.abs(y_pred - y_extra)
    ci_widths = 2 * 1.96 * y_std
    
    metrics = calculate_metrics(y_extra, y_pred, y_std)
    
    dist_error_corr = np.corrcoef(dist_to_train, errors)[0, 1] if len(errors) > 1 else np.nan
    dist_ci_corr = np.corrcoef(dist_to_train, ci_widths)[0, 1] if len(ci_widths) > 1 else np.nan
    
    results = {
        'metrics': metrics,
        'distances_to_train': dist_to_train,
        'errors': errors,
        'ci_widths': ci_widths,
        'predictions': y_pred,
        'true_values': y_extra,
        'std_devs': y_std,
        'correlation_distance_error': dist_error_corr,
        'correlation_distance_ci_width': dist_ci_corr
    }
    
    return results


def generate_comparison_summary(kernel_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    生成核函数比较的摘要信息
    
    参数:
        kernel_results: compare_kernels的输出结果
    
    返回:
        包含摘要信息的字典
    """
    summary = {
        'interpolation': {},
        'extrapolation': {},
        'ranking': {}
    }
    
    metrics_to_compare = ['r2', 'rmse', 'mae', 'coverage_95', 'nll']
    
    for metric in metrics_to_compare:
        summary['interpolation'][metric] = {}
        summary['extrapolation'][metric] = {}
        
        for kernel_type, result in kernel_results.items():
            interp = result['final_evaluation']['interpolation']
            if metric in interp:
                summary['interpolation'][metric][kernel_type] = interp[metric]
            
            if 'extrapolation' in result['final_evaluation']:
                extra = result['final_evaluation']['extrapolation']
                if metric in extra:
                    summary['extrapolation'][metric][kernel_type] = extra[metric]
    
    for metric, values in summary['interpolation'].items():
        if values:
            if metric in ['r2', 'coverage_95']:
                ranked = sorted(values.items(), key=lambda x: x[1], reverse=True)
            else:
                ranked = sorted(values.items(), key=lambda x: x[1])
            summary['ranking'][f'interpolation_{metric}'] = ranked
    
    for metric, values in summary['extrapolation'].items():
        if values:
            if metric in ['r2', 'coverage_95']:
                ranked = sorted(values.items(), key=lambda x: x[1], reverse=True)
            else:
                ranked = sorted(values.items(), key=lambda x: x[1])
            summary['ranking'][f'extrapolation_{metric}'] = ranked
    
    return summary
