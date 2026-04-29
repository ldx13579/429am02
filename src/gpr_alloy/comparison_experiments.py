import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

from .data_generation import AlloyDataset
from .gpr_model import GaussianProcessRegressor, train_gpr
from .deep_kernel_gp import DeepKernelGaussianProcess, create_deep_kernel_gp
from .kernels import create_kernel
from .evaluation import calculate_metrics


def run_comparison_experiment(X_train: np.ndarray,
                               y_train: np.ndarray,
                               X_test: np.ndarray,
                               y_test: np.ndarray,
                               X_extra: Optional[np.ndarray] = None,
                               y_extra: Optional[np.ndarray] = None,
                               dkgp_config: Optional[Dict[str, Any]] = None,
                               gpr_config: Optional[Dict[str, Any]] = None,
                               n_runs: int = 3,
                               random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    运行对比实验：比较DKGP和标准GPR的性能
    
    参数:
        X_train: 训练特征
        y_train: 训练目标
        X_test: 测试特征（内插）
        y_test: 测试目标
        X_extra: 外延测试特征（可选）
        y_extra: 外延测试目标（可选）
        dkgp_config: DKGP配置
        gpr_config: 标准GPR配置
        n_runs: 运行次数（用于稳定性评估）
        random_state: 随机种子
    
    返回:
        包含实验结果的字典
    """
    np.random.seed(random_state)
    
    input_dim = X_train.shape[1]
    
    if dkgp_config is None:
        dkgp_config = {
            'architecture': 'default',
            'latent_dim': input_dim * 2,
            'kernel_type': 'spectral_mixture',
            'n_mixtures': 5,
            'n_iterations': 5,
        }
    
    if gpr_config is None:
        gpr_config = {
            'kernel_type': 'rbf',
            'ard': True,
            'n_restarts': 5,
        }
    
    results = {
        'dkgp': {
            'interpolation': [],
            'extrapolation': [],
            'runtimes': [],
            'final_models': []
        },
        'gpr': {
            'interpolation': [],
            'extrapolation': [],
            'runtimes': [],
            'final_models': []
        }
    }
    
    for run in range(n_runs):
        print(f"\n{'='*50}")
        print(f"运行 {run + 1}/{n_runs}")
        print(f"{'='*50}")
        
        run_seed = random_state + run
        
        print("\n[1/2] 训练深度核高斯过程 (DKGP)...")
        import time
        start_time = time.time()
        
        try:
            dkgp = create_deep_kernel_gp(
                input_dim=input_dim,
                architecture=dkgp_config.get('architecture', 'default'),
                latent_dim=dkgp_config.get('latent_dim', input_dim * 2),
                kernel_type=dkgp_config.get('kernel_type', 'spectral_mixture'),
                n_mixtures=dkgp_config.get('n_mixtures', 5),
                random_state=run_seed
            )
            
            dkgp.fit(
                X_train, y_train,
                optimize=True,
                n_iterations=dkgp_config.get('n_iterations', 5),
                gpr_optimize_restarts=2,
                verbose=True
            )
            
            dkgp_time = time.time() - start_time
            results['dkgp']['runtimes'].append(dkgp_time)
            
            print(f"  DKGP训练时间: {dkgp_time:.2f}秒")
            
            print("  评估内插性能...")
            y_pred_test, y_std_test = dkgp.predict(X_test, return_std=True)
            dkgp_interp_metrics = calculate_metrics(y_test, y_pred_test, y_std_test)
            results['dkgp']['interpolation'].append(dkgp_interp_metrics)
            print(f"    R²: {dkgp_interp_metrics['r2']:.4f}")
            print(f"    RMSE: {dkgp_interp_metrics['rmse']:.4f}")
            
            if X_extra is not None and y_extra is not None:
                print("  评估外延性能...")
                y_pred_extra, y_std_extra = dkgp.predict(X_extra, return_std=True)
                dkgp_extra_metrics = calculate_metrics(y_extra, y_pred_extra, y_std_extra)
                results['dkgp']['extrapolation'].append(dkgp_extra_metrics)
                print(f"    R²: {dkgp_extra_metrics['r2']:.4f}")
                print(f"    RMSE: {dkgp_extra_metrics['rmse']:.4f}")
            
            results['dkgp']['final_models'].append(dkgp)
            
        except Exception as e:
            print(f"  DKGP训练失败: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n[2/2] 训练标准高斯过程 (GPR)...")
        start_time = time.time()
        
        try:
            gpr = train_gpr(
                X_train, y_train,
                kernel_type=gpr_config.get('kernel_type', 'rbf'),
                ard=gpr_config.get('ard', True),
                n_restarts=gpr_config.get('n_restarts', 5),
                random_state=run_seed
            )
            
            gpr_time = time.time() - start_time
            results['gpr']['runtimes'].append(gpr_time)
            
            print(f"  标准GPR训练时间: {gpr_time:.2f}秒")
            
            print("  评估内插性能...")
            y_pred_test_gpr, y_std_test_gpr = gpr.predict(X_test, return_std=True)
            gpr_interp_metrics = calculate_metrics(y_test, y_pred_test_gpr, y_std_test_gpr)
            results['gpr']['interpolation'].append(gpr_interp_metrics)
            print(f"    R²: {gpr_interp_metrics['r2']:.4f}")
            print(f"    RMSE: {gpr_interp_metrics['rmse']:.4f}")
            
            if X_extra is not None and y_extra is not None:
                print("  评估外延性能...")
                y_pred_extra_gpr, y_std_extra_gpr = gpr.predict(X_extra, return_std=True)
                gpr_extra_metrics = calculate_metrics(y_extra, y_pred_extra_gpr, y_std_extra_gpr)
                results['gpr']['extrapolation'].append(gpr_extra_metrics)
                print(f"    R²: {gpr_extra_metrics['r2']:.4f}")
                print(f"    RMSE: {gpr_extra_metrics['rmse']:.4f}")
            
            results['gpr']['final_models'].append(gpr)
            
        except Exception as e:
            print(f"  标准GPR训练失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*50)
    print("实验总结")
    print("="*50)
    
    summary = {}
    
    for model_type in ['dkgp', 'gpr']:
        summary[model_type] = {}
        
        for eval_type in ['interpolation', 'extrapolation']:
            metrics_list = results[model_type][eval_type]
            if metrics_list:
                summary[model_type][eval_type] = {}
                for metric in metrics_list[0].keys():
                    values = [m[metric] for m in metrics_list]
                    summary[model_type][eval_type][f'{metric}_mean'] = np.mean(values)
                    summary[model_type][eval_type][f'{metric}_std'] = np.std(values)
        
        if results[model_type]['runtimes']:
            summary[model_type]['runtime_mean'] = np.mean(results[model_type]['runtimes'])
            summary[model_type]['runtime_std'] = np.std(results[model_type]['runtimes'])
    
    results['summary'] = summary
    
    print("\n内插性能对比:")
    print(f"  {'模型':<15} {'R² (±std)':<20} {'RMSE (±std)':<20} {'覆盖率':<15}")
    for model_type in ['dkgp', 'gpr']:
        if 'interpolation' in summary[model_type]:
            s = summary[model_type]['interpolation']
            r2_mean = s.get('r2_mean', np.nan)
            r2_std = s.get('r2_std', np.nan)
            rmse_mean = s.get('rmse_mean', np.nan)
            rmse_std = s.get('rmse_std', np.nan)
            coverage_mean = s.get('coverage_95_mean', np.nan)
            print(f"  {model_type.upper():<15} {r2_mean:.4f}±{r2_std:.4f}  {rmse_mean:.4f}±{rmse_std:.4f}  {coverage_mean:.2%}")
    
    if X_extra is not None:
        print("\n外延性能对比:")
        print(f"  {'模型':<15} {'R² (±std)':<20} {'RMSE (±std)':<20} {'覆盖率':<15}")
        for model_type in ['dkgp', 'gpr']:
            if 'extrapolation' in summary[model_type]:
                s = summary[model_type]['extrapolation']
                r2_mean = s.get('r2_mean', np.nan)
                r2_std = s.get('r2_std', np.nan)
                rmse_mean = s.get('rmse_mean', np.nan)
                rmse_std = s.get('rmse_std', np.nan)
                coverage_mean = s.get('coverage_95_mean', np.nan)
                print(f"  {model_type.upper():<15} {r2_mean:.4f}±{r2_std:.4f}  {rmse_mean:.4f}±{rmse_std:.4f}  {coverage_mean:.2%}")
    
    return results


def run_small_sample_experiment(dataset: AlloyDataset,
                                 sample_sizes: List[int] = [20, 30, 40, 50],
                                 test_size: float = 0.3,
                                 n_runs: int = 3,
                                 random_state: int = 42) -> Dict[str, Any]:
    """
    小样本学习实验：研究不同训练样本数量对模型性能的影响
    
    参数:
        dataset: 合金数据集
        sample_sizes: 要测试的样本大小列表
        test_size: 测试集比例
        n_runs: 每个样本大小的运行次数
        random_state: 随机种子
    
    返回:
        包含实验结果的字典
    """
    np.random.seed(random_state)
    
    X = dataset.X
    y = dataset.y.flatten()
    
    input_dim = X.shape[1]
    
    X_scaled = dataset.scaler_X.fit_transform(X)
    y_scaled = dataset.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    X_extra, y_extra = dataset.generate_extrapolation_points(n_points=20)
    X_extra_scaled = dataset.scaler_X.transform(X_extra)
    y_extra_scaled = dataset.scaler_y.transform(y_extra.reshape(-1, 1)).flatten()
    
    results = {
        'sample_sizes': sample_sizes,
        'dkgp': {'interpolation': [], 'extrapolation': []},
        'gpr': {'interpolation': [], 'extrapolation': []}
    }
    
    for sample_size in sample_sizes:
        print(f"\n{'='*60}")
        print(f"样本大小: {sample_size}")
        print(f"{'='*60}")
        
        sample_results_dkgp_interp = []
        sample_results_dkgp_extra = []
        sample_results_gpr_interp = []
        sample_results_gpr_extra = []
        
        for run in range(n_runs):
            print(f"\n  运行 {run + 1}/{n_runs}")
            
            run_seed = random_state + sample_size * 100 + run
            
            indices = np.random.choice(len(X_scaled), size=int(len(X_scaled) * (1 - test_size)), replace=False)
            X_train = X_scaled[indices[:sample_size]]
            y_train = y_scaled[indices[:sample_size]]
            
            test_indices = np.setdiff1d(np.arange(len(X_scaled)), indices)
            X_test = X_scaled[test_indices]
            y_test = y_scaled[test_indices]
            
            print(f"    训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
            
            try:
                dkgp = create_deep_kernel_gp(
                    input_dim=input_dim,
                    architecture='default',
                    latent_dim=input_dim * 2,
                    kernel_type='spectral_mixture',
                    n_mixtures=5,
                    random_state=run_seed
                )
                
                dkgp.fit(X_train, y_train, optimize=True, n_iterations=3, verbose=False)
                
                y_pred_test, y_std_test = dkgp.predict(X_test, return_std=True)
                metrics_interp = calculate_metrics(y_test, y_pred_test, y_std_test)
                sample_results_dkgp_interp.append(metrics_interp)
                
                y_pred_extra, y_std_extra = dkgp.predict(X_extra_scaled, return_std=True)
                metrics_extra = calculate_metrics(y_extra_scaled, y_pred_extra, y_std_extra)
                sample_results_dkgp_extra.append(metrics_extra)
                
                print(f"    DKGP - 内插 R²: {metrics_interp['r2']:.4f}, 外延 R²: {metrics_extra['r2']:.4f}")
                
            except Exception as e:
                print(f"    DKGP失败: {e}")
            
            try:
                gpr = train_gpr(
                    X_train, y_train,
                    kernel_type='rbf',
                    ard=True,
                    n_restarts=3,
                    random_state=run_seed
                )
                
                y_pred_test_gpr, y_std_test_gpr = gpr.predict(X_test, return_std=True)
                metrics_interp_gpr = calculate_metrics(y_test, y_pred_test_gpr, y_std_test_gpr)
                sample_results_gpr_interp.append(metrics_interp_gpr)
                
                y_pred_extra_gpr, y_std_extra_gpr = gpr.predict(X_extra_scaled, return_std=True)
                metrics_extra_gpr = calculate_metrics(y_extra_scaled, y_pred_extra_gpr, y_std_extra_gpr)
                sample_results_gpr_extra.append(metrics_extra_gpr)
                
                print(f"    GPR - 内插 R²: {metrics_interp_gpr['r2']:.4f}, 外延 R²: {metrics_extra_gpr['r2']:.4f}")
                
            except Exception as e:
                print(f"    GPR失败: {e}")
        
        if sample_results_dkgp_interp:
            results['dkgp']['interpolation'].append({
                'r2_mean': np.mean([m['r2'] for m in sample_results_dkgp_interp]),
                'r2_std': np.std([m['r2'] for m in sample_results_dkgp_interp]),
                'rmse_mean': np.mean([m['rmse'] for m in sample_results_dkgp_interp]),
                'rmse_std': np.std([m['rmse'] for m in sample_results_dkgp_interp]),
            })
        else:
            results['dkgp']['interpolation'].append(None)
        
        if sample_results_dkgp_extra:
            results['dkgp']['extrapolation'].append({
                'r2_mean': np.mean([m['r2'] for m in sample_results_dkgp_extra]),
                'r2_std': np.std([m['r2'] for m in sample_results_dkgp_extra]),
                'rmse_mean': np.mean([m['rmse'] for m in sample_results_dkgp_extra]),
                'rmse_std': np.std([m['rmse'] for m in sample_results_dkgp_extra]),
            })
        else:
            results['dkgp']['extrapolation'].append(None)
        
        if sample_results_gpr_interp:
            results['gpr']['interpolation'].append({
                'r2_mean': np.mean([m['r2'] for m in sample_results_gpr_interp]),
                'r2_std': np.std([m['r2'] for m in sample_results_gpr_interp]),
                'rmse_mean': np.mean([m['rmse'] for m in sample_results_gpr_interp]),
                'rmse_std': np.std([m['rmse'] for m in sample_results_gpr_interp]),
            })
        else:
            results['gpr']['interpolation'].append(None)
        
        if sample_results_gpr_extra:
            results['gpr']['extrapolation'].append({
                'r2_mean': np.mean([m['r2'] for m in sample_results_gpr_extra]),
                'r2_std': np.std([m['r2'] for m in sample_results_gpr_extra]),
                'rmse_mean': np.mean([m['rmse'] for m in sample_results_gpr_extra]),
                'rmse_std': np.std([m['rmse'] for m in sample_results_gpr_extra]),
            })
        else:
            results['gpr']['extrapolation'].append(None)
    
    return results


def analyze_confidence_interval_reliability(models: Dict[str, Any],
                                             X_test: np.ndarray,
                                             y_test: np.ndarray,
                                             X_extra: Optional[np.ndarray] = None,
                                             y_extra: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    分析置信区间的可靠性
    
    参数:
        models: 模型字典 {'dkgp': model, 'gpr': model}
        X_test: 测试特征
        y_test: 测试目标
        X_extra: 外延特征（可选）
        y_extra: 外延目标（可选）
    
    返回:
        包含置信区间分析结果的字典
    """
    from scipy.stats import norm
    
    results = {}
    
    for model_name, model in models.items():
        if model is None:
            continue
        
        results[model_name] = {}
        
        y_pred, y_std = model.predict(X_test, return_std=True)
        
        confidence_levels = [0.80, 0.90, 0.95, 0.99]
        coverage_results = {}
        
        for conf in confidence_levels:
            z = norm.ppf((1 + conf) / 2)
            lower = y_pred - z * y_std
            upper = y_pred + z * y_std
            
            coverage = np.mean((y_test >= lower) & (y_test <= upper))
            coverage_results[conf] = {
                'expected': conf,
                'actual': coverage,
                'error': np.abs(coverage - conf)
            }
        
        results[model_name]['interpolation_coverage'] = coverage_results
        
        std_residuals = (y_test - y_pred) / (y_std + 1e-10)
        results[model_name]['std_residuals_stats'] = {
            'mean': np.mean(std_residuals),
            'std': np.std(std_residuals),
            'skewness': np.mean((std_residuals - np.mean(std_residuals)) ** 3) / (np.std(std_residuals) ** 3)
        }
        
        if X_extra is not None and y_extra is not None:
            y_pred_extra, y_std_extra = model.predict(X_extra, return_std=True)
            
            extra_coverage = {}
            for conf in confidence_levels:
                z = norm.ppf((1 + conf) / 2)
                lower = y_pred_extra - z * y_std_extra
                upper = y_pred_extra + z * y_std_extra
                
                coverage = np.mean((y_extra >= lower) & (y_extra <= upper))
                extra_coverage[conf] = {
                    'expected': conf,
                    'actual': coverage,
                    'error': np.abs(coverage - conf)
                }
            
            results[model_name]['extrapolation_coverage'] = extra_coverage
            
            std_residuals_extra = (y_extra - y_pred_extra) / (y_std_extra + 1e-10)
            results[model_name]['std_residuals_stats_extra'] = {
                'mean': np.mean(std_residuals_extra),
                'std': np.std(std_residuals_extra),
            }
    
    return results
