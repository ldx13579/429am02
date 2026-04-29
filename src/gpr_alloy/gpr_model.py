import numpy as np
from typing import Tuple, Optional, List, Dict, Any
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular
from .kernels import Kernel, RBF, Matern, CompositeKernel


class GaussianProcessRegressor:
    """
    高斯过程回归模型
    
    支持：
    - 多种核函数（RBF, Matérn, 组合核）
    - 自动相关性确定（ARD）
    - 置信区间预测
    - 超参数优化
    """
    
    def __init__(self, kernel: Kernel, noise_level: float = 1e-6,
                 random_state: int = 42,
                 extrapolation_warning: bool = True,
                 extrapolation_threshold_factor: float = 2.0):
        """
        初始化高斯过程回归模型
        
        参数:
            kernel: 核函数实例
            noise_level: 观测噪声水平（正则化参数）
            random_state: 随机种子
            extrapolation_warning: 是否启用外推检测警告
            extrapolation_threshold_factor: 外推阈值因子（相对于训练集内部最大距离的倍数）
        """
        self.kernel = kernel
        self.noise_level = noise_level
        self.random_state = random_state
        self.extrapolation_warning = extrapolation_warning
        self.extrapolation_threshold_factor = extrapolation_threshold_factor
        np.random.seed(random_state)
        
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        
        self.L: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.is_trained = False
        
        self.optimization_history: List[Dict[str, Any]] = []
        
        self._train_max_internal_distance: Optional[float] = None
        self._extrapolation_threshold: Optional[float] = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, 
            optimize: bool = True,
            n_restarts: int = 5) -> 'GaussianProcessRegressor':
        """
        训练高斯过程回归模型
        
        参数:
            X: 训练特征矩阵 (n_samples, n_features)
            y: 训练目标值 (n_samples,)
            optimize: 是否优化超参数
            n_restarts: 超参数优化的重启次数（使用不同的初始点）
        
        返回:
            训练后的模型实例
        """
        self.X_train = X.copy()
        self.y_train = y.copy().flatten()
        
        if optimize:
            self._optimize_hyperparameters(n_restarts=n_restarts)
        
        self._compute_posterior()
        self.is_trained = True
        
        self._compute_train_distance_stats()
        
        return self
    
    def _compute_train_distance_stats(self) -> None:
        """
        计算训练集内部的距离统计，用于外推检测
        """
        from scipy.spatial.distance import pdist
        
        if self.X_train is None or self.X_train.shape[0] < 2:
            return
        
        pairwise_distances = pdist(self.X_train, 'euclidean')
        
        if len(pairwise_distances) > 0:
            self._train_max_internal_distance = np.max(pairwise_distances)
            self._extrapolation_threshold = (
                self._train_max_internal_distance * self.extrapolation_threshold_factor
            )
    
    def _check_extrapolation(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        检测测试点是否在外推区域
        
        参数:
            X_test: 测试特征矩阵
        
        返回:
            包含外推检测结果的字典
        """
        from scipy.spatial.distance import cdist
        
        result = {
            'is_extrapolation': False,
            'extrapolation_indices': [],
            'max_distance': 0.0,
            'threshold': self._extrapolation_threshold,
            'train_max_distance': self._train_max_internal_distance
        }
        
        if not self.extrapolation_warning:
            return result
        
        if self._extrapolation_threshold is None:
            return result
        
        if self.X_train is None:
            return result
        
        distances_to_train = np.min(cdist(X_test, self.X_train, 'euclidean'), axis=1)
        
        extrapolation_mask = distances_to_train > self._extrapolation_threshold
        extrapolation_indices = np.where(extrapolation_mask)[0]
        
        if len(extrapolation_indices) > 0:
            result['is_extrapolation'] = True
            result['extrapolation_indices'] = extrapolation_indices.tolist()
            result['max_distance'] = np.max(distances_to_train[extrapolation_indices])
        
        return result
    
    def _warn_extrapolation(self, X_test: np.ndarray) -> None:
        """
        如果检测到外推，打印警告信息
        """
        if not self.extrapolation_warning:
            return
        
        result = self._check_extrapolation(X_test)
        
        if result['is_extrapolation']:
            n_extra = len(result['extrapolation_indices'])
            max_dist = result['max_distance']
            threshold = result['threshold']
            
            print(f"[警告] 检测到 {n_extra} 个测试点位于外推区域！")
            print(f"  最大距离到训练集: {max_dist:.4f}")
            print(f"  外推阈值: {threshold:.4f}")
            print(f"  训练集内部最大距离: {result['train_max_distance']:.4f}")
            if n_extra <= 10:
                print(f"  外推点索引: {result['extrapolation_indices']}")
            else:
                print(f"  外推点数量超过10个，不逐一列出")
    
    def _compute_posterior(self) -> None:
        """
        计算后验分布所需的矩阵
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("训练数据未设置")
        
        K = self.kernel(self.X_train, self.X_train)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        self.L = cholesky(K_noise, lower=True)
        self.alpha = solve_triangular(self.L.T, 
                                       solve_triangular(self.L, self.y_train, lower=True))
    
    def _optimize_hyperparameters(self, n_restarts: int = 5) -> None:
        """
        优化超参数（最大化边际似然）
        
        参数:
            n_restarts: 重启次数（使用不同的初始点）
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("训练数据未设置")
        
        initial_params = self.kernel.get_params()
        param_bounds = self.kernel.get_param_bounds()
        
        best_params = initial_params.copy()
        best_mll = -np.inf
        
        self.optimization_history = []
        
        for restart in range(n_restarts):
            if restart == 0:
                params_init = initial_params
            else:
                params_init = np.array([
                    np.random.uniform(low=b[0], high=b[1]) 
                    for b in param_bounds
                ])
            
            result = minimize(
                fun=self._negative_marginal_log_likelihood,
                x0=params_init,
                jac=self._negative_mll_gradient,
                bounds=param_bounds,
                method='L-BFGS-B'
            )
            
            current_mll = -result.fun
            
            self.optimization_history.append({
                'restart': restart,
                'initial_params': params_init,
                'final_params': result.x,
                'marginal_log_likelihood': current_mll,
                'success': result.success
            })
            
            if current_mll > best_mll:
                best_mll = current_mll
                best_params = result.x
        
        self.kernel.set_params(best_params)
    
    def _negative_marginal_log_likelihood(self, params: np.ndarray) -> float:
        """
        计算负的边际对数似然（用于最小化）
        """
        self.kernel.set_params(params)
        
        K = self.kernel(self.X_train, self.X_train)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        try:
            L = cholesky(K_noise, lower=True)
            alpha = solve_triangular(L.T, solve_triangular(L, self.y_train, lower=True))
            
            mll = -0.5 * np.dot(self.y_train, alpha)
            mll -= np.sum(np.log(np.diag(L)))
            mll -= 0.5 * K.shape[0] * np.log(2 * np.pi)
            
            return -mll
        except np.linalg.LinAlgError:
            return np.inf
    
    def _negative_mll_gradient(self, params: np.ndarray) -> np.ndarray:
        """
        计算负边际对数似然对超参数的梯度
        """
        self.kernel.set_params(params)
        
        K = self.kernel(self.X_train, self.X_train)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        try:
            L = cholesky(K_noise, lower=True)
            alpha = solve_triangular(L.T, solve_triangular(L, self.y_train, lower=True))
            K_inv = np.linalg.inv(K_noise)
            
            grad_K = self.kernel.gradient(self.X_train, self.X_train)
            n_params = grad_K.shape[2]
            
            grads = np.zeros(n_params)
            
            for i in range(n_params):
                dK_dtheta = grad_K[:, :, i]
                grads[i] = 0.5 * np.trace((np.outer(alpha, alpha) - K_inv) @ dK_dtheta)
            
            return -grads
        except np.linalg.LinAlgError:
            large_positive = 1e10
            return np.full(len(params), large_positive)
    
    def predict(self, X_test: np.ndarray, 
                return_std: bool = True,
                return_cov: bool = False) -> Tuple[np.ndarray, ...]:
        """
        预测新数据点
        
        参数:
            X_test: 测试特征矩阵 (n_samples, n_features)
            return_std: 是否返回预测标准差
            return_cov: 是否返回协方差矩阵
        
        返回:
            y_mean: 预测均值
            y_std: 预测标准差（如果 return_std=True）
            y_cov: 预测协方差矩阵（如果 return_cov=True）
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        self._warn_extrapolation(X_test)
        
        K_s = self.kernel(self.X_train, X_test)
        K_ss = self.kernel(X_test, X_test)
        
        y_mean = K_s.T @ self.alpha
        
        v = solve_triangular(self.L, K_s, lower=True)
        
        results = [y_mean]
        
        if return_std:
            y_var = np.diag(K_ss) - np.sum(v ** 2, axis=0)
            y_var = np.maximum(y_var, 0)
            y_std = np.sqrt(y_var)
            results.append(y_std)
        
        if return_cov:
            y_cov = K_ss - v.T @ v
            results.append(y_cov)
        
        return tuple(results) if len(results) > 1 else results[0]
    
    def predict_interval(self, X_test: np.ndarray, 
                         confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        预测置信区间
        
        参数:
            X_test: 测试特征矩阵
            confidence: 置信水平（0.95表示95%置信区间）
        
        返回:
            y_mean: 预测均值
            y_lower: 置信区间下限
            y_upper: 置信区间上限
        """
        from scipy.stats import norm
        
        y_mean, y_std = self.predict(X_test, return_std=True, return_cov=False)
        
        z_score = norm.ppf((1 + confidence) / 2)
        
        y_lower = y_mean - z_score * y_std
        y_upper = y_mean + z_score * y_std
        
        return y_mean, y_lower, y_upper
    
    def predict_mean(self, X_test: np.ndarray) -> np.ndarray:
        """
        仅预测新数据点的均值
        
        参数:
            X_test: 测试特征矩阵 (n_samples, n_features)
        
        返回:
            y_mean: 预测均值
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        self._warn_extrapolation(X_test)
        
        K_s = self.kernel(self.X_train, X_test)
        y_mean = K_s.T @ self.alpha
        
        return y_mean
    
    def predict_mean_std(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测新数据点的均值和标准差
        
        参数:
            X_test: 测试特征矩阵 (n_samples, n_features)
        
        返回:
            y_mean: 预测均值
            y_std: 预测标准差
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        self._warn_extrapolation(X_test)
        
        K_s = self.kernel(self.X_train, X_test)
        K_ss = self.kernel(X_test, X_test)
        
        y_mean = K_s.T @ self.alpha
        
        v = solve_triangular(self.L, K_s, lower=True)
        y_var = np.diag(K_ss) - np.sum(v ** 2, axis=0)
        y_var = np.maximum(y_var, 0)
        y_std = np.sqrt(y_var)
        
        return y_mean, y_std
    
    def predict_mean_cov(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测新数据点的均值和协方差矩阵
        
        参数:
            X_test: 测试特征矩阵 (n_samples, n_features)
        
        返回:
            y_mean: 预测均值
            y_cov: 预测协方差矩阵
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        self._warn_extrapolation(X_test)
        
        K_s = self.kernel(self.X_train, X_test)
        K_ss = self.kernel(X_test, X_test)
        
        y_mean = K_s.T @ self.alpha
        
        v = solve_triangular(self.L, K_s, lower=True)
        y_cov = K_ss - v.T @ v
        
        return y_mean, y_cov
    
    def get_extrapolation_info(self, X_test: np.ndarray) -> Dict[str, Any]:
        """
        获取测试点的外推信息（不发出警告，仅返回信息）
        
        参数:
            X_test: 测试特征矩阵
        
        返回:
            包含外推信息的字典
        """
        return self._check_extrapolation(X_test)
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        获取特征重要性（仅当使用ARD时可用）
        
        返回:
            特征重要性数组，或None（如果未启用ARD）
        """
        if isinstance(self.kernel, CompositeKernel):
            rbf_importance, matern_importance = self.kernel.get_importance_scores()
            weight = self.kernel.params[-1]
            
            if rbf_importance is not None and matern_importance is not None:
                return weight * rbf_importance + (1 - weight) * matern_importance
            elif rbf_importance is not None:
                return rbf_importance
            elif matern_importance is not None:
                return matern_importance
            else:
                return None
        elif hasattr(self.kernel, 'get_importance_scores'):
            try:
                return self.kernel.get_importance_scores()
            except ValueError:
                return None
        else:
            return None
    
    def get_marginal_log_likelihood(self) -> float:
        """
        获取当前超参数下的边际对数似然
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        mll = -0.5 * np.dot(self.y_train, self.alpha)
        mll -= np.sum(np.log(np.diag(self.L)))
        mll -= 0.5 * self.X_train.shape[0] * np.log(2 * np.pi)
        
        return mll
    
    def get_kernel_params(self) -> np.ndarray:
        """
        获取核函数超参数
        """
        return self.kernel.get_params().copy()


def train_gpr(X_train: np.ndarray, y_train: np.ndarray,
              kernel_type: str = 'rbf',
              ard: bool = True,
              noise_level: float = 1e-6,
              n_restarts: int = 5,
              random_state: int = 42,
              **kernel_kwargs) -> GaussianProcessRegressor:
    """
    便捷函数：训练高斯过程回归模型
    
    参数:
        X_train: 训练特征矩阵
        y_train: 训练目标值
        kernel_type: 核函数类型 ('rbf', 'matern', 'composite')
        ard: 是否启用自动相关性确定
        noise_level: 观测噪声水平
        n_restarts: 超参数优化重启次数
        random_state: 随机种子
        **kernel_kwargs: 其他传递给核函数的参数
    
    返回:
        训练后的GaussianProcessRegressor实例
    """
    from .kernels import create_kernel
    
    n_features = X_train.shape[1]
    
    kernel = create_kernel(kernel_type, ard=ard, n_features=n_features, **kernel_kwargs)
    
    model = GaussianProcessRegressor(kernel=kernel, noise_level=noise_level, random_state=random_state)
    
    model.fit(X_train, y_train, optimize=True, n_restarts=n_restarts)
    
    return model


def predict_gpr(model: GaussianProcessRegressor, X_test: np.ndarray,
                return_std: bool = True,
                return_interval: bool = False,
                confidence: float = 0.95) -> Tuple[np.ndarray, ...]:
    """
    便捷函数：使用训练好的GPR模型进行预测
    
    参数:
        model: 训练好的GaussianProcessRegressor实例
        X_test: 测试特征矩阵
        return_std: 是否返回标准差
        return_interval: 是否返回置信区间
        confidence: 置信水平
    
    返回:
        预测结果元组
    """
    if return_interval:
        return model.predict_interval(X_test, confidence=confidence)
    else:
        return model.predict(X_test, return_std=return_std)
