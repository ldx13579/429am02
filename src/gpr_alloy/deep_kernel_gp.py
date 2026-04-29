import numpy as np
from typing import Tuple, Optional, List, Dict, Any, Callable
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular

from .neural_network import NeuralNetworkFeatureExtractor, create_feature_extractor
from .kernels import Kernel, RBF, Matern
from .spectral_mixture_kernel import SpectralMixtureKernel, create_spectral_mixture_kernel


class DeepKernelGaussianProcess:
    """
    深度核高斯过程（Deep Kernel Gaussian Process）
    
    将原始特征通过神经网络映射到高维隐空间，
    再使用核函数（如谱混合核）在隐空间中进行GPR建模。
    
    训练策略：
    - 交替优化：先优化GPR核参数，再优化神经网络参数
    - 或端到端优化（需要计算神经网络参数的梯度）
    """
    
    def __init__(self,
                 feature_extractor: NeuralNetworkFeatureExtractor,
                 kernel: Kernel,
                 noise_level: float = 1e-4,
                 random_state: int = 42):
        """
        初始化深度核高斯过程
        
        参数:
            feature_extractor: 神经网络特征提取器
            kernel: 核函数（作用于隐空间）
            noise_level: 观测噪声水平
            random_state: 随机种子
        """
        self.feature_extractor = feature_extractor
        self.kernel = kernel
        self.noise_level = noise_level
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.Z_train: Optional[np.ndarray] = None
        
        self.L: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.is_trained = False
        
        self.optimization_history: List[Dict[str, Any]] = []
    
    def _extract_features(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        """
        提取隐空间特征
        
        参数:
            X: 原始特征
            training: 是否为训练模式
        
        返回:
            隐空间特征
        """
        return self.feature_extractor.forward(X, training=training)
    
    def fit(self,
            X: np.ndarray,
            y: np.ndarray,
            optimize: bool = True,
            n_iterations: int = 5,
            gpr_optimize_restarts: int = 3,
            verbose: bool = True) -> 'DeepKernelGaussianProcess':
        """
        训练深度核高斯过程
        
        使用交替优化策略：
        1. 固定神经网络参数，优化GPR核参数
        2. 固定GPR参数，优化神经网络参数
        3. 重复上述步骤
        
        参数:
            X: 训练特征矩阵
            y: 训练目标值
            optimize: 是否优化参数
            n_iterations: 交替优化迭代次数
            gpr_optimize_restarts: GPR参数优化的重启次数
            verbose: 是否打印进度
        
        返回:
            训练后的模型
        """
        self.X_train = X.copy()
        self.y_train = y.copy().flatten()
        
        if not optimize:
            self.Z_train = self._extract_features(self.X_train, training=False)
            self._compute_posterior()
            self.is_trained = True
            return self
        
        if verbose:
            print("开始训练深度核高斯过程...")
            print(f"  交替优化迭代次数: {n_iterations}")
        
        for iteration in range(n_iterations):
            if verbose:
                print(f"\n迭代 {iteration + 1}/{n_iterations}:")
            
            self.Z_train = self._extract_features(self.X_train, training=False)
            
            if verbose:
                print("  优化GPR核参数...")
            
            self._optimize_gpr_params(n_restarts=gpr_optimize_restarts)
            
            if verbose:
                print("  优化神经网络参数...")
            
            self._optimize_nn_params(verbose=verbose)
            
            current_mll = self._compute_marginal_log_likelihood()
            self.optimization_history.append({
                'iteration': iteration + 1,
                'marginal_log_likelihood': current_mll
            })
            
            if verbose:
                print(f"  边际对数似然: {current_mll:.4f}")
        
        self._compute_posterior()
        self.is_trained = True
        
        if verbose:
            print("\n训练完成！")
        
        return self
    
    def _compute_posterior(self) -> None:
        """
        计算后验分布
        """
        if self.Z_train is None:
            self.Z_train = self._extract_features(self.X_train, training=False)
        
        K = self.kernel(self.Z_train, self.Z_train)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        try:
            self.L = cholesky(K_noise, lower=True)
            self.alpha = solve_triangular(
                self.L.T,
                solve_triangular(self.L, self.y_train, lower=True)
            )
        except np.linalg.LinAlgError:
            eps = 1e-3
            K_noise = K + (self.noise_level + eps) * np.eye(K.shape[0])
            self.L = cholesky(K_noise, lower=True)
            self.alpha = solve_triangular(
                self.L.T,
                solve_triangular(self.L, self.y_train, lower=True)
            )
    
    def _compute_marginal_log_likelihood(self) -> float:
        """
        计算边际对数似然
        """
        if self.Z_train is None:
            return -np.inf
        
        K = self.kernel(self.Z_train, self.Z_train)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        try:
            L = cholesky(K_noise, lower=True)
            alpha = solve_triangular(L.T, solve_triangular(L, self.y_train, lower=True))
            
            mll = -0.5 * np.dot(self.y_train, alpha)
            mll -= np.sum(np.log(np.diag(L)))
            mll -= 0.5 * K.shape[0] * np.log(2 * np.pi)
            
            return mll
        except np.linalg.LinAlgError:
            return -np.inf
    
    def _optimize_gpr_params(self, n_restarts: int = 3) -> None:
        """
        优化GPR核参数（固定神经网络）
        """
        if self.Z_train is None:
            return
        
        initial_params = self.kernel.get_params()
        param_bounds = self.kernel.get_param_bounds()
        
        best_params = initial_params.copy()
        best_mll = -np.inf
        
        for restart in range(n_restarts):
            if restart == 0:
                params_init = initial_params
            else:
                params_init = np.array([
                    np.random.uniform(low=b[0], high=b[1])
                    for b in param_bounds
                ])
            
            def objective(params):
                self.kernel.set_params(params)
                return -self._compute_marginal_log_likelihood()
            
            result = minimize(
                fun=objective,
                x0=params_init,
                bounds=param_bounds,
                method='L-BFGS-B'
            )
            
            current_mll = -result.fun
            
            if current_mll > best_mll:
                best_mll = current_mll
                best_params = result.x
        
        self.kernel.set_params(best_params)
    
    def _optimize_nn_params(self,
                             learning_rate: float = 1e-3,
                             n_epochs: int = 50,
                             verbose: bool = True) -> None:
        """
        优化神经网络参数（固定GPR核参数）
        
        使用简单的梯度下降策略，
        目标是最大化边际对数似然
        """
        initial_mll = self._compute_marginal_log_likelihood()
        
        nn_params = self.feature_extractor.get_params()
        original_params = {k: [p.copy() for p in v] if isinstance(v, list) else v.copy() 
                          for k, v in nn_params.items()}
        
        best_mll = initial_mll
        best_params = original_params
        
        for epoch in range(n_epochs):
            current_mll = self._compute_marginal_log_likelihood()
            
            if current_mll > best_mll:
                best_mll = current_mll
                best_params = {k: [p.copy() for p in v] if isinstance(v, list) else v.copy()
                              for k, v in self.feature_extractor.get_params().items()}
            
            grad_approx = self._approximate_nn_gradient(epsilon=1e-4)
            
            if grad_approx is not None:
                self._apply_nn_gradient(grad_approx, learning_rate)
                
                self.Z_train = self._extract_features(self.X_train, training=False)
        
        self.feature_extractor.set_params(best_params)
        self.Z_train = self._extract_features(self.X_train, training=False)
        
        if verbose:
            final_mll = self._compute_marginal_log_likelihood()
            print(f"    NN优化: MLL从 {initial_mll:.4f} 变为 {final_mll:.4f}")
    
    def _approximate_nn_gradient(self, epsilon: float = 1e-4) -> Optional[Dict[str, List[np.ndarray]]]:
        """
        用有限差分近似神经网络参数的梯度
        """
        original_params = self.feature_extractor.get_params()
        original_mll = self._compute_marginal_log_likelihood()
        
        if np.isinf(original_mll):
            return None
        
        gradients = {}
        
        weights = original_params['weights']
        biases = original_params['biases']
        
        weight_grads = []
        for i, w in enumerate(weights):
            grad_w = np.zeros_like(w)
            for idx in range(w.size):
                w_perturbed = w.copy()
                w_perturbed.flat[idx] += epsilon
                
                temp_params = original_params.copy()
                temp_params['weights'] = [wj.copy() for wj in weights]
                temp_params['weights'][i] = w_perturbed
                
                self.feature_extractor.set_params(temp_params)
                Z_perturbed = self._extract_features(self.X_train, training=False)
                
                old_Z = self.Z_train
                self.Z_train = Z_perturbed
                mll_plus = self._compute_marginal_log_likelihood()
                self.Z_train = old_Z
                
                grad_w.flat[idx] = (mll_plus - original_mll) / epsilon
            
            weight_grads.append(grad_w)
        
        bias_grads = []
        for i, b in enumerate(biases):
            grad_b = np.zeros_like(b)
            for idx in range(b.size):
                b_perturbed = b.copy()
                b_perturbed[idx] += epsilon
                
                temp_params = original_params.copy()
                temp_params['biases'] = [bj.copy() for bj in biases]
                temp_params['biases'][i] = b_perturbed
                
                self.feature_extractor.set_params(temp_params)
                Z_perturbed = self._extract_features(self.X_train, training=False)
                
                old_Z = self.Z_train
                self.Z_train = Z_perturbed
                mll_plus = self._compute_marginal_log_likelihood()
                self.Z_train = old_Z
                
                grad_b[idx] = (mll_plus - original_mll) / epsilon
            
            bias_grads.append(grad_b)
        
        gradients['weights'] = weight_grads
        gradients['biases'] = bias_grads
        
        self.feature_extractor.set_params(original_params)
        self.Z_train = self._extract_features(self.X_train, training=False)
        
        return gradients
    
    def _apply_nn_gradient(self,
                           gradients: Dict[str, List[np.ndarray]],
                           learning_rate: float) -> None:
        """
        应用梯度更新神经网络参数
        """
        params = self.feature_extractor.get_params()
        
        if 'weights' in gradients:
            for i, (w, grad_w) in enumerate(zip(params['weights'], gradients['weights'])):
                params['weights'][i] = w + learning_rate * grad_w
        
        if 'biases' in gradients:
            for i, (b, grad_b) in enumerate(zip(params['biases'], gradients['biases'])):
                params['biases'][i] = b + learning_rate * grad_b
        
        self.feature_extractor.set_params(params)
    
    def predict(self,
                X_test: np.ndarray,
                return_std: bool = True,
                return_cov: bool = False,
                check_extrapolation: bool = True) -> Tuple[np.ndarray, ...]:
        """
        预测新数据点
        
        参数:
            X_test: 测试特征矩阵
            return_std: 是否返回预测标准差
            return_cov: 是否返回协方差矩阵
            check_extrapolation: 是否检查外推
        
        返回:
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        if check_extrapolation:
            self._check_and_warn_extrapolation(X_test)
        
        Z_test = self._extract_features(X_test, training=False)
        
        K_s = self.kernel(self.Z_train, Z_test)
        K_ss = self.kernel(Z_test, Z_test)
        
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
    
    def predict_mean(self, X_test: np.ndarray) -> np.ndarray:
        """仅预测均值"""
        result = self.predict(X_test, return_std=False, return_cov=False)
        return result
    
    def predict_mean_std(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预测均值和标准差"""
        y_mean, y_std = self.predict(X_test, return_std=True, return_cov=False)
        return y_mean, y_std
    
    def predict_mean_cov(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预测均值和协方差矩阵"""
        y_mean, y_cov = self.predict(X_test, return_std=False, return_cov=True)
        return y_mean, y_cov
    
    def predict_interval(self,
                         X_test: np.ndarray,
                         confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        预测置信区间
        """
        from scipy.stats import norm
        
        y_mean, y_std = self.predict(X_test, return_std=True, return_cov=False)
        
        z_score = norm.ppf((1 + confidence) / 2)
        
        y_lower = y_mean - z_score * y_std
        y_upper = y_mean + z_score * y_std
        
        return y_mean, y_lower, y_upper
    
    def _check_and_warn_extrapolation(self, X_test: np.ndarray) -> None:
        """
        检查并警告外推
        """
        from scipy.spatial.distance import cdist, pdist
        
        if self.X_train is None:
            return
        
        if self.X_train.shape[0] < 2:
            return
        
        train_distances = pdist(self.X_train, 'euclidean')
        train_max_dist = np.max(train_distances)
        threshold = train_max_dist * 2.0
        
        test_distances = np.min(cdist(X_test, self.X_train, 'euclidean'), axis=1)
        extrapolation_mask = test_distances > threshold
        
        if np.any(extrapolation_mask):
            n_extra = np.sum(extrapolation_mask)
            max_dist = np.max(test_distances[extrapolation_mask])
            indices = np.where(extrapolation_mask)[0]
            
            print(f"[DKGP警告] 检测到 {n_extra} 个测试点位于外推区域！")
            print(f"  最大距离到训练集: {max_dist:.4f}")
            print(f"  外推阈值: {threshold:.4f}")
            if n_extra <= 10:
                print(f"  外推点索引: {indices.tolist()}")
    
    def get_latent_features(self, X: np.ndarray) -> np.ndarray:
        """
        获取原始特征对应的隐空间特征
        
        参数:
            X: 原始特征矩阵
        
        返回:
            隐空间特征
        """
        return self._extract_features(X, training=False)
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        获取特征重要性（如果核函数支持ARD）
        """
        if hasattr(self.kernel, 'get_importance_scores'):
            try:
                return self.kernel.get_importance_scores()
            except ValueError:
                return None
        return None
    
    def get_marginal_log_likelihood(self) -> float:
        """
        获取边际对数似然
        """
        return self._compute_marginal_log_likelihood()


def create_deep_kernel_gp(input_dim: int,
                           architecture: str = 'default',
                           latent_dim: Optional[int] = None,
                           kernel_type: str = 'spectral_mixture',
                           n_mixtures: int = 5,
                           noise_level: float = 1e-4,
                           random_state: int = 42,
                           **nn_kwargs) -> DeepKernelGaussianProcess:
    """
    便捷函数：创建深度核高斯过程
    
    参数:
        input_dim: 输入特征维度
        architecture: 神经网络架构名称
        latent_dim: 隐空间维度（默认等于input_dim * 2）
        kernel_type: 核函数类型 ('spectral_mixture', 'rbf', 'matern')
        n_mixtures: 谱混合核的混合分量数量
        noise_level: 观测噪声水平
        random_state: 随机种子
        **nn_kwargs: 其他传递给神经网络的参数
    
    返回:
        DeepKernelGaussianProcess实例
    """
    feature_extractor = create_feature_extractor(
        input_dim=input_dim,
        architecture=architecture,
        latent_dim=latent_dim,
        **nn_kwargs
    )
    
    actual_latent_dim = feature_extractor.latent_dim
    
    if kernel_type == 'spectral_mixture':
        kernel = create_spectral_mixture_kernel(
            n_mixtures=n_mixtures,
            n_features=actual_latent_dim,
            ard=True,
            random_state=random_state
        )
    elif kernel_type == 'rbf':
        from .kernels import RBF
        kernel = RBF(ard=True, n_features=actual_latent_dim)
    elif kernel_type == 'matern':
        from .kernels import Matern
        kernel = Matern(ard=True, n_features=actual_latent_dim, nu=1.5)
    else:
        raise ValueError(f"未知的核函数类型: {kernel_type}")
    
    return DeepKernelGaussianProcess(
        feature_extractor=feature_extractor,
        kernel=kernel,
        noise_level=noise_level,
        random_state=random_state
    )
