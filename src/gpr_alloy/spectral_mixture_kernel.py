import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from scipy.spatial.distance import cdist
from .kernels import Kernel


class SpectralMixtureKernel(Kernel):
    """
    谱混合核（Spectral Mixture Kernel）
    
    谱混合核通过混合多个高斯谱分量来拟合复杂的函数关系，
    能够捕捉多尺度模式和周期性结构。
    
    公式:
    k(τ) = Σ_{q=1 to Q} w_q * exp(-2π² τ^T Σ_q τ) * cos(2π τ^T μ_q)
    
    其中:
    - w_q: 混合权重
    - μ_q: 谱均值（控制周期性）
    - Σ_q: 谱协方差（控制平滑度，使用对角矩阵）
    - τ = x1 - x2: 输入差异
    
    参考文献:
    Wilson, A. G., & Adams, R. P. (2013). Gaussian process kernels for pattern discovery
    and extrapolation. In Proceedings of the 30th International Conference on Machine Learning.
    """
    
    def __init__(self,
                 n_mixtures: int = 5,
                 n_features: int = 1,
                 ard: bool = True,
                 init_weights: Optional[np.ndarray] = None,
                 init_means: Optional[np.ndarray] = None,
                 init_scales: Optional[np.ndarray] = None,
                 random_state: int = 42):
        """
        初始化谱混合核
        
        参数:
            n_mixtures: 混合分量数量 Q
            n_features: 特征维度 D
            ard: 是否启用ARD（为每个特征独立学习谱参数）
            init_weights: 初始混合权重 (Q,)
            init_means: 初始谱均值 (Q, D) 或 (Q,) if not ard
            init_scales: 初始谱尺度 (Q, D) 或 (Q,) if not ard
            random_state: 随机种子
        """
        self.n_mixtures = n_mixtures
        self.n_features = n_features
        self.ard = ard
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        self._initialize_params(init_weights, init_means, init_scales)
        
        self._set_param_bounds()
    
    def _initialize_params(self,
                           init_weights: Optional[np.ndarray],
                           init_means: Optional[np.ndarray],
                           init_scales: Optional[np.ndarray]) -> None:
        """
        初始化核参数
        """
        Q = self.n_mixtures
        D = self.n_features
        
        if init_weights is None:
            weights = np.ones(Q) / Q
        else:
            weights = np.asarray(init_weights).flatten()
            assert len(weights) == Q
        
        if self.ard:
            if init_means is None:
                means = np.random.randn(Q, D) * 0.5
            else:
                means = np.asarray(init_means)
                assert means.shape == (Q, D)
            
            if init_scales is None:
                scales = np.ones((Q, D)) * 0.5
            else:
                scales = np.asarray(init_scales)
                assert scales.shape == (Q, D)
        else:
            if init_means is None:
                means = np.random.randn(Q) * 0.5
            else:
                means = np.asarray(init_means).flatten()
                assert len(means) == Q
            
            if init_scales is None:
                scales = np.ones(Q) * 0.5
            else:
                scales = np.asarray(init_scales).flatten()
                assert len(scales) == Q
        
        self._weights = weights
        self._means = means
        self._scales = scales
        
        self._pack_params()
    
    def _pack_params(self) -> None:
        """
        将参数打包为一维数组
        """
        params_list = []
        
        params_list.append(self._weights.copy())
        
        params_list.append(self._means.flatten().copy())
        
        params_list.append(self._scales.flatten().copy())
        
        self.params = np.concatenate(params_list)
    
    def _unpack_params(self, params: np.ndarray) -> None:
        """
        从一维数组解包参数
        """
        Q = self.n_mixtures
        D = self.n_features
        
        idx = 0
        
        self._weights = params[idx:idx + Q].copy()
        idx += Q
        
        if self.ard:
            self._means = params[idx:idx + Q * D].copy().reshape(Q, D)
            idx += Q * D
            
            self._scales = params[idx:idx + Q * D].copy().reshape(Q, D)
        else:
            self._means = params[idx:idx + Q].copy()
            idx += Q
            
            self._scales = params[idx:idx + Q].copy()
    
    def _set_param_bounds(self) -> None:
        """
        设置参数边界
        """
        Q = self.n_mixtures
        D = self.n_features
        
        bounds = []
        
        for _ in range(Q):
            bounds.append((1e-6, 1e6))
        
        n_mean_params = Q * D if self.ard else Q
        for _ in range(n_mean_params):
            bounds.append((-1e6, 1e6))
        
        n_scale_params = Q * D if self.ard else Q
        for _ in range(n_scale_params):
            bounds.append((1e-6, 1e6))
        
        self.param_bounds = bounds
    
    def set_params(self, params: np.ndarray) -> None:
        """
        设置超参数
        """
        if len(params) != len(self.param_bounds):
            raise ValueError(f"期望 {len(self.param_bounds)} 个参数，但收到 {len(params)} 个")
        
        self._unpack_params(params)
        self.params = params.copy()
    
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算核矩阵
        
        参数:
            X1: 第一个输入矩阵 (n1, D)
            X2: 第二个输入矩阵 (n2, D)，如果为None则等于X1
        
        返回:
            核矩阵 (n1, n2)
        """
        if X2 is None:
            X2 = X1
        
        n1, D = X1.shape
        n2 = X2.shape[0]
        
        K = np.zeros((n1, n2))
        
        for q in range(self.n_mixtures):
            weight = self._weights[q]
            
            if self.ard:
                mean = self._means[q]
                scale = self._scales[q]
                
                X1_scaled = X1 / scale
                X2_scaled = X2 / scale
                
                dist_sq = cdist(X1_scaled, X2_scaled, 'sqeuclidean')
                
                exp_term = np.exp(-2 * np.pi ** 2 * dist_sq)
                
                X1_mean = X1 @ mean
                X2_mean = X2 @ mean
                cos_term = np.cos(2 * np.pi * (X1_mean.reshape(-1, 1) - X2_mean.reshape(1, -1)))
            else:
                mean = self._means[q]
                scale = self._scales[q]
                
                dist = cdist(X1, X2, 'euclidean')
                dist_sq = dist ** 2
                
                exp_term = np.exp(-2 * np.pi ** 2 * dist_sq / (scale ** 2))
                
                cos_term = np.cos(2 * np.pi * mean * dist)
            
            K += weight * exp_term * cos_term
        
        return K
    
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算核函数对超参数的梯度
        
        谱混合核梯度的解析推导：
        k(τ) = Σ w_q * exp(-2π² τ^T Σ_q τ) * cos(2π τ^T μ_q)
        
        其中 τ = X1 - X2, Σ_q 是对角矩阵（对角元素为 1/scale_q[d]^2）
        
        对各参数的导数：
        - dk/d(w_q) = exp_term * cos_term
        - dk/d(μ_q[d]) = w_q * exp_term * (-2π * sin_term) * τ_d
        - dk/d(scale_q[d]) = w_q * exp_term * cos_term * (4π² * τ_d² / scale_q[d]^3)
        
        返回:
            gradients: 形状为 (n1, n2, n_params) 的梯度数组
        """
        if X2 is None:
            X2 = X1
        
        n1, D = X1.shape
        n2 = X2.shape[0]
        Q = self.n_mixtures
        
        n_params = self.n_params()
        gradients = np.zeros((n1, n2, n_params))
        
        param_idx = 0
        eps = 1e-10
        
        is_symmetric = (X1 is X2) or np.array_equal(X1, X2)
        
        for q in range(Q):
            weight = self._weights[q]
            
            if self.ard:
                mean = self._means[q]
                scale = self._scales[q]
                
                X1_scaled = X1 / scale
                X2_scaled = X2 / scale
                dist_sq = cdist(X1_scaled, X2_scaled, 'sqeuclidean')
                
                dist_sq = np.where(dist_sq < eps, eps, dist_sq)
                
                if is_symmetric:
                    np.fill_diagonal(dist_sq, eps)
                
                exp_term = np.exp(-2 * np.pi ** 2 * dist_sq)
                
                X1_mean = X1 @ mean
                X2_mean = X2 @ mean
                diff_mean = X1_mean.reshape(-1, 1) - X2_mean.reshape(1, -1)
                cos_term = np.cos(2 * np.pi * diff_mean)
                sin_term = np.sin(2 * np.pi * diff_mean)
                
                dK_dw = exp_term * cos_term
                if is_symmetric:
                    dK_dw_diag = 1.0
                    np.fill_diagonal(dK_dw, dK_dw_diag)
                gradients[:, :, param_idx] = dK_dw
                param_idx += 1
                
                for d in range(D):
                    X1_d = X1[:, d:d+1]
                    X2_d = X2[:, d:d+1]
                    tau_d = X1_d - X2_d.T
                    
                    tau_sq_d = tau_d ** 2
                    
                    dK_dmean_d = weight * exp_term * (-2 * np.pi * sin_term) * tau_d
                    
                    if is_symmetric:
                        np.fill_diagonal(dK_dmean_d, 0.0)
                    
                    gradients[:, :, param_idx] = dK_dmean_d
                    param_idx += 1
                
                for d in range(D):
                    X1_d = X1[:, d:d+1]
                    X2_d = X2[:, d:d+1]
                    tau_d = X1_d - X2_d.T
                    
                    tau_sq_d = tau_d ** 2
                    
                    dK_dscale_d = weight * exp_term * cos_term * (4 * np.pi ** 2 * tau_sq_d / (scale[d] ** 3))
                    
                    if is_symmetric:
                        np.fill_diagonal(dK_dscale_d, 0.0)
                    
                    gradients[:, :, param_idx] = dK_dscale_d
                    param_idx += 1
            else:
                mean = self._means[q]
                scale = self._scales[q]
                
                dist = cdist(X1, X2, 'euclidean')
                
                dist = np.where(dist < eps, eps, dist)
                
                if is_symmetric:
                    np.fill_diagonal(dist, eps)
                
                dist_sq = dist ** 2
                
                exp_term = np.exp(-2 * np.pi ** 2 * dist_sq / (scale ** 2))
                cos_term = np.cos(2 * np.pi * mean * dist)
                sin_term = np.sin(2 * np.pi * mean * dist)
                
                dK_dw = exp_term * cos_term
                if is_symmetric:
                    dK_dw_diag = 1.0
                    np.fill_diagonal(dK_dw, dK_dw_diag)
                gradients[:, :, param_idx] = dK_dw
                param_idx += 1
                
                dK_dmean = weight * exp_term * (-2 * np.pi * dist * sin_term)
                
                if is_symmetric:
                    np.fill_diagonal(dK_dmean, 0.0)
                else:
                    dK_dmean = np.where(dist > 1e-10, dK_dmean, 0)
                
                gradients[:, :, param_idx] = dK_dmean
                param_idx += 1
                
                dK_dscale = weight * exp_term * cos_term * (4 * np.pi ** 2 * dist_sq / (scale ** 3))
                
                if is_symmetric:
                    np.fill_diagonal(dK_dscale, 0.0)
                
                gradients[:, :, param_idx] = dK_dscale
                param_idx += 1
        
        return gradients


class SpectralMixtureRBFKernel(Kernel):
    """
    谱混合核与RBF核的组合核
    
    用于对比实验，同时提供灵活的核函数组合
    """
    
    def __init__(self,
                 sm_kernel: SpectralMixtureKernel,
                 rbf_kernel: 'RBF',
                 weight: float = 0.5):
        """
        初始化组合核
        
        参数:
            sm_kernel: 谱混合核实例
            rbf_kernel: RBF核实例
            weight: 谱混合核的权重
        """
        self.sm_kernel = sm_kernel
        self.rbf_kernel = rbf_kernel
        self.weight = weight
        
        sm_params = sm_kernel.get_params()
        rbf_params = rbf_kernel.get_params()
        self.params = np.concatenate([sm_params, rbf_params, [weight]])
        
        sm_bounds = sm_kernel.get_param_bounds()
        rbf_bounds = rbf_kernel.get_param_bounds()
        self.param_bounds = sm_bounds + rbf_bounds + [(0.01, 0.99)]
    
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算组合核矩阵
        """
        K_sm = self.sm_kernel(X1, X2)
        K_rbf = self.rbf_kernel(X1, X2)
        
        weight = self.params[-1]
        
        return weight * K_sm + (1 - weight) * K_rbf
    
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算组合核的梯度
        """
        if X2 is None:
            X2 = X1
        
        n1 = X1.shape[0]
        n2 = X2.shape[0]
        
        grad_sm = self.sm_kernel.gradient(X1, X2)
        grad_rbf = self.rbf_kernel.gradient(X1, X2)
        
        K_sm = self.sm_kernel(X1, X2)
        K_rbf = self.rbf_kernel(X1, X2)
        
        n_sm_params = grad_sm.shape[2]
        n_rbf_params = grad_rbf.shape[2]
        n_total_params = n_sm_params + n_rbf_params + 1
        
        gradients = np.zeros((n1, n2, n_total_params))
        
        weight = self.params[-1]
        
        gradients[:, :, :n_sm_params] = weight * grad_sm
        gradients[:, :, n_sm_params:n_sm_params + n_rbf_params] = (1 - weight) * grad_rbf
        gradients[:, :, -1] = K_sm - K_rbf
        
        return gradients
    
    def set_params(self, params: np.ndarray) -> None:
        """
        设置参数
        """
        super().set_params(params)
        
        n_sm_params = self.sm_kernel.n_params()
        self.sm_kernel.set_params(params[:n_sm_params])
        self.rbf_kernel.set_params(params[n_sm_params:-1])
        self.weight = params[-1]


def create_spectral_mixture_kernel(n_mixtures: int = 5,
                                    n_features: int = 1,
                                    ard: bool = True,
                                    **kwargs) -> SpectralMixtureKernel:
    """
    便捷函数：创建谱混合核
    
    参数:
        n_mixtures: 混合分量数量
        n_features: 特征维度
        ard: 是否启用ARD
        **kwargs: 其他传递给SpectralMixtureKernel的参数
    
    返回:
        SpectralMixtureKernel实例
    """
    return SpectralMixtureKernel(
        n_mixtures=n_mixtures,
        n_features=n_features,
        ard=ard,
        **kwargs
    )


def get_spectral_mixture_search_space() -> Dict[str, List[Any]]:
    """
    获取谱混合核的搜索空间（用于贝叶斯优化）
    
    返回:
        包含可搜索超参数的字典
    """
    return {
        'n_mixtures': [2, 3, 5, 7, 10],
        'ard': [True, False],
    }
