import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple
from scipy.spatial.distance import cdist


class Kernel(ABC):
    """
    核函数基类
    """
    
    def __init__(self, ard: bool = False, n_features: Optional[int] = None):
        """
        初始化核函数
        
        参数:
            ard: 是否启用自动相关性确定
            n_features: 特征数量（启用ARD时必须指定）
        """
        self.ard = ard
        self.n_features = n_features
        self.params: np.ndarray = np.array([])
        self.param_bounds: List[Tuple[float, float]] = []
        
    @abstractmethod
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算核矩阵
        """
        pass
    
    @abstractmethod
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算核函数对超参数的梯度
        """
        pass
    
    def set_params(self, params: np.ndarray) -> None:
        """
        设置超参数
        """
        if len(params) != len(self.param_bounds):
            raise ValueError(f"期望 {len(self.param_bounds)} 个参数，但收到 {len(params)} 个")
        self.params = params.copy()
    
    def get_params(self) -> np.ndarray:
        """
        获取当前超参数
        """
        return self.params.copy()
    
    def get_param_bounds(self) -> List[Tuple[float, float]]:
        """
        获取超参数的边界
        """
        return self.param_bounds
    
    def n_params(self) -> int:
        """
        获取超参数数量
        """
        return len(self.param_bounds)


class RBF(Kernel):
    """
    径向基函数（RBF）核函数
    
    k(x1, x2) = sigma_f^2 * exp(-0.5 * sum_{d=1 to D} (x1_d - x2_d)^2 / l_d^2)
    
    其中 l_d 是每个特征的长度尺度，sigma_f 是信号标准差
    """
    
    def __init__(self, ard: bool = False, n_features: Optional[int] = None,
                 length_scale: float = 1.0, signal_std: float = 1.0):
        """
        初始化RBF核函数
        
        参数:
            ard: 是否启用自动相关性确定
            n_features: 特征数量（启用ARD时必须指定）
            length_scale: 初始长度尺度
            signal_std: 初始信号标准差
        """
        super().__init__(ard, n_features)
        
        if ard:
            if n_features is None or n_features <= 0:
                raise ValueError("启用ARD时必须指定n_features")
            self.params = np.array([length_scale] * n_features + [signal_std])
            self.param_bounds = [(1e-5, 1e5)] * n_features + [(1e-5, 1e5)]
        else:
            self.params = np.array([length_scale, signal_std])
            self.param_bounds = [(1e-5, 1e5), (1e-5, 1e5)]
    
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算RBF核矩阵
        """
        if X2 is None:
            X2 = X1
        
        n1, n_features = X1.shape
        n2 = X2.shape[0]
        
        if self.ard:
            length_scales = self.params[:-1]
            signal_std = self.params[-1]
            
            X1_scaled = X1 / length_scales
            X2_scaled = X2 / length_scales
            
            dist_sq = cdist(X1_scaled, X2_scaled, 'sqeuclidean')
        else:
            length_scale = self.params[0]
            signal_std = self.params[1]
            
            dist_sq = cdist(X1, X2, 'sqeuclidean') / (length_scale ** 2)
        
        K = signal_std ** 2 * np.exp(-0.5 * dist_sq)
        
        return K
    
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算RBF核函数对超参数的梯度
        
        返回:
            gradients: 形状为 (n1, n2, n_params) 的梯度数组
        """
        if X2 is None:
            X2 = X1
        
        n1, n_features = X1.shape
        n2 = X2.shape[0]
        n_params = self.n_params()
        
        K = self(X1, X2)
        gradients = np.zeros((n1, n2, n_params))
        
        if self.ard:
            length_scales = self.params[:-1]
            signal_std = self.params[-1]
            
            for d in range(n_features):
                X1_d = X1[:, d:d+1]
                X2_d = X2[:, d:d+1]
                dist_sq_d = cdist(X1_d, X2_d, 'sqeuclidean') / (length_scales[d] ** 3)
                gradients[:, :, d] = K * dist_sq_d
            
            gradients[:, :, -1] = 2 * K / signal_std
        else:
            length_scale = self.params[0]
            signal_std = self.params[1]
            
            dist_sq = cdist(X1, X2, 'sqeuclidean') / (length_scale ** 3)
            gradients[:, :, 0] = K * dist_sq
            
            gradients[:, :, 1] = 2 * K / signal_std
        
        return gradients
    
    def get_importance_scores(self) -> np.ndarray:
        """
        当启用ARD时，获取特征重要性分数
        
        重要性分数定义为 1 / length_scale^2
        """
        if not self.ard:
            raise ValueError("ARD未启用，无法计算特征重要性")
        
        length_scales = self.params[:-1]
        importance = 1.0 / (length_scales ** 2)
        
        return importance


class Matern(Kernel):
    """
    Matérn核函数
    
    对于 nu = 3/2:
    k(x1, x2) = sigma_f^2 * (1 + sqrt(3) * d / l) * exp(-sqrt(3) * d / l)
    
    对于 nu = 5/2:
    k(x1, x2) = sigma_f^2 * (1 + sqrt(5) * d / l + 5 * d^2 / (3 * l^2)) * exp(-sqrt(5) * d / l)
    
    其中 d = |x1 - x2|，l 是长度尺度，sigma_f 是信号标准差
    """
    
    def __init__(self, ard: bool = False, n_features: Optional[int] = None,
                 length_scale: float = 1.0, signal_std: float = 1.0, nu: float = 1.5):
        """
        初始化Matérn核函数
        
        参数:
            ard: 是否启用自动相关性确定
            n_features: 特征数量（启用ARD时必须指定）
            length_scale: 初始长度尺度
            signal_std: 初始信号标准差
            nu: 平滑度参数（1.5 或 2.5）
        """
        super().__init__(ard, n_features)
        
        if nu not in [1.5, 2.5]:
            raise ValueError("当前仅支持 nu = 1.5 和 nu = 2.5")
        
        self.nu = nu
        
        if ard:
            if n_features is None or n_features <= 0:
                raise ValueError("启用ARD时必须指定n_features")
            self.params = np.array([length_scale] * n_features + [signal_std])
            self.param_bounds = [(1e-5, 1e5)] * n_features + [(1e-5, 1e5)]
        else:
            self.params = np.array([length_scale, signal_std])
            self.param_bounds = [(1e-5, 1e5), (1e-5, 1e5)]
    
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算Matérn核矩阵
        """
        if X2 is None:
            X2 = X1
        
        if self.ard:
            length_scales = self.params[:-1]
            signal_std = self.params[-1]
            
            X1_scaled = X1 / length_scales
            X2_scaled = X2 / length_scales
            
            dist = cdist(X1_scaled, X2_scaled, 'euclidean')
        else:
            length_scale = self.params[0]
            signal_std = self.params[1]
            
            dist = cdist(X1, X2, 'euclidean') / length_scale
        
        if self.nu == 1.5:
            factor = np.sqrt(3)
            K = signal_std ** 2 * (1 + factor * dist) * np.exp(-factor * dist)
        else:
            factor = np.sqrt(5)
            K = signal_std ** 2 * (1 + factor * dist + 5 * dist ** 2 / 3) * np.exp(-factor * dist)
        
        return K
    
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算Matérn核函数对超参数的梯度
        """
        if X2 is None:
            X2 = X1
        
        n1, n_features = X1.shape
        n2 = X2.shape[0]
        n_params = self.n_params()
        
        K = self(X1, X2)
        gradients = np.zeros((n1, n2, n_params))
        
        if self.ard:
            length_scales = self.params[:-1]
            signal_std = self.params[-1]
            
            for d in range(n_features):
                X1_d = X1[:, d:d+1]
                X2_d = X2[:, d:d+1]
                
                if self.nu == 1.5:
                    X1_scaled = X1 / length_scales
                    X2_scaled = X2 / length_scales
                    dist = cdist(X1_scaled, X2_scaled, 'euclidean')
                    dist_d = cdist(X1_d, X2_d, 'euclidean') / length_scales[d]
                    
                    factor = np.sqrt(3)
                    exp_term = np.exp(-factor * dist)
                    grad_d = (signal_std ** 2) * factor * (dist_d / (length_scales[d] * dist + 1e-10)) * \
                             exp_term * (1 + factor * dist - factor * dist_d * (1 + factor * dist) / (dist + 1e-10))
                else:
                    X1_scaled = X1 / length_scales
                    X2_scaled = X2 / length_scales
                    dist = cdist(X1_scaled, X2_scaled, 'euclidean')
                    dist_d = cdist(X1_d, X2_d, 'euclidean') / length_scales[d]
                    
                    factor = np.sqrt(5)
                    exp_term = np.exp(-factor * dist)
                    grad_d = (signal_std ** 2) * (5 * dist_d / (3 * length_scales[d] * (dist + 1e-10))) * \
                             exp_term * (3 + 3 * factor * dist - 5 * dist ** 2 - factor * 5 * dist_d ** 2)
                
                gradients[:, :, d] = grad_d
            
            gradients[:, :, -1] = 2 * K / signal_std
        else:
            length_scale = self.params[0]
            signal_std = self.params[1]
            
            dist = cdist(X1, X2, 'euclidean') / length_scale
            
            if self.nu == 1.5:
                factor = np.sqrt(3)
                exp_term = np.exp(-factor * dist)
                grad_l = (signal_std ** 2) * factor * (dist / length_scale) * exp_term * (1 + factor * dist)
            else:
                factor = np.sqrt(5)
                exp_term = np.exp(-factor * dist)
                grad_l = (signal_std ** 2) * (5 * dist / (3 * length_scale)) * exp_term * \
                          (3 + 3 * factor * dist - 5 * dist ** 2)
            
            gradients[:, :, 0] = grad_l
            gradients[:, :, 1] = 2 * K / signal_std
        
        return gradients
    
    def get_importance_scores(self) -> np.ndarray:
        """
        当启用ARD时，获取特征重要性分数
        """
        if not self.ard:
            raise ValueError("ARD未启用，无法计算特征重要性")
        
        length_scales = self.params[:-1]
        importance = 1.0 / (length_scales ** 2)
        
        return importance


class CompositeKernel(Kernel):
    """
    组合核函数：RBF + Matérn
    
    用于捕捉不同类型的非线性关系
    """
    
    def __init__(self, rbf_kernel: RBF, matern_kernel: Matern, weight: float = 0.5):
        """
        初始化组合核函数
        
        参数:
            rbf_kernel: RBF核函数实例
            matern_kernel: Matérn核函数实例
            weight: RBF核函数的权重（Matérn权重为 1 - weight）
        """
        self.rbf = rbf_kernel
        self.matern = matern_kernel
        self.weight = weight
        
        rbf_params = rbf_kernel.get_params()
        matern_params = matern_kernel.get_params()
        self.params = np.concatenate([rbf_params, matern_params, [weight]])
        
        rbf_bounds = rbf_kernel.get_param_bounds()
        matern_bounds = matern_kernel.get_param_bounds()
        self.param_bounds = rbf_bounds + matern_bounds + [(0.01, 0.99)]
    
    def __call__(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算组合核矩阵
        """
        K_rbf = self.rbf(X1, X2)
        K_matern = self.matern(X1, X2)
        
        weight = self.params[-1]
        
        return weight * K_rbf + (1 - weight) * K_matern
    
    def gradient(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算组合核函数的梯度
        """
        if X2 is None:
            X2 = X1
        
        n1 = X1.shape[0]
        n2 = X2.shape[0]
        
        grad_rbf = self.rbf.gradient(X1, X2)
        grad_matern = self.matern.gradient(X1, X2)
        
        K_rbf = self.rbf(X1, X2)
        K_matern = self.matern(X1, X2)
        
        n_rbf_params = grad_rbf.shape[2]
        n_matern_params = grad_matern.shape[2]
        n_total_params = n_rbf_params + n_matern_params + 1
        
        gradients = np.zeros((n1, n2, n_total_params))
        
        weight = self.params[-1]
        
        gradients[:, :, :n_rbf_params] = weight * grad_rbf
        gradients[:, :, n_rbf_params:n_rbf_params + n_matern_params] = (1 - weight) * grad_matern
        gradients[:, :, -1] = K_rbf - K_matern
        
        return gradients
    
    def set_params(self, params: np.ndarray) -> None:
        """
        设置超参数
        """
        super().set_params(params)
        
        n_rbf_params = self.rbf.n_params()
        self.rbf.set_params(params[:n_rbf_params])
        self.matern.set_params(params[n_rbf_params:-1])
        self.weight = params[-1]
    
    def get_importance_scores(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取RBF和Matérn核函数的特征重要性分数
        """
        rbf_importance = self.rbf.get_importance_scores() if self.rbf.ard else None
        matern_importance = self.matern.get_importance_scores() if self.matern.ard else None
        
        return rbf_importance, matern_importance


def create_kernel(kernel_type: str, ard: bool = False, 
                  n_features: Optional[int] = None, **kwargs) -> Kernel:
    """
    便捷函数：创建核函数
    
    参数:
        kernel_type: 核函数类型 ('rbf', 'matern', 'composite')
        ard: 是否启用ARD
        n_features: 特征数量
        **kwargs: 其他参数传递给核函数构造函数
    
    返回:
        Kernel实例
    """
    if kernel_type == 'rbf':
        return RBF(ard=ard, n_features=n_features, **kwargs)
    elif kernel_type == 'matern':
        return Matern(ard=ard, n_features=n_features, **kwargs)
    elif kernel_type == 'composite':
        rbf_ard = kwargs.pop('rbf_ard', ard)
        matern_ard = kwargs.pop('matern_ard', ard)
        
        rbf = RBF(ard=rbf_ard, n_features=n_features, 
                  length_scale=kwargs.get('rbf_length_scale', 1.0),
                  signal_std=kwargs.get('rbf_signal_std', 1.0))
        
        matern = Matern(ard=matern_ard, n_features=n_features,
                        length_scale=kwargs.get('matern_length_scale', 1.0),
                        signal_std=kwargs.get('matern_signal_std', 1.0),
                        nu=kwargs.get('nu', 1.5))
        
        weight = kwargs.get('weight', 0.5)
        
        return CompositeKernel(rbf, matern, weight)
    else:
        raise ValueError(f"未知的核函数类型: {kernel_type}")
