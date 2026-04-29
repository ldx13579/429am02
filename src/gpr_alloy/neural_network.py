import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable
from abc import ABC, abstractmethod


class ActivationFunction(ABC):
    """激活函数基类"""
    
    @abstractmethod
    def __call__(self, x: np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def derivative(self, x: np.ndarray) -> np.ndarray:
        pass


class ReLU(ActivationFunction):
    """ReLU激活函数"""
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0)
    
    def derivative(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)


class Tanh(ActivationFunction):
    """Tanh激活函数"""
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)
    
    def derivative(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - np.tanh(x) ** 2


class LeakyReLU(ActivationFunction):
    """LeakyReLU激活函数"""
    
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, x, self.alpha * x)
    
    def derivative(self, x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, 1.0, self.alpha)


class Sigmoid(ActivationFunction):
    """Sigmoid激活函数"""
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
    
    def derivative(self, x: np.ndarray) -> np.ndarray:
        s = self(x)
        return s * (1.0 - s)


ACTIVATION_FUNCTIONS: Dict[str, ActivationFunction] = {
    'relu': ReLU(),
    'tanh': Tanh(),
    'leaky_relu': LeakyReLU(),
    'sigmoid': Sigmoid(),
}


class NeuralNetworkFeatureExtractor:
    """
    神经网络特征提取器
    
    将原始成分-工艺特征映射到高维隐空间，
    用于深度核高斯过程。
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int],
                 latent_dim: int,
                 activation: str = 'relu',
                 batch_norm: bool = True,
                 dropout_rate: float = 0.0,
                 random_state: int = 42):
        """
        初始化神经网络特征提取器
        
        参数:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表，例如 [64, 128, 64]
            latent_dim: 隐空间维度
            activation: 激活函数类型 ('relu', 'tanh', 'leaky_relu', 'sigmoid')
            batch_norm: 是否使用批归一化
            dropout_rate: Dropout率（0表示不使用）
            random_state: 随机种子
        """
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.activation_name = activation
        self.batch_norm = batch_norm
        self.dropout_rate = dropout_rate
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        self.activation = ACTIVATION_FUNCTIONS[activation]
        
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        
        if batch_norm:
            self.batch_norm_gammas: List[np.ndarray] = []
            self.batch_norm_betas: List[np.ndarray] = []
            self.running_means: List[np.ndarray] = []
            self.running_vars: List[np.ndarray] = []
        
        self._initialize_weights()
        
        self.is_trained = False
        self.training_mode = True
    
    def _initialize_weights(self) -> None:
        """
        使用Xavier初始化权重
        """
        dims = [self.input_dim] + self.hidden_dims + [self.latent_dim]
        
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            fan_out = dims[i + 1]
            
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            weight = np.random.uniform(-limit, limit, (fan_in, fan_out))
            bias = np.zeros(fan_out)
            
            self.weights.append(weight)
            self.biases.append(bias)
            
            if self.batch_norm and i < len(dims) - 2:
                gamma = np.ones(fan_out)
                beta = np.zeros(fan_out)
                self.batch_norm_gammas.append(gamma)
                self.batch_norm_betas.append(beta)
                self.running_means.append(np.zeros(fan_out))
                self.running_vars.append(np.ones(fan_out))
    
    def _batch_normalize(self, 
                         x: np.ndarray, 
                         layer_idx: int, 
                         training: bool,
                         momentum: float = 0.9) -> np.ndarray:
        """
        批归一化
        """
        if not self.batch_norm:
            return x
        
        if training:
            mean = np.mean(x, axis=0)
            var = np.var(x, axis=0)
            
            self.running_means[layer_idx] = (
                momentum * self.running_means[layer_idx] + 
                (1 - momentum) * mean
            )
            self.running_vars[layer_idx] = (
                momentum * self.running_vars[layer_idx] + 
                (1 - momentum) * var
            )
        else:
            mean = self.running_means[layer_idx]
            var = self.running_vars[layer_idx]
        
        x_normalized = (x - mean) / np.sqrt(var + 1e-8)
        
        gamma = self.batch_norm_gammas[layer_idx]
        beta = self.batch_norm_betas[layer_idx]
        
        return gamma * x_normalized + beta
    
    def _dropout(self, x: np.ndarray, training: bool) -> np.ndarray:
        """
        Dropout正则化
        """
        if self.dropout_rate <= 0 or not training:
            return x
        
        mask = (np.random.rand(*x.shape) > self.dropout_rate).astype(float)
        return x * mask / (1 - self.dropout_rate)
    
    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        """
        前向传播
        
        参数:
            X: 输入特征矩阵 (n_samples, input_dim)
            training: 是否为训练模式
        
        返回:
            隐空间特征 (n_samples, latent_dim)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        h = X.copy()
        
        n_layers = len(self.weights)
        
        for i in range(n_layers):
            h = h @ self.weights[i] + self.biases[i]
            
            if i < n_layers - 1:
                if self.batch_norm:
                    h = self._batch_normalize(h, i, training)
                
                h = self.activation(h)
                
                h = self._dropout(h, training)
        
        return h
    
    def __call__(self, X: np.ndarray) -> np.ndarray:
        """
        调用接口（默认使用评估模式）
        """
        return self.forward(X, training=False)
    
    def get_params(self) -> Dict[str, Any]:
        """
        获取所有参数
        """
        params = {
            'weights': [w.copy() for w in self.weights],
            'biases': [b.copy() for b in self.biases],
        }
        
        if self.batch_norm:
            params['batch_norm_gammas'] = [g.copy() for g in self.batch_norm_gammas]
            params['batch_norm_betas'] = [b.copy() for b in self.batch_norm_betas]
            params['running_means'] = [m.copy() for m in self.running_means]
            params['running_vars'] = [v.copy() for v in self.running_vars]
        
        return params
    
    def set_params(self, params: Dict[str, Any]) -> None:
        """
        设置参数
        """
        self.weights = [w.copy() for w in params['weights']]
        self.biases = [b.copy() for b in params['biases']]
        
        if self.batch_norm and 'batch_norm_gammas' in params:
            self.batch_norm_gammas = [g.copy() for g in params['batch_norm_gammas']]
            self.batch_norm_betas = [b.copy() for b in params['batch_norm_betas']]
            self.running_means = [m.copy() for m in params['running_means']]
            self.running_vars = [v.copy() for v in params['running_vars']]
    
    def get_param_count(self) -> int:
        """
        获取参数总数
        """
        count = 0
        for w, b in zip(self.weights, self.biases):
            count += w.size + b.size
        
        if self.batch_norm:
            for g, b in zip(self.batch_norm_gammas, self.batch_norm_betas):
                count += g.size + b.size
        
        return count
    
    def get_config(self) -> Dict[str, Any]:
        """
        获取网络配置
        """
        return {
            'input_dim': self.input_dim,
            'hidden_dims': self.hidden_dims.copy(),
            'latent_dim': self.latent_dim,
            'activation': self.activation_name,
            'batch_norm': self.batch_norm,
            'dropout_rate': self.dropout_rate,
            'random_state': self.random_state,
        }


def create_feature_extractor(input_dim: int,
                              architecture: str = 'default',
                              latent_dim: Optional[int] = None,
                              **kwargs) -> NeuralNetworkFeatureExtractor:
    """
    便捷函数：创建特征提取器
    
    参数:
        input_dim: 输入维度
        architecture: 预定义架构名称
            - 'default': [64, 128, 64]
            - 'small': [32, 64, 32]
            - 'large': [128, 256, 128, 64]
            - 'deep': [64, 128, 256, 128, 64]
        latent_dim: 隐空间维度（默认等于input_dim * 2）
        **kwargs: 其他传递给NeuralNetworkFeatureExtractor的参数
    
    返回:
        NeuralNetworkFeatureExtractor实例
    """
    architectures: Dict[str, List[int]] = {
        'default': [64, 128, 64],
        'small': [32, 64, 32],
        'large': [128, 256, 128, 64],
        'deep': [64, 128, 256, 128, 64],
        'shallow': [128],
    }
    
    if architecture not in architectures:
        raise ValueError(f"未知的架构类型: {architecture}")
    
    hidden_dims = architectures[architecture]
    
    if latent_dim is None:
        latent_dim = input_dim * 2
    
    return NeuralNetworkFeatureExtractor(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
        **kwargs
    )


def get_architecture_search_space() -> Dict[str, List[Any]]:
    """
    获取神经网络架构搜索空间（用于贝叶斯优化）
    
    返回:
        包含可搜索超参数的字典
    """
    return {
        'architecture': ['default', 'small', 'large', 'deep', 'shallow'],
        'activation': ['relu', 'tanh', 'leaky_relu'],
        'latent_dim_ratio': [1, 2, 3, 4],
        'batch_norm': [True, False],
        'dropout_rate': [0.0, 0.1, 0.2],
    }
