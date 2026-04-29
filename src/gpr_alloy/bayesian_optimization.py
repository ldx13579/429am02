import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class HyperparameterSearchSpace:
    """
    超参数搜索空间定义
    """
    name: str
    param_type: str
    values: Optional[List[Any]] = None
    low: Optional[float] = None
    high: Optional[float] = None
    log_scale: bool = False
    
    def sample(self, random_state: Optional[np.random.RandomState]) -> Any:
        """
        从搜索空间中采样
        """
        if self.param_type == 'categorical':
            return random_state.choice(self.values)
        elif self.param_type == 'int':
            return random_state.randint(int(self.low), int(self.high) + 1)
        elif self.param_type == 'float':
            if self.log_scale:
                return np.exp(random_state.uniform(np.log(self.low), np.log(self.high)))
            else:
                return random_state.uniform(self.low, self.high)
        else:
            raise ValueError(f"未知的参数类型: {self.param_type}")
    
    def get_bounds(self) -> Optional[Tuple[float, float]]:
        """
        获取数值参数的边界
        """
        if self.param_type in ['int', 'float']:
            return (self.low, self.high)
        return None


def get_default_dkgp_search_space(input_dim: int) -> Dict[str, HyperparameterSearchSpace]:
    """
    获取DKGP的默认超参数搜索空间
    
    参数:
        input_dim: 输入维度
    
    返回:
        超参数搜索空间字典
    """
    return {
        'architecture': HyperparameterSearchSpace(
            name='architecture',
            param_type='categorical',
            values=['default', 'small', 'deep']
        ),
        'activation': HyperparameterSearchSpace(
            name='activation',
            param_type='categorical',
            values=['relu', 'tanh', 'leaky_relu']
        ),
        'latent_dim_ratio': HyperparameterSearchSpace(
            name='latent_dim_ratio',
            param_type='int',
            low=1,
            high=4
        ),
        'n_mixtures': HyperparameterSearchSpace(
            name='n_mixtures',
            param_type='int',
            low=2,
            high=8
        ),
        'kernel_type': HyperparameterSearchSpace(
            name='kernel_type',
            param_type='categorical',
            values=['spectral_mixture', 'rbf', 'matern']
        ),
        'batch_norm': HyperparameterSearchSpace(
            name='batch_norm',
            param_type='categorical',
            values=[True, False]
        ),
    }


class AcquisitionFunction(ABC):
    """
    采集函数基类
    """
    
    @abstractmethod
    def __call__(self,
                 mean: np.ndarray,
                 std: np.ndarray,
                 best_value: float,
                 explore_factor: float = 0.01) -> np.ndarray:
        """
        计算采集函数值
        
        参数:
            mean: 预测均值
            std: 预测标准差
            best_value: 当前最优值
            explore_factor: 探索因子
        
        返回:
            采集函数值
        """
        pass


class ExpectedImprovement(AcquisitionFunction):
    """
    期望改进（Expected Improvement）采集函数
    
    EI(x) = E[max(f(x) - f(x+), 0)]
    
    其中 f(x+) 是当前观测到的最优值
    """
    
    def __call__(self,
                 mean: np.ndarray,
                 std: np.ndarray,
                 best_value: float,
                 explore_factor: float = 0.01) -> np.ndarray:
        """
        计算期望改进
        """
        from scipy.stats import norm
        
        mean = mean.flatten()
        std = std.flatten()
        
        improvement = mean - best_value - explore_factor
        
        Z = np.where(std > 1e-10, improvement / std, 0.0)
        
        cdf_Z = norm.cdf(Z)
        pdf_Z = norm.pdf(Z)
        
        ei = improvement * cdf_Z + std * pdf_Z
        
        ei = np.where(std > 1e-10, ei, 0.0)
        
        return ei


class UpperConfidenceBound(AcquisitionFunction):
    """
    上置信界（Upper Confidence Bound）采集函数
    
    UCB(x) = μ(x) + κ * σ(x)
    """
    
    def __init__(self, kappa: float = 2.0):
        self.kappa = kappa
    
    def __call__(self,
                 mean: np.ndarray,
                 std: np.ndarray,
                 best_value: float,
                 explore_factor: float = 0.01) -> np.ndarray:
        """
        计算上置信界
        """
        return mean.flatten() + self.kappa * std.flatten()


class ProbabilityOfImprovement(AcquisitionFunction):
    """
    改进概率（Probability of Improvement）采集函数
    
    PI(x) = P(f(x) > f(x+) + ξ)
    """
    
    def __init__(self, xi: float = 0.01):
        self.xi = xi
    
    def __call__(self,
                 mean: np.ndarray,
                 std: np.ndarray,
                 best_value: float,
                 explore_factor: float = 0.01) -> np.ndarray:
        """
        计算改进概率
        """
        from scipy.stats import norm
        
        mean = mean.flatten()
        std = std.flatten()
        
        improvement = mean - best_value - self.xi
        Z = np.where(std > 1e-10, improvement / std, -np.inf)
        
        pi = norm.cdf(Z)
        
        return np.where(std > 1e-10, pi, 0.0)


class SimpleGaussianProcessSurrogate:
    """
    简单的高斯过程代理模型
    用于贝叶斯优化中的目标函数建模
    """
    
    def __init__(self, noise_level: float = 1e-4):
        self.noise_level = noise_level
        self.X_obs: Optional[np.ndarray] = None
        self.y_obs: Optional[np.ndarray] = None
        self.L: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
    
    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray,
                     length_scale: float = 1.0,
                     signal_std: float = 1.0) -> np.ndarray:
        """
        RBF核函数
        """
        from scipy.spatial.distance import cdist
        
        dist_sq = cdist(X1, X2, 'sqeuclidean') / (length_scale ** 2)
        return signal_std ** 2 * np.exp(-0.5 * dist_sq)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        拟合代理模型
        """
        from scipy.linalg import cholesky, solve_triangular
        
        self.X_obs = X.copy()
        self.y_obs = y.copy().flatten()
        
        K = self._rbf_kernel(self.X_obs, self.X_obs)
        K_noise = K + self.noise_level * np.eye(K.shape[0])
        
        try:
            self.L = cholesky(K_noise, lower=True)
            self.alpha = solve_triangular(
                self.L.T,
                solve_triangular(self.L, self.y_obs, lower=True)
            )
        except np.linalg.LinAlgError:
            eps = 1e-3
            K_noise = K + (self.noise_level + eps) * np.eye(K.shape[0])
            self.L = cholesky(K_noise, lower=True)
            self.alpha = solve_triangular(
                self.L.T,
                solve_triangular(self.L, self.y_obs, lower=True)
            )
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测
        """
        from scipy.linalg import solve_triangular
        
        if self.X_obs is None:
            return np.zeros(X.shape[0]), np.ones(X.shape[0])
        
        K_s = self._rbf_kernel(self.X_obs, X)
        K_ss = self._rbf_kernel(X, X)
        
        mean = K_s.T @ self.alpha
        
        v = solve_triangular(self.L, K_s, lower=True)
        
        var = np.diag(K_ss) - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 1e-10)
        std = np.sqrt(var)
        
        return mean, std


class BayesianOptimizer:
    """
    贝叶斯优化器
    
    用于自动搜索神经网络结构和核参数
    """
    
    def __init__(self,
                 search_space: Dict[str, HyperparameterSearchSpace],
                 objective_function: Callable[[Dict[str, Any]], float],
                 acquisition: str = 'ei',
                 n_initial_samples: int = 5,
                 max_iterations: int = 20,
                 random_state: int = 42):
        """
        初始化贝叶斯优化器
        
        参数:
            search_space: 超参数搜索空间
            objective_function: 目标函数，输入超参数字典，返回目标值（最大化）
            acquisition: 采集函数类型 ('ei', 'ucb', 'pi')
            n_initial_samples: 初始采样数量
            max_iterations: 最大迭代次数
            random_state: 随机种子
        """
        self.search_space = search_space
        self.objective_function = objective_function
        self.acquisition_type = acquisition
        self.n_initial_samples = n_initial_samples
        self.max_iterations = max_iterations
        self.random_state = random_state
        
        self.rng = np.random.RandomState(random_state)
        
        if acquisition == 'ei':
            self.acquisition = ExpectedImprovement()
        elif acquisition == 'ucb':
            self.acquisition = UpperConfidenceBound()
        elif acquisition == 'pi':
            self.acquisition = ProbabilityOfImprovement()
        else:
            raise ValueError(f"未知的采集函数: {acquisition}")
        
        self.surrogate = SimpleGaussianProcessSurrogate()
        
        self.X_observed: List[Dict[str, Any]] = []
        self.y_observed: List[float] = []
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_value: float = -np.inf
        
        self.history: List[Dict[str, Any]] = []
    
    def _sample_random_params(self) -> Dict[str, Any]:
        """
        随机采样超参数
        """
        params = {}
        for name, space in self.search_space.items():
            params[name] = space.sample(self.rng)
        return params
    
    def _params_to_array(self, params_list: List[Dict[str, Any]]) -> np.ndarray:
        """
        将参数字典列表转换为数值数组（用于代理模型）
        
        注意：这是一个简单的编码方式
        """
        if not params_list:
            return np.array([])
        
        encoded_list = []
        
        for params in params_list:
            encoded = []
            for name in sorted(self.search_space.keys()):
                space = self.search_space[name]
                value = params[name]
                
                if space.param_type == 'categorical':
                    idx = space.values.index(value)
                    encoded.append(idx)
                elif space.param_type == 'int':
                    encoded.append(float(value))
                elif space.param_type == 'float':
                        if space.log_scale:
                            encoded.append(np.log(value))
                        else:
                            encoded.append(value)
            
            encoded_list.append(encoded)
        
        return np.array(encoded_list)
    
    def _generate_candidates(self, n_candidates: int = 100) -> List[Dict[str, Any]]:
        """
        生成候选超参数候选集
        """
        candidates = []
        for _ in range(n_candidates):
            candidates.append(self._sample_random_params())
        return candidates
    
    def optimize(self, verbose: bool = True) -> Tuple[Dict[str, Any], float]:
        """
        执行贝叶斯优化
        
        参数:
            verbose: 是否打印进度
        
        返回:
            最优参数和最优值
        """
        if verbose:
            print("开始贝叶斯优化...")
            print(f"  初始采样数量: {self.n_initial_samples}")
            print(f"  最大迭代次数: {self.max_iterations}")
        
        for i in range(self.n_initial_samples):
            params = self._sample_random_params()
            
            if verbose:
                print(f"\n初始采样 {i + 1}/{self.n_initial_samples}:")
                print(f"  参数: {params}")
            
            try:
                value = self.objective_function(params)
                
                if verbose:
                    print(f"  目标值: {value:.4f}")
                
                self.X_observed.append(params)
                self.y_observed.append(value)
                
                if value > self.best_value:
                    self.best_value = value
                    self.best_params = params.copy()
                
                self.history.append({
                    'iteration': i + 1,
                    'type': 'initial',
                    'params': params,
                    'value': value,
                    'best_value': self.best_value
                })
            except Exception as e:
                    if verbose:
                        print(f"  评估失败: {e}")
        
        for iteration in range(self.max_iterations):
            if verbose:
                print(f"\n贝叶斯优化迭代 {iteration + 1}/{self.max_iterations}:")
            
            X_array = self._params_to_array(self.X_observed)
            y_array = np.array(self.y_observed)
            
            if len(X_array) >= 2:
                self.surrogate.fit(X_array, y_array)
                
                candidates = self._generate_candidates(n_candidates=100)
                candidates_array = self._params_to_array(candidates)
                
                if len(candidates_array) > 0:
                    mean, std = self.surrogate.predict(candidates_array)
                    
                    acquisition_values = self.acquisition(
                        mean, std, self.best_value
                    )
                    
                    best_idx = np.argmax(acquisition_values)
                    next_params = candidates[best_idx]
                else:
                    next_params = self._sample_random_params()
            else:
                next_params = self._sample_random_params()
            
            if verbose:
                print(f"  选择参数: {next_params}")
            
            try:
                value = self.objective_function(next_params)
                
                if verbose:
                    print(f"  目标值: {value:.4f}")
                
                self.X_observed.append(next_params)
                self.y_observed.append(value)
                
                if value > self.best_value:
                    self.best_value = value
                    self.best_params = next_params.copy()
                    if verbose:
                        print(f"  [新最优] 目标值: {value:.4f}")
                
                self.history.append({
                    'iteration': iteration + 1 + self.n_initial_samples,
                    'type': 'bayesian',
                    'params': next_params,
                    'value': value,
                    'best_value': self.best_value
                })
            except Exception as e:
                if verbose:
                    print(f"  评估失败: {e}")
        
        if verbose:
            print(f"\n贝叶斯优化完成！")
            print(f"  最优参数: {self.best_params}")
            print(f"  最优目标值: {self.best_value:.4f}")
        
        return self.best_params, self.best_value
    
    def get_history(self) -> List[Dict[str, Any]]:
        """
        获取优化历史
        """
        return deepcopy(self.history)
    
    def get_best(self) -> Tuple[Optional[Dict[str, Any]], float]:
        """
        获取最优参数和值
        """
        return self.best_params, self.best_value


def create_objective_function(X_train: np.ndarray,
                               y_train: np.ndarray,
                               X_val: np.ndarray,
                               y_val: np.ndarray,
                               input_dim: int,
                               metric: str = 'r2',
                               model_type: str = 'dkgp') -> Callable[[Dict[str, Any]], float]:
    """
    创建目标函数（用于贝叶斯优化）
    
    参数:
        X_train: 训练特征
        y_train: 训练目标
        X_val: 验证特征
        y_val: 验证目标
        input_dim: 输入维度
        metric: 优化指标 ('r2', 'rmse', 'mll')
        model_type: 模型类型 ('dkgp', 'gpr')
    
    返回:
        目标函数
    """
    from sklearn.metrics import r2_score, mean_squared_error
    
    def objective(params: Dict[str, Any]) -> float:
        """
        目标函数：返回要最大化的值
        """
        try:
            if model_type == 'dkgp':
                from .deep_kernel_gp import create_deep_kernel_gp
                
                latent_dim = params.get('latent_dim_ratio', 2) * input_dim
                
                model = create_deep_kernel_gp(
                    input_dim=input_dim,
                    architecture=params.get('architecture', 'default'),
                    latent_dim=latent_dim,
                    kernel_type=params.get('kernel_type', 'spectral_mixture'),
                    n_mixtures=params.get('n_mixtures', 5),
                    activation=params.get('activation', 'relu'),
                    batch_norm=params.get('batch_norm', True),
                    random_state=np.random.randint(0, 1000)
                )
                
                model.fit(
                    X_train, y_train,
                    optimize=True,
                    n_iterations=3,
                    gpr_optimize_restarts=2,
                    verbose=False
                )
            else:
                from .gpr_model import train_gpr
                
                model = train_gpr(
                    X_train, y_train,
                    kernel_type=params.get('kernel_type', 'rbf'),
                    ard=params.get('ard', True),
                    n_restarts=3,
                    random_state=np.random.randint(0, 1000)
                )
            
            y_pred, y_std = model.predict(X_val, return_std=True)
            
            if metric == 'r2':
                score = r2_score(y_val, y_pred)
                return score
            elif metric == 'rmse':
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                return -rmse
            elif metric == 'mll':
                try:
                    mll = model.get_marginal_log_likelihood()
                    return mll
                except:
                    return -np.inf
            else:
                raise ValueError(f"未知的指标: {metric}")
        
        except Exception as e:
            print(f"    目标函数评估错误: {e}")
            return -np.inf
    
    return objective
