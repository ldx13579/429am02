import numpy as np
import pandas as pd
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler


class AlloyDataset:
    """
    合金材料数据集类，用于管理成分-工艺数据和弹性模量目标值
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        np.random.seed(random_state)
        self.X: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.feature_names: List[str] = []
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_scaled = False
        
    def generate_data(self, n_samples: int = 50, noise: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成合金成分-工艺数据和对应的弹性模量
        
        特征包括：
        - 元素配比（如 Al, Cu, Mg, Zn, Si）
        - 热处理温度
        - 冷却速率
        
        使用物理启发的函数生成弹性模量目标值
        """
        np.random.seed(self.random_state)
        
        n_elements = 5
        n_process = 2
        
        self.feature_names = [
            'Al', 'Cu', 'Mg', 'Zn', 'Si',  # 元素配比
            'heat_treatment_temp',          # 热处理温度
            'cooling_rate'                  # 冷却速率
        ]
        
        X = np.zeros((n_samples, n_elements + n_process))
        
        for i in range(n_elements):
            X[:, i] = np.random.uniform(0, 10, n_samples)
        
        X[:, 5] = np.random.uniform(200, 500, n_samples)
        X[:, 6] = np.random.uniform(1, 100, n_samples)
        
        y = self._true_elastic_modulus(X)
        
        noise_level = noise * np.std(y)
        y += np.random.normal(0, noise_level, n_samples)
        
        self.X = X
        self.y = y.reshape(-1, 1)
        
        return X, self.y.flatten()
    
    def _true_elastic_modulus(self, X: np.ndarray) -> np.ndarray:
        """
        真实弹性模量函数（基于物理原理的模拟函数）
        
        考虑因素：
        1. 元素配比的交互效应
        2. 热处理温度对晶粒尺寸的影响
        3. 冷却速率对位错密度的影响
        """
        elements = X[:, :5]
        heat_temp = X[:, 5]
        cooling_rate = X[:, 6]
        
        base_E = 70
        
        al_factor = 1 + 0.02 * elements[:, 0]
        cu_factor = 1 + 0.03 * elements[:, 1] - 0.001 * (elements[:, 1] ** 2)
        mg_factor = 1 + 0.025 * elements[:, 2]
        zn_factor = 1 + 0.015 * elements[:, 3]
        si_factor = 1 + 0.02 * elements[:, 4] - 0.0005 * (elements[:, 4] ** 2)
        
        element_interaction = 1 + 0.01 * elements[:, 0] * elements[:, 1] * \
                               np.exp(-0.01 * (elements[:, 0] + elements[:, 1]))
        
        temp_optimal = 350
        temp_factor = 1 - 0.0005 * (heat_temp - temp_optimal) ** 2 / 1000
        
        cooling_factor = 1 + 0.005 * np.log(cooling_rate + 1)
        
        E = base_E * al_factor * cu_factor * mg_factor * zn_factor * si_factor * \
            element_interaction * temp_factor * cooling_factor
        
        return E
    
    def scale_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        标准化特征和目标值
        """
        if self.X is None or self.y is None:
            raise ValueError("数据尚未生成，请先调用 generate_data()")
        
        X_scaled = self.scaler_X.fit_transform(self.X)
        y_scaled = self.scaler_y.fit_transform(self.y)
        
        self.is_scaled = True
        
        return X_scaled, y_scaled.flatten()
    
    def inverse_transform_y(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        将标准化的目标值转换回原始尺度
        """
        return self.scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
    
    def inverse_transform_y_std(self, std_scaled: np.ndarray) -> np.ndarray:
        """
        将标准化的标准差转换回原始尺度
        """
        return std_scaled * self.scaler_y.scale_[0]
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        将数据转换为DataFrame格式
        """
        if self.X is None or self.y is None:
            raise ValueError("数据尚未生成，请先调用 generate_data()")
        
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df['elastic_modulus'] = self.y.flatten()
        
        return df
    
    def generate_extrapolation_points(self, n_points: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成外延测试点（用于评估模型的外延预测能力）
        
        这些点位于训练数据分布之外
        """
        np.random.seed(self.random_state + 100)
        
        X_extra = np.zeros((n_points, len(self.feature_names)))
        
        for i in range(5):
            X_extra[:, i] = np.random.uniform(-2, 12, n_points)
        
        X_extra[:, 5] = np.random.uniform(150, 550, n_points)
        X_extra[:, 6] = np.random.uniform(0.1, 150, n_points)
        
        y_extra = self._true_elastic_modulus(X_extra)
        
        return X_extra, y_extra


def generate_alloy_data(n_samples: int = 50, noise: float = 0.05, 
                        random_state: int = 42) -> AlloyDataset:
    """
    便捷函数：生成合金数据集
    
    参数:
        n_samples: 样本数量
        noise: 噪声水平（相对于目标值标准差的比例）
        random_state: 随机种子
    
    返回:
        AlloyDataset实例
    """
    dataset = AlloyDataset(random_state=random_state)
    dataset.generate_data(n_samples=n_samples, noise=noise)
    
    return dataset
