import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import cdist
import time


class LatentSpaceVisualizer:
    """
    隐空间可视化器
    
    用于：
    1. 降维可视化（PCA、t-SNE）
    2. 聚类分析
    3. 合金聚类结构展示
    
    新增功能：
    - 每次降维结果单独存储在字典中，便于多视图对比
    - 聚类数校验确保不超过样本数减一
    """
    
    def __init__(self,
                 random_state: int = 42):
        """
        初始化隐空间可视化器
        
        参数:
            random_state: 随机种子
        """
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.reductions: Dict[str, Dict[str, Any]] = {}
        
        self.latent_features: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.cluster_results: Dict[str, Dict[str, Any]] = {}
    
    def fit_transform_pca(self,
                           latent_features: np.ndarray,
                           n_components: int = 2,
                           name: Optional[str] = None,
                           **kwargs) -> np.ndarray:
        """
        使用PCA降维，结果存储在字典中便于多视图对比
        
        参数:
            latent_features: 隐空间特征 (n_samples, latent_dim)
            n_components: 降维后的维度
            name: 存储名称，默认为 'pca'
            **kwargs: 其他传递给PCA的参数
        
        返回:
            降维后的特征
        """
        self.latent_features = latent_features
        
        if name is None:
            name = 'pca'
            counter = 1
            while name in self.reductions:
                name = f'pca_{counter}'
                counter += 1
        
        pca_model = PCA(n_components=n_components, random_state=self.random_state, **kwargs)
        reduced = pca_model.fit_transform(latent_features)
        
        self.reductions[name] = {
            'method': 'pca',
            'reduced_features': reduced,
            'model': pca_model,
            'n_components': n_components,
            'explained_variance_ratio': pca_model.explained_variance_ratio_,
            'total_variance': np.sum(pca_model.explained_variance_ratio_),
            'timestamp': time.time()
        }
        
        return reduced
    
    def fit_transform_tsne(self,
                            latent_features: np.ndarray,
                            n_components: int = 2,
                            perplexity: float = 30.0,
                            name: Optional[str] = None,
                            **kwargs) -> np.ndarray:
        """
        使用t-SNE降维，结果存储在字典中便于多视图对比
        
        参数:
            latent_features: 隐空间特征
            n_components: 降维后的维度
            perplexity: t-SNE困惑度
            name: 存储名称，默认为 'tsne'
            **kwargs: 其他传递给TSNE的参数
        
        返回:
            降维后的特征
        """
        self.latent_features = latent_features
        
        if name is None:
            name = 'tsne'
            counter = 1
            while name in self.reductions:
                name = f'tsne_{counter}'
                counter += 1
        
        if 'perplexity' not in kwargs:
            kwargs['perplexity'] = min(perplexity, latent_features.shape[0] - 1)
        
        tsne_model = TSNE(
            n_components=n_components,
            random_state=self.random_state,
            **kwargs
        )
        
        reduced = tsne_model.fit_transform(latent_features)
        
        self.reductions[name] = {
            'method': 'tsne',
            'reduced_features': reduced,
            'model': tsne_model,
            'n_components': n_components,
            'perplexity': kwargs.get('perplexity', perplexity),
            'timestamp': time.time()
        }
        
        return reduced
    
    def get_reduction(self, name: str) -> Optional[Dict[str, Any]]:
        """
        获取指定名称的降维结果
        
        参数:
            name: 降维结果的名称
        
        返回:
            降维结果字典，如果不存在则返回None
        """
        return self.reductions.get(name)
    
    def list_reductions(self) -> List[str]:
        """
        列出所有已存储的降维结果名称
        
        返回:
            降维结果名称列表
        """
        return list(self.reductions.keys())
    
    def cluster_latent_space(self,
                              latent_features: np.ndarray,
                              n_clusters: Optional[int] = None,
                              max_clusters: int = 10,
                              method: str = 'kmeans',
                              name: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        对隐空间进行聚类，结果存储在字典中便于多视图对比
        
        参数:
            latent_features: 隐空间特征
            n_clusters: 聚类数量（如果为None则自动选择）
            max_clusters: 自动选择时的最大聚类数
            method: 聚类方法 ('kmeans')
            name: 存储名称，默认为 'cluster'
        
        返回:
            聚类标签和聚类信息
        """
        n_samples = latent_features.shape[0]
        
        if n_clusters is None:
            n_clusters = self._find_optimal_clusters(latent_features, max_clusters)
        else:
            max_allowed = min(n_samples - 1, max_clusters)
            if n_clusters >= n_samples:
                raise ValueError(f"聚类数 n_clusters={n_clusters} 必须小于样本数 n_samples={n_samples}")
            if n_clusters > max_clusters:
                raise ValueError(f"聚类数 n_clusters={n_clusters} 必须小于等于 max_clusters={max_clusters}")
            if n_clusters < 2:
                raise ValueError(f"聚类数 n_clusters={n_clusters} 必须至少为2")
        
        if method == 'kmeans':
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(latent_features)
            
            cluster_centers = kmeans.cluster_centers_
            
            silhouette = silhouette_score(latent_features, labels)
            calinski = calinski_harabasz_score(latent_features, labels)
            
            cluster_info = {
                'n_clusters': n_clusters,
                'method': method,
                'silhouette_score': silhouette,
                'calinski_harabasz_score': calinski,
                'cluster_centers': cluster_centers,
                'cluster_sizes': [np.sum(labels == i) for i in range(n_clusters)],
                'labels': labels,
                'timestamp': time.time()
            }
        else:
            raise ValueError(f"未知的聚类方法: {method}")
        
        self.labels = labels
        
        if name is None:
            name = 'cluster'
            counter = 1
            while name in self.cluster_results:
                name = f'cluster_{counter}'
                counter += 1
        
        self.cluster_results[name] = cluster_info
        
        return labels, cluster_info
    
    def get_cluster_result(self, name: str) -> Optional[Dict[str, Any]]:
        """
        获取指定名称的聚类结果
        
        参数:
            name: 聚类结果的名称
        
        返回:
            聚类结果字典，如果不存在则返回None
        """
        return self.cluster_results.get(name)
    
    def list_cluster_results(self) -> List[str]:
        """
        列出所有已存储的聚类结果名称
        
        返回:
            聚类结果名称列表
        """
        return list(self.cluster_results.keys())
    
    def _find_optimal_clusters(self,
                                latent_features: np.ndarray,
                                max_clusters: int) -> int:
        """
        使用肘部法则和轮廓系数寻找最优聚类数
        
        校验：
        - 最大聚类数不超过样本数减一
        - 在循环前校验范围
        """
        from sklearn.metrics import silhouette_score
        
        n_samples = latent_features.shape[0]
        
        max_clusters = min(max_clusters, n_samples - 1)
        
        if n_samples <= 2:
            return 2
        
        if max_clusters < 2:
            return 2
        
        min_clusters = 2
        max_clusters = max(min_clusters, max_clusters)
        
        max_clusters = min(max_clusters, n_samples - 1)
        
        if max_clusters < min_clusters:
            return min_clusters
        
        silhouette_scores = []
        inertias = []
        
        for k in range(min_clusters, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(latent_features)
            inertias.append(kmeans.inertia_)
            
            if k < n_samples:
                silhouette_scores.append(silhouette_score(latent_features, labels))
            else:
                silhouette_scores.append(-1)
        
        if not silhouette_scores or all(s == -1 for s in silhouette_scores):
            return min_clusters
        
        best_k_silhouette = np.argmax(silhouette_scores) + min_clusters
        
        inertias = np.array(inertias)
        if len(inertias) >= 2:
            diffs = inertias[:-1] - inertias[1:]
            diffs = np.where(diffs == 0, 1e-10, diffs)
            ratios = diffs[1:] / diffs[:-1]
            best_k_elbow = np.argmax(ratios) + min_clusters + 1 if len(ratios) > 0 else min_clusters
        else:
            best_k_elbow = min_clusters
        
        if len(silhouette_scores) > 0 and max(silhouette_scores) > 0.3:
            return best_k_silhouette
        else:
            return min(best_k_elbow, max_clusters)


def plot_latent_space_2d(reduced_features: np.ndarray,
                          labels: Optional[np.ndarray] = None,
                          y_values: Optional[np.ndarray] = None,
                          title: str = '隐空间可视化',
                          xlabel: str = '维度 1',
                          ylabel: str = '维度 2',
                          method_name: str = '',
                          ax: Optional[plt.Axes] = None,
                          **kwargs) -> plt.Axes:
    """
    绘制2D隐空间散点图
    
    参数:
        reduced_features: 降维后的特征 (n_samples, 2)
        labels: 聚类标签（可选）
        y_values: 目标值（可选，用于颜色编码）
        title: 图表标题
        xlabel: X轴标签
        ylabel: Y轴标签
        method_name: 降维方法名称
        ax: 可选的Axes对象
        **kwargs: 其他绘图参数
    
    返回:
        Axes对象
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    if labels is not None:
        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap('viridis', len(unique_labels))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                reduced_features[mask, 0],
                reduced_features[mask, 1],
                color=cmap(i),
                label=f'聚类 {label}',
                alpha=0.7,
                s=50,
                edgecolors='w',
                **kwargs
            )
        ax.legend()
    elif y_values is not None:
        scatter = ax.scatter(
            reduced_features[:, 0],
            reduced_features[:, 1],
            c=y_values,
            cmap='viridis',
            alpha=0.7,
            s=50,
            edgecolors='w',
            **kwargs
        )
        plt.colorbar(scatter, ax=ax, label='弹性模量 (GPa)')
    else:
        ax.scatter(
            reduced_features[:, 0],
            reduced_features[:, 1],
            alpha=0.7,
            s=50,
            edgecolors='w',
            **kwargs
        )
    
    full_title = title
    if method_name:
        full_title = f"{title} ({method_name})"
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(full_title)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_latent_space_comparison(original_features: np.ndarray,
                                  latent_features: np.ndarray,
                                  y_values: Optional[np.ndarray] = None,
                                  labels: Optional[np.ndarray] = None,
                                  title: str = '原始空间 vs 隐空间对比') -> plt.Figure:
    """
    绘制原始空间和隐空间的对比图
    
    参数:
        original_features: 原始特征
        latent_features: 隐空间特征
        y_values: 目标值
        labels: 聚类标签
        title: 图表标题
    
    返回:
        Figure对象
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    pca_original = PCA(n_components=2, random_state=42)
    reduced_original = pca_original.fit_transform(original_features)
    
    pca_latent = PCA(n_components=2, random_state=42)
    reduced_latent = pca_latent.fit_transform(latent_features)
    
    ax1 = axes[0]
    if y_values is not None:
        scatter1 = ax1.scatter(
            reduced_original[:, 0], reduced_original[:, 1],
            c=y_values, cmap='viridis', alpha=0.7, s=50, edgecolors='w'
        )
        plt.colorbar(scatter1, ax=ax1, label='弹性模量 (GPa)')
    elif labels is not None:
        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap('viridis', len(unique_labels))
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax1.scatter(
                reduced_original[mask, 0], reduced_original[mask, 1],
                color=cmap(i), label=f'聚类 {label}', alpha=0.7, s=50, edgecolors='w'
            )
        ax1.legend()
    else:
        ax1.scatter(reduced_original[:, 0], reduced_original[:, 1], alpha=0.7, s=50, edgecolors='w')
    
    ax1.set_xlabel(f'PCA 1 ({pca_original.explained_variance_ratio_[0]:.1%})')
    ax1.set_ylabel(f'PCA 2 ({pca_original.explained_variance_ratio_[1]:.1%})')
    ax1.set_title('原始特征空间 (PCA降维)')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    if y_values is not None:
        scatter2 = ax2.scatter(
            reduced_latent[:, 0], reduced_latent[:, 1],
            c=y_values, cmap='viridis', alpha=0.7, s=50, edgecolors='w'
        )
        plt.colorbar(scatter2, ax=ax2, label='弹性模量 (GPa)')
    elif labels is not None:
        unique_labels = np.unique(labels)
        cmap = plt.cm.get_cmap('viridis', len(unique_labels))
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax2.scatter(
                reduced_latent[mask, 0], reduced_latent[mask, 1],
                color=cmap(i), label=f'聚类 {label}', alpha=0.7, s=50, edgecolors='w'
            )
        ax2.legend()
    else:
        ax2.scatter(reduced_latent[:, 0], reduced_latent[:, 1], alpha=0.7, s=50, edgecolors='w')
    
    ax2.set_xlabel(f'PCA 1 ({pca_latent.explained_variance_ratio_[0]:.1%})')
    ax2.set_ylabel(f'PCA 2 ({pca_latent.explained_variance_ratio_[1]:.1%})')
    ax2.set_title('神经网络隐空间 (PCA降维)')
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_cluster_analysis(cluster_info: Dict[str, Any],
                           reduced_features: np.ndarray,
                           labels: np.ndarray,
                           y_values: Optional[np.ndarray] = None,
                           title: str = '聚类分析结果') -> plt.Figure:
    """
    绘制聚类分析结果
    
    参数:
        cluster_info: 聚类信息
        reduced_features: 降维后的特征
        labels: 聚类标签
        y_values: 目标值
        title: 图表标题
    
    返回:
        Figure对象
    """
    n_clusters = cluster_info['n_clusters']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1 = axes[0]
    cmap = plt.cm.get_cmap('viridis', n_clusters)
    
    for i in range(n_clusters):
        mask = labels == i
        ax1.scatter(
            reduced_features[mask, 0], reduced_features[mask, 1],
            color=cmap(i), label=f'聚类 {i} (n={cluster_info["cluster_sizes"][i]})',
            alpha=0.7, s=50, edgecolors='w'
        )
    
    centers_2d = None
    if 'cluster_centers' in cluster_info:
        from sklearn.decomposition import PCA
        centers = cluster_info['cluster_centers']
        if centers.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            centers_2d = pca.fit_transform(centers)
        else:
            centers_2d = centers
    
    if centers_2d is not None:
        ax1.scatter(
            centers_2d[:, 0], centers_2d[:, 1],
            marker='x', s=200, linewidths=3, color='red',
            label='聚类中心'
        )
    
    ax1.set_xlabel('维度 1')
    ax1.set_ylabel('维度 2')
    ax1.set_title(f'隐空间聚类分布 (k={n_clusters})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    
    if y_values is not None:
        cluster_values = []
        for i in range(n_clusters):
            mask = labels == i
            cluster_values.append(y_values[mask])
        
        bp = ax2.boxplot(cluster_values, labels=[f'聚类 {i}' for i in range(n_clusters)])
        
        ax2.set_ylabel('弹性模量 (GPa)')
        ax2.set_title('各聚类的弹性模量分布')
        ax2.grid(True, alpha=0.3, axis='y')
    else:
        cluster_sizes = cluster_info['cluster_sizes']
        bars = ax2.bar(range(n_clusters), cluster_sizes, color=cmap(range(n_clusters)))
        
        for bar, size in zip(bars, cluster_sizes):
            ax2.text(
                bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{size}', ha='center', va='bottom'
            )
        
        ax2.set_xlabel('聚类')
        ax2.set_ylabel('样本数量')
        ax2.set_title('各聚类样本数量')
        ax2.set_xticks(range(n_clusters))
        ax2.set_xticklabels([f'聚类 {i}' for i in range(n_clusters)])
        ax2.grid(True, alpha=0.3, axis='y')
    
    metrics_text = (
        f"轮廓系数: {cluster_info['silhouette_score']:.4f}\n"
        f"CH指数: {cluster_info['calinski_harabasz_score']:.2f}"
    )
    fig.text(0.02, 0.02, metrics_text, fontsize=10, 
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def analyze_cluster_properties(original_features: np.ndarray,
                                labels: np.ndarray,
                                feature_names: Optional[List[str]] = None,
                                y_values: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    分析聚类的性质
    
    参数:
        original_features: 原始特征
        labels: 聚类标签
        feature_names: 特征名称
        y_values: 目标值
    
    返回:
        包含聚类性质分析的字典
    """
    n_clusters = len(np.unique(labels))
    n_features = original_features.shape[1]
    
    if feature_names is None:
        feature_names = [f'特征 {i}' for i in range(n_features)]
    
    results = {
        'n_clusters': n_clusters,
        'clusters': {}
    }
    
    overall_mean = np.mean(original_features, axis=0)
    overall_std = np.std(original_features, axis=0)
    
    for i in range(n_clusters):
        mask = labels == i
        cluster_features = original_features[mask]
        
        cluster_result = {
            'size': np.sum(mask),
            'features': {}
        }
        
        for j, name in enumerate(feature_names):
            mean = np.mean(cluster_features[:, j])
            std = np.std(cluster_features[:, j])
            z_score = (mean - overall_mean[j]) / (overall_std[j] + 1e-10)
            
            cluster_result['features'][name] = {
                'mean': mean,
                'std': std,
                'z_score': z_score,
                'is_different': np.abs(z_score) > 1.0
            }
        
        if y_values is not None:
            cluster_y = y_values[mask]
            cluster_result['target'] = {
                'mean': np.mean(cluster_y),
                'std': np.std(cluster_y),
                'min': np.min(cluster_y),
                'max': np.max(cluster_y)
            }
        
        results['clusters'][i] = cluster_result
    
    return results
