"""
验证修改后的功能：
1. 距离计算加入极小值扰动，对角元素单独处理
2. 谱混合核梯度重新实现
3. 降维结果单独存储在字典中
4. 聚类数校验
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=" * 70)
print("验证修改后的功能")
print("=" * 70)

print("\n[1/4] 测试谱混合核梯度（距离计算+对角元素处理）...")
try:
    from gpr_alloy.spectral_mixture_kernel import SpectralMixtureKernel
    
    np.random.seed(42)
    X = np.random.randn(5, 3)
    
    kernel = SpectralMixtureKernel(n_mixtures=2, n_features=3, ard=True)
    
    K = kernel(X)
    print(f"  核矩阵形状: {K.shape}")
    print(f"  核矩阵对角元素: {np.diag(K)}")
    
    grad = kernel.gradient(X)
    print(f"  梯度形状: {grad.shape}")
    
    for i in range(grad.shape[2]):
        grad_slice = grad[:, :, i]
        diag_grad = np.diag(grad_slice)
        print(f"  参数 {i} 对角梯度: {diag_grad}")
    
    print("  OK: 谱混合核梯度计算正常")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2/4] 测试降维结果单独存储...")
try:
    from gpr_alloy.latent_space_visualization import LatentSpaceVisualizer
    
    np.random.seed(42)
    X = np.random.randn(20, 10)
    
    visualizer = LatentSpaceVisualizer(random_state=42)
    
    reduced_pca_1 = visualizer.fit_transform_pca(X, n_components=2)
    reduced_pca_2 = visualizer.fit_transform_pca(X, n_components=2)
    
    print(f"  已存储的降维结果: {visualizer.list_reductions()}")
    
    pca_1 = visualizer.get_reduction('pca')
    pca_2 = visualizer.get_reduction('pca_1')
    
    print(f"  pca 信息: method={pca_1['method']}, n_components={pca_1['n_components']}")
    print(f"  pca_1 信息: method={pca_2['method']}, n_components={pca_2['n_components']}")
    print(f"  pca 总方差解释率: {pca_1['total_variance']:.4f}")
    
    print("  OK: 降维结果单独存储功能正常")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3/4] 测试聚类数校验...")
try:
    from gpr_alloy.latent_space_visualization import LatentSpaceVisualizer
    
    np.random.seed(42)
    X = np.random.randn(10, 5)
    
    visualizer = LatentSpaceVisualizer(random_state=42)
    
    try:
        labels, info = visualizer.cluster_latent_space(X, n_clusters=15, max_clusters=10)
        print("  错误: 应该抛出异常")
        sys.exit(1)
    except ValueError as e:
        print(f"  正确捕获异常: {e}")
    
    try:
        labels, info = visualizer.cluster_latent_space(X, n_clusters=1, max_clusters=10)
        print("  错误: 应该抛出异常")
        sys.exit(1)
    except ValueError as e:
        print(f"  正确捕获异常: {e}")
    
    labels, info = visualizer.cluster_latent_space(X, n_clusters=3, max_clusters=10)
    print(f"  正常聚类: n_clusters={info['n_clusters']}")
    
    labels_2, info_2 = visualizer.cluster_latent_space(X, n_clusters=2, max_clusters=10)
    print(f"  已存储的聚类结果: {visualizer.list_cluster_results()}")
    
    cluster_1 = visualizer.get_cluster_result('cluster')
    cluster_2 = visualizer.get_cluster_result('cluster_1')
    
    print(f"  cluster 信息: n_clusters={cluster_1['n_clusters']}")
    print(f"  cluster_1 信息: n_clusters={cluster_2['n_clusters']}")
    
    print("  OK: 聚类数校验功能正常")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[4/4] 测试完整流程（多种降维+聚类）...")
try:
    from gpr_alloy.latent_space_visualization import LatentSpaceVisualizer
    
    np.random.seed(42)
    n_samples = 30
    X = np.concatenate([
        np.random.randn(n_samples//3, 8) + 0,
        np.random.randn(n_samples//3, 8) + 5,
        np.random.randn(n_samples//3, 8) + 10,
    ])
    
    visualizer = LatentSpaceVisualizer(random_state=42)
    
    pca_2d = visualizer.fit_transform_pca(X, n_components=2)
    pca_3d = visualizer.fit_transform_pca(X, n_components=3)
    
    print(f"  所有降维结果: {visualizer.list_reductions()}")
    
    labels_pca, info_pca = visualizer.cluster_latent_space(
        X, n_clusters=3, name='cluster_pca'
    )
    
    labels_auto, info_auto = visualizer.cluster_latent_space(
        X, max_clusters=5, name='cluster_auto'
    )
    
    print(f"  所有聚类结果: {visualizer.list_cluster_results()}")
    
    for name in visualizer.list_cluster_results():
        result = visualizer.get_cluster_result(name)
        print(f"  {name}: n_clusters={result['n_clusters']}, "
              f"silhouette={result['silhouette_score']:.4f}")
    
    print("  OK: 完整流程测试通过")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 70)
print("所有测试通过！")
print("=" * 70)

print("\n修改总结:")
print("1. 谱混合核梯度:")
print("   - 距离计算加入极小值扰动 (eps=1e-10)")
print("   - 对称矩阵对角元素单独处理")
print("   - 重新实现尺度参数导数，使用 τ_d = X1_d - X2_d")

print("\n2. 降维结果存储:")
print("   - 使用 self.reductions 字典存储所有降维结果")
print("   - 每次降维自动分配唯一名称 (pca, pca_1, pca_2, ...)")
print("   - 支持通过名称获取降维结果 (get_reduction, list_reductions)")

print("\n3. 聚类数校验:")
print("   - 限制最大聚类数不超过样本数减一")
print("   - 在循环前校验范围 (min_clusters=2)")
print("   - 聚类结果也存储在字典中 (cluster_results)")
