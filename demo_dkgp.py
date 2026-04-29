"""
深度核高斯过程（Deep Kernel GP）演示脚本
展示神经网络特征提取 + 谱混合核 + 贝叶斯优化
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def test_neural_network_feature_extractor():
    """测试神经网络特征提取器"""
    print("\n" + "=" * 60)
    print("测试1: 神经网络特征提取器")
    print("=" * 60)
    
    from gpr_alloy.neural_network import (
        NeuralNetworkFeatureExtractor,
        create_feature_extractor,
        get_architecture_search_space
    )
    
    input_dim = 7
    nn = create_feature_extractor(
        input_dim=input_dim,
        architecture='default',
        latent_dim=14,
        activation='relu',
        batch_norm=True
    )
    
    print(f"\n网络配置:")
    print(f"  输入维度: {nn.input_dim}")
    print(f"  隐藏层: {nn.hidden_dims}")
    print(f"  隐空间维度: {nn.latent_dim}")
    print(f"  激活函数: {nn.activation_name}")
    print(f"  参数总数: {nn.get_param_count()}")
    
    X = np.random.randn(10, input_dim)
    Z = nn(X)
    
    print(f"\n特征变换测试:")
    print(f"  输入形状: {X.shape}")
    print(f"  输出形状: {Z.shape}")
    
    search_space = get_architecture_search_space()
    print(f"\n架构搜索空间: {list(search_space.keys())}")
    
    print("\n  [OK] 神经网络特征提取器测试通过")


def test_spectral_mixture_kernel():
    """测试谱混合核"""
    print("\n" + "=" * 60)
    print("测试2: 谱混合核（Spectral Mixture Kernel）")
    print("=" * 60)
    
    from gpr_alloy.spectral_mixture_kernel import (
        SpectralMixtureKernel,
        create_spectral_mixture_kernel,
        get_spectral_mixture_search_space
    )
    from gpr_alloy.kernels import RBF
    
    n_features = 5
    n_mixtures = 3
    
    sm_kernel = create_spectral_mixture_kernel(
        n_mixtures=n_mixtures,
        n_features=n_features,
        ard=True
    )
    
    print(f"\n谱混合核配置:")
    print(f"  混合分量数量: {sm_kernel.n_mixtures}")
    print(f"  特征维度: {sm_kernel.n_features}")
    print(f"  ARD启用: {sm_kernel.ard}")
    print(f"  参数数量: {sm_kernel.n_params()}")
    
    X1 = np.random.randn(8, n_features)
    X2 = np.random.randn(6, n_features)
    
    K_sm = sm_kernel(X1, X2)
    print(f"\n核矩阵形状: {K_sm.shape}")
    print(f"核矩阵范围: [{K_sm.min():.4f}, {K_sm.max():.4f}]")
    
    grad = sm_kernel.gradient(X1, X2)
    print(f"梯度张量形状: {grad.shape}")
    
    rbf_kernel = RBF(ard=False)
    K_rbf = rbf_kernel(X1, X2)
    
    print(f"\nRBF核矩阵范围: [{K_rbf.min():.4f}, {K_rbf.max():.4f}]")
    
    search_space = get_spectral_mixture_search_space()
    print(f"\n谱混合核搜索空间: {search_space}")
    
    print("\n  [OK] 谱混合核测试通过")


def test_deep_kernel_gp():
    """测试深度核高斯过程"""
    print("\n" + "=" * 60)
    print("测试3: 深度核高斯过程（Deep Kernel GP）")
    print("=" * 60)
    
    from gpr_alloy.data_generation import generate_alloy_data
    from gpr_alloy.deep_kernel_gp import create_deep_kernel_gp
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_squared_error
    
    np.random.seed(42)
    
    print("\n生成合金数据...")
    dataset = generate_alloy_data(n_samples=50, noise=0.05, random_state=42)
    X = dataset.X
    y = dataset.y.flatten()
    feature_names = dataset.feature_names
    
    X_scaled = dataset.scaler_X.fit_transform(X)
    y_scaled = dataset.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.3, random_state=42
    )
    
    print(f"  训练集大小: {X_train.shape[0]}")
    print(f"  测试集大小: {X_test.shape[0]}")
    
    print("\n创建并训练深度核高斯过程...")
    dkgp = create_deep_kernel_gp(
        input_dim=X_train.shape[1],
        architecture='small',
        latent_dim=X_train.shape[1] * 2,
        kernel_type='spectral_mixture',
        n_mixtures=3,
        random_state=42
    )
    
    print(f"\nDKGP配置:")
    print(f"  神经网络架构: small")
    print(f"  隐空间维度: {dkgp.feature_extractor.latent_dim}")
    print(f"  核函数类型: 谱混合核")
    print(f"  混合分量: 3")
    
    dkgp.fit(
        X_train, y_train,
        optimize=True,
        n_iterations=3,
        gpr_optimize_restarts=2,
        verbose=True
    )
    
    print("\n评估模型性能...")
    y_pred_train, y_std_train = dkgp.predict(X_train, return_std=True)
    y_pred_test, y_std_test = dkgp.predict(X_test, return_std=True)
    
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    
    print(f"\n训练集性能:")
    print(f"  R²: {train_r2:.4f}")
    print(f"  RMSE: {train_rmse:.4f}")
    
    print(f"\n测试集性能:")
    print(f"  R²: {test_r2:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    
    print("\n测试新预测接口:")
    y_mean = dkgp.predict_mean(X_test)
    print(f"  predict_mean 形状: {y_mean.shape}")
    
    y_mean2, y_std2 = dkgp.predict_mean_std(X_test)
    print(f"  predict_mean_std 形状: {y_mean2.shape}, {y_std2.shape}")
    
    y_mean3, y_cov = dkgp.predict_mean_cov(X_test)
    print(f"  predict_mean_cov 形状: {y_mean3.shape}, {y_cov.shape}")
    
    print("\n测试外推检测:")
    X_extra = np.random.randn(5, X_train.shape[1]) * 5
    y_pred_extra = dkgp.predict_mean(X_extra)
    print(f"  外推预测完成")
    
    print("\n  [OK] 深度核高斯过程测试通过")
    return dkgp, X_train, y_train, X_test, y_test, dataset


def test_latent_space_visualization(dkgp, X_train, y_train, dataset):
    """测试隐空间可视化"""
    print("\n" + "=" * 60)
    print("测试4: 隐空间可视化与聚类分析")
    print("=" * 60)
    
    from gpr_alloy.latent_space_visualization import (
        LatentSpaceVisualizer,
        plot_latent_space_2d,
        plot_latent_space_comparison,
        plot_cluster_analysis,
        analyze_cluster_properties
    )
    
    print("\n提取隐空间特征...")
    Z_train = dkgp.get_latent_features(X_train)
    print(f"  原始特征形状: {X_train.shape}")
    print(f"  隐空间特征形状: {Z_train.shape}")
    
    print("\n降维可视化...")
    visualizer = LatentSpaceVisualizer(random_state=42)
    
    Z_pca = visualizer.fit_transform_pca(Z_train, n_components=2)
    print(f"  PCA降维后形状: {Z_pca.shape}")
    print(f"  PCA解释方差比: {visualizer.additional_info['pca_explained_variance']}")
    
    print("\n聚类分析...")
    labels, cluster_info = visualizer.cluster_latent_space(
        Z_train, n_clusters=None, max_clusters=6
    )
    print(f"  自动确定的聚类数: {cluster_info['n_clusters']}")
    print(f"  轮廓系数: {cluster_info['silhouette_score']:.4f}")
    print(f"  CH指数: {cluster_info['calinski_harabasz_score']:.2f}")
    print(f"  各聚类大小: {cluster_info['cluster_sizes']}")
    
    print("\n分析聚类性质...")
    cluster_properties = analyze_cluster_properties(
        X_train, labels,
        feature_names=dataset.feature_names,
        y_values=y_train
    )
    
    for cluster_id, props in cluster_properties['clusters'].items():
        print(f"\n  聚类 {cluster_id}:")
        print(f"    大小: {props['size']}")
        if 'target' in props:
            print(f"    弹性模量均值: {props['target']['mean']:.4f}")
        
        diff_features = [name for name, info in props['features'].items() if info['is_different']]
        if diff_features:
            print(f"    显著不同的特征: {diff_features[:3]}")
    
    output_dir = os.path.join(os.path.dirname(__file__), 'outputs_dkgp')
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n生成可视化图表...")
    
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    plot_latent_space_2d(
        Z_pca, labels=labels, y_values=y_train,
        title='隐空间聚类分布',
        method_name='PCA',
        ax=ax1
    )
    fig1.savefig(os.path.join(output_dir, 'latent_space_clusters.png'), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    fig2 = plot_latent_space_comparison(
        X_train, Z_train,
        y_values=y_train,
        title='原始空间 vs 隐空间对比'
    )
    fig2.savefig(os.path.join(output_dir, 'space_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    fig3 = plot_cluster_analysis(
        cluster_info, Z_pca, labels,
        y_values=y_train,
        title='聚类分析结果'
    )
    fig3.savefig(os.path.join(output_dir, 'cluster_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    print(f"  图表已保存到: {output_dir}")
    
    print("\n  [OK] 隐空间可视化测试通过")


def test_comparison_experiment():
    """测试对比实验框架"""
    print("\n" + "=" * 60)
    print("测试5: DKGP vs 标准GPR 对比实验")
    print("=" * 60)
    
    from gpr_alloy.data_generation import generate_alloy_data
    from gpr_alloy.comparison_experiments import (
        run_comparison_experiment,
        analyze_confidence_interval_reliability
    )
    from sklearn.model_selection import train_test_split
    
    np.random.seed(42)
    
    print("\n生成实验数据...")
    dataset = generate_alloy_data(n_samples=60, noise=0.05, random_state=42)
    X = dataset.X
    y = dataset.y.flatten()
    
    X_scaled = dataset.scaler_X.fit_transform(X)
    y_scaled = dataset.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    X_extra, y_extra = dataset.generate_extrapolation_points(n_points=15)
    X_extra_scaled = dataset.scaler_X.transform(X_extra)
    y_extra_scaled = dataset.scaler_y.transform(y_extra.reshape(-1, 1)).flatten()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.25, random_state=42
    )
    
    print(f"  训练集大小: {X_train.shape[0]}")
    print(f"  测试集大小: {X_test.shape[0]}")
    print(f"  外延测试集大小: {X_extra_scaled.shape[0]}")
    
    print("\n运行对比实验（快速模式，n_runs=1）...")
    results = run_comparison_experiment(
        X_train, y_train,
        X_test, y_test,
        X_extra=X_extra_scaled,
        y_extra=y_extra_scaled,
        n_runs=1,
        random_state=42
    )
    
    summary = results.get('summary', {})
    
    print("\n" + "=" * 60)
    print("实验结果总结")
    print("=" * 60)
    
    if 'dkgp' in summary and 'gpr' in summary:
        print("\n内插性能对比:")
        print(f"  {'模型':<10} {'R²':<12} {'RMSE':<12} {'95%覆盖率':<12}")
        
        for model_type in ['dkgp', 'gpr']:
            interp = summary[model_type].get('interpolation', {})
            r2 = interp.get('r2_mean', np.nan)
            rmse = interp.get('rmse_mean', np.nan)
            coverage = interp.get('coverage_95_mean', np.nan)
            print(f"  {model_type.upper():<10} {r2:<12.4f} {rmse:<12.4f} {coverage:<12.2%}")
        
        print("\n外延性能对比:")
        print(f"  {'模型':<10} {'R²':<12} {'RMSE':<12} {'95%覆盖率':<12}")
        
        for model_type in ['dkgp', 'gpr']:
            extra = summary[model_type].get('extrapolation', {})
            r2 = extra.get('r2_mean', np.nan)
            rmse = extra.get('rmse_mean', np.nan)
            coverage = extra.get('coverage_95_mean', np.nan)
            print(f"  {model_type.upper():<10} {r2:<12.4f} {rmse:<12.4f} {coverage:<12.2%}")
    
    if len(results['dkgp']['final_models']) > 0 and len(results['gpr']['final_models']) > 0:
        print("\n分析置信区间可靠性...")
        dkgp_model = results['dkgp']['final_models'][0]
        gpr_model = results['gpr']['final_models'][0]
        
        ci_analysis = analyze_confidence_interval_reliability(
            {'dkgp': dkgp_model, 'gpr': gpr_model},
            X_test, y_test,
            X_extra=X_extra_scaled,
            y_extra=y_extra_scaled
        )
        
        print("\n置信区间校准分析（内插）:")
        for model_name, analysis in ci_analysis.items():
            interp_cov = analysis.get('interpolation_coverage', {})
            print(f"\n  {model_name.upper()}:")
            for conf_level, cov_info in interp_cov.items():
                print(f"    {int(conf_level*100)}% 置信区间: 期望={cov_info['expected']:.0%}, "
                      f"实际={cov_info['actual']:.2%}, 误差={cov_info['error']:.2%}")
    
    print("\n  [OK] 对比实验测试通过")


def test_bayesian_optimization_basic():
    """测试贝叶斯优化基础功能"""
    print("\n" + "=" * 60)
    print("测试6: 贝叶斯优化基础功能")
    print("=" * 60)
    
    from gpr_alloy.bayesian_optimization import (
        HyperparameterSearchSpace,
        BayesianOptimizer,
        ExpectedImprovement,
        UpperConfidenceBound,
        get_default_dkgp_search_space
    )
    
    print("\n定义一个简单的目标函数...")
    
    def objective_function(params):
        """简单的目标函数：最大化 -(x-3)^2 - (y-2)^2"""
        x = params.get('x', 0)
        y = params.get('y', 0)
        
        value = -(x - 3) ** 2 - (y - 2) ** 2
        
        print(f"    测试参数: x={x:.2f}, y={y:.2f} -> 值={value:.4f}")
        return value
    
    search_space = {
        'x': HyperparameterSearchSpace(
            name='x',
            param_type='float',
            low=-10.0,
            high=10.0
        ),
        'y': HyperparameterSearchSpace(
            name='y',
            param_type='float',
            low=-10.0,
            high=10.0
        )
    }
    
    print("\n初始化贝叶斯优化器...")
    optimizer = BayesianOptimizer(
        search_space=search_space,
        objective_function=objective_function,
        acquisition='ei',
        n_initial_samples=3,
        max_iterations=5,
        random_state=42
    )
    
    print("\n运行贝叶斯优化...")
    best_params, best_value = optimizer.optimize(verbose=True)
    
    print(f"\n最优参数: {best_params}")
    print(f"最优值: {best_value:.4f}")
    print(f"理论最优: x=3, y=2, 值=0")
    
    print(f"\n优化历史记录数: {len(optimizer.history)}")
    
    print("\n测试DKGP搜索空间...")
    dkgp_space = get_default_dkgp_search_space(input_dim=7)
    print(f"  DKGP搜索空间参数: {list(dkgp_space.keys())}")
    
    print("\n  [OK] 贝叶斯优化基础功能测试通过")


def main():
    """运行所有演示测试"""
    print("=" * 60)
    print("深度核高斯过程（Deep Kernel GP）系统演示")
    print("=" * 60)
    print(f"\n当前时间: {np.datetime64('now')}")
    print(f"NumPy版本: {np.__version__}")
    
    try:
        test_neural_network_feature_extractor()
        
        test_spectral_mixture_kernel()
        
        dkgp, X_train, y_train, X_test, y_test, dataset = test_deep_kernel_gp()
        
        test_latent_space_visualization(dkgp, X_train, y_train, dataset)
        
        test_comparison_experiment()
        
        test_bayesian_optimization_basic()
        
        print("\n" + "=" * 60)
        print("所有演示测试通过！")
        print("=" * 60)
        print("\n系统功能总结:")
        print("  1. 神经网络特征提取器 - 将原始特征映射到高维隐空间")
        print("  2. 谱混合核 - 捕捉复杂函数关系，突破传统核函数表达能力上限")
        print("  3. 深度核高斯过程 - 组合神经网络和GPR的端到端模型")
        print("  4. 贝叶斯优化 - 自动搜索神经网络结构和核参数")
        print("  5. 对比实验框架 - 与标准GPR对比小样本外推性能")
        print("  6. 隐空间可视化 - 分析合金聚类结构")
        
    except Exception as e:
        print(f"\n演示失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
