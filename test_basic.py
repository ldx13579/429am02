"""
快速测试脚本：验证GPR合金预测系统的基本功能
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def test_data_generation():
    """测试数据生成模块"""
    print("测试数据生成模块...")
    from gpr_alloy.data_generation import generate_alloy_data, AlloyDataset
    
    dataset = generate_alloy_data(n_samples=30, noise=0.05, random_state=42)
    
    assert dataset.X is not None
    assert dataset.y is not None
    assert dataset.X.shape == (30, 7)
    assert dataset.y.shape == (30, 1)
    assert len(dataset.feature_names) == 7
    
    X_scaled, y_scaled = dataset.scale_data()
    assert X_scaled.shape == (30, 7)
    assert y_scaled.shape == (30,)
    
    X_extra, y_extra = dataset.generate_extrapolation_points(n_points=10)
    assert X_extra.shape == (10, 7)
    assert y_extra.shape == (10,)
    
    print("  [OK] 数据生成模块测试通过")
    return dataset


def test_kernels():
    """测试核函数模块"""
    print("测试核函数模块...")
    from gpr_alloy.kernels import RBF, Matern, CompositeKernel, create_kernel
    
    X1 = np.random.randn(10, 5)
    X2 = np.random.randn(8, 5)
    
    rbf = RBF(ard=False)
    K_rbf = rbf(X1, X2)
    assert K_rbf.shape == (10, 8)
    assert np.all(K_rbf >= 0)
    
    grad_rbf = rbf.gradient(X1, X2)
    assert grad_rbf.shape == (10, 8, 2)
    
    rbf_ard = RBF(ard=True, n_features=5)
    K_rbf_ard = rbf_ard(X1, X2)
    assert K_rbf_ard.shape == (10, 8)
    
    importance = rbf_ard.get_importance_scores()
    assert importance.shape == (5,)
    
    matern = Matern(ard=False, nu=1.5)
    K_matern = matern(X1, X2)
    assert K_matern.shape == (10, 8)
    
    matern2 = Matern(ard=False, nu=2.5)
    K_matern2 = matern2(X1, X2)
    assert K_matern2.shape == (10, 8)
    
    rbf_for_comp = RBF(ard=False)
    matern_for_comp = Matern(ard=False, nu=1.5)
    composite = CompositeKernel(rbf_for_comp, matern_for_comp, weight=0.5)
    
    K_comp = composite(X1, X2)
    assert K_comp.shape == (10, 8)
    
    grad_comp = composite.gradient(X1, X2)
    assert grad_comp.shape == (10, 8, 5)
    
    rbf_created = create_kernel('rbf', ard=False)
    matern_created = create_kernel('matern', ard=False)
    comp_created = create_kernel('composite', ard=False, n_features=5)
    
    assert isinstance(rbf_created, RBF)
    assert isinstance(matern_created, Matern)
    assert isinstance(comp_created, CompositeKernel)
    
    print("  [OK] 核函数模块测试通过")


def test_gpr_model():
    """测试高斯过程回归模型"""
    print("测试高斯过程回归模型...")
    from gpr_alloy.gpr_model import GaussianProcessRegressor, train_gpr, predict_gpr
    from gpr_alloy.kernels import RBF
    
    np.random.seed(42)
    X_train = np.random.randn(20, 5)
    y_train = np.sin(X_train[:, 0]) + 0.1 * np.random.randn(20)
    
    kernel = RBF(ard=False)
    model = GaussianProcessRegressor(kernel=kernel, noise_level=1e-4)
    
    model.fit(X_train, y_train, optimize=True, n_restarts=2)
    
    assert model.is_trained
    assert model.L is not None
    assert model.alpha is not None
    
    X_test = np.random.randn(10, 5)
    y_pred, y_std = model.predict(X_test, return_std=True)
    
    assert y_pred.shape == (10,)
    assert y_std.shape == (10,)
    assert np.all(y_std >= 0)
    
    y_mean, y_lower, y_upper = model.predict_interval(X_test, confidence=0.95)
    assert y_mean.shape == (10,)
    assert y_lower.shape == (10,)
    assert y_upper.shape == (10,)
    assert np.all(y_lower <= y_upper)
    
    mll = model.get_marginal_log_likelihood()
    assert isinstance(mll, float)
    
    kernel_ard = RBF(ard=True, n_features=5)
    model_ard = GaussianProcessRegressor(kernel=kernel_ard, noise_level=1e-4)
    model_ard.fit(X_train, y_train, optimize=True, n_restarts=1)
    
    importance = model_ard.get_feature_importance()
    assert importance is not None
    assert importance.shape == (5,)
    
    model_trained = train_gpr(X_train, y_train, kernel_type='rbf', ard=True, n_restarts=1)
    assert isinstance(model_trained, GaussianProcessRegressor)
    
    y_pred2, y_std2 = predict_gpr(model_trained, X_test, return_std=True)
    assert y_pred2.shape == (10,)
    
    print("  [OK] 高斯过程回归模型测试通过")


def test_evaluation():
    """测试模型评估模块"""
    print("测试模型评估模块...")
    from gpr_alloy.evaluation import (
        calculate_metrics, cross_validate, evaluate_model,
        compare_kernels, analyze_extrapolation, generate_comparison_summary
    )
    from gpr_alloy.gpr_model import GaussianProcessRegressor
    from gpr_alloy.kernels import RBF
    
    np.random.seed(42)
    y_true = np.random.randn(50)
    y_pred = y_true + 0.1 * np.random.randn(50)
    y_std = 0.1 * np.ones(50)
    
    metrics = calculate_metrics(y_true, y_pred, y_std)
    assert 'mse' in metrics
    assert 'rmse' in metrics
    assert 'mae' in metrics
    assert 'r2' in metrics
    assert 'coverage_95' in metrics
    assert 'avg_ci_width_95' in metrics
    assert 'nll' in metrics
    
    X = np.random.randn(30, 5)
    y = np.sin(X[:, 0]) + 0.1 * np.random.randn(30)
    
    def create_model():
        return GaussianProcessRegressor(kernel=RBF(ard=False), noise_level=1e-4)
    
    cv_metrics, cv_models = cross_validate(create_model, X, y, n_splits=3, random_state=42)
    assert len(cv_metrics) == 3
    assert len(cv_models) == 3
    
    X_train, X_test = X[:20], X[20:]
    y_train, y_test = y[:20], y[20:]
    
    model = create_model()
    model.fit(X_train, y_train, optimize=True)
    
    eval_result = evaluate_model(model, X_test, y_test)
    assert 'interpolation' in eval_result
    assert 'marginal_log_likelihood' in eval_result
    
    print("  [OK] 模型评估模块测试通过")


def test_density_analysis():
    """测试密度分析模块"""
    print("测试密度分析模块...")
    from gpr_alloy.density_analysis import (
        calculate_sample_density, calculate_distance_to_nearest_train,
        analyze_ci_density_correlation, analyze_prediction_uncertainty_quality,
        identify_high_uncertainty_regions
    )
    
    np.random.seed(42)
    X_train = np.random.randn(30, 5)
    X_test = np.random.randn(15, 5)
    
    train_densities, test_densities = calculate_sample_density(
        X_train, X_test, method='kde'
    )
    assert train_densities.shape == (30,)
    assert test_densities.shape == (15,)
    assert np.all(train_densities > 0)
    assert np.all(test_densities > 0)
    
    train_densities2, test_densities2 = calculate_sample_density(
        X_train, X_test, method='knn', n_neighbors=5
    )
    assert train_densities2.shape == (30,)
    assert test_densities2.shape == (15,)
    
    distances = calculate_distance_to_nearest_train(X_train, X_test)
    assert distances.shape == (15,)
    assert np.all(distances >= 0)
    
    ci_widths = 0.1 + 0.05 * np.random.randn(15)
    ci_widths = np.abs(ci_widths)
    
    y_true = np.random.randn(15)
    y_pred = y_true + 0.05 * np.random.randn(15)
    
    ci_analysis = analyze_ci_density_correlation(
        X_train, X_test, ci_widths, y_true, y_pred
    )
    assert 'density_analyses' in ci_analysis
    assert 'kde' in ci_analysis['density_analyses']
    assert 'knn' in ci_analysis['density_analyses']
    
    print("  [OK] 密度分析模块测试通过")


def test_visualization():
    """测试可视化模块"""
    print("测试可视化模块...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    from gpr_alloy.visualization import (
        plot_prediction_ci, plot_prediction_vs_actual,
        plot_density_ci_relation, plot_uncertainty_calibration
    )
    
    np.random.seed(42)
    y_true = np.random.randn(30)
    y_pred = y_true + 0.1 * np.random.randn(30)
    y_std = 0.1 * np.ones(30)
    
    fig1, ax1 = plt.subplots()
    plot_prediction_ci(y_true, y_pred, y_std, ax=ax1)
    plt.close(fig1)
    
    fig2, ax2 = plt.subplots()
    plot_prediction_vs_actual(y_true, y_pred, y_std, ax=ax2)
    plt.close(fig2)
    
    densities = np.random.rand(30)
    distances = np.random.rand(30)
    
    fig3 = plot_density_ci_relation(2 * 1.96 * y_std, densities, distances)
    plt.close(fig3)
    
    fig4 = plot_uncertainty_calibration(y_true, y_pred, y_std)
    plt.close(fig4)
    
    print("  [OK] 可视化模块测试通过")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("GPR合金预测系统 - 基本功能测试")
    print("=" * 60)
    print()
    
    try:
        test_data_generation()
        test_kernels()
        test_gpr_model()
        test_evaluation()
        test_density_analysis()
        test_visualization()
        
        print()
        print("=" * 60)
        print("所有测试通过！ [OK]")
        print("=" * 60)
        print()
        print("系统已准备就绪。您可以运行 demo.py 查看完整演示。")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
