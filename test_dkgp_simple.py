"""
简单测试脚本：验证DKGP系统基本功能
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def main():
    print("=" * 60)
    print("深度核高斯过程系统 - 基本功能测试")
    print("=" * 60)
    
    print("\n[1/5] 测试神经网络特征提取器...")
    try:
        from gpr_alloy.neural_network import NeuralNetworkFeatureExtractor, create_feature_extractor
        
        input_dim = 7
        nn = create_feature_extractor(
            input_dim=input_dim,
            architecture='small',
            latent_dim=14
        )
        
        X = np.random.randn(10, input_dim)
        Z = nn(X)
        
        assert Z.shape == (10, 14), f"期望形状 (10, 14), 实际 {Z.shape}"
        print(f"  OK: 输入 {X.shape} -> 输出 {Z.shape}")
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[2/5] 测试谱混合核...")
    try:
        from gpr_alloy.spectral_mixture_kernel import SpectralMixtureKernel, create_spectral_mixture_kernel
        
        sm_kernel = create_spectral_mixture_kernel(
            n_mixtures=3,
            n_features=5,
            ard=True
        )
        
        X1 = np.random.randn(8, 5)
        X2 = np.random.randn(6, 5)
        
        K = sm_kernel(X1, X2)
        assert K.shape == (8, 6), f"期望形状 (8, 6), 实际 {K.shape}"
        
        print(f"  OK: 核矩阵形状 {K.shape}")
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[3/5] 测试数据生成和标准GPR...")
    try:
        from gpr_alloy.data_generation import generate_alloy_data
        from gpr_alloy.gpr_model import train_gpr
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score
        
        np.random.seed(42)
        dataset = generate_alloy_data(n_samples=40, noise=0.05, random_state=42)
        X_scaled, y_scaled = dataset.scale_data()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.3, random_state=42
        )
        
        gpr = train_gpr(
            X_train, y_train,
            kernel_type='rbf',
            ard=True,
            n_restarts=2,
            random_state=42
        )
        
        y_pred, y_std = gpr.predict(X_test, return_std=True)
        
        r2 = r2_score(y_test, y_pred)
        print(f"  OK: 标准GPR R² = {r2:.4f}")
        
        y_mean = gpr.predict_mean(X_test)
        y_mean2, y_std2 = gpr.predict_mean_std(X_test)
        
        assert np.allclose(y_mean, y_pred), "predict_mean 结果不一致"
        assert np.allclose(y_mean2, y_pred), "predict_mean_std 结果不一致"
        print(f"  OK: 新预测接口正常工作")
        
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[4/5] 测试贝叶斯优化器...")
    try:
        from gpr_alloy.bayesian_optimization import (
            HyperparameterSearchSpace,
            BayesianOptimizer
        )
        
        def simple_objective(params):
            x = params.get('x', 0)
            y = params.get('y', 0)
            return -(x - 3) ** 2 - (y - 2) ** 2
        
        search_space = {
            'x': HyperparameterSearchSpace('x', 'float', low=-5, high=5),
            'y': HyperparameterSearchSpace('y', 'float', low=-5, high=5)
        }
        
        optimizer = BayesianOptimizer(
            search_space=search_space,
            objective_function=simple_objective,
            n_initial_samples=2,
            max_iterations=3,
            random_state=42
        )
        
        best_params, best_value = optimizer.optimize(verbose=False)
        
        print(f"  找到最优参数: x={best_params.get('x', 0):.2f}, y={best_params.get('y', 0):.2f}")
        print(f"  最优值: {best_value:.4f} (理论最优: 0)")
        print(f"  OK: 贝叶斯优化器正常工作")
        
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n[5/5] 测试深度核高斯过程...")
    try:
        from gpr_alloy.data_generation import generate_alloy_data
        from gpr_alloy.deep_kernel_gp import create_deep_kernel_gp
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score
        
        np.random.seed(42)
        dataset = generate_alloy_data(n_samples=35, noise=0.05, random_state=42)
        X_scaled, y_scaled = dataset.scale_data()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.3, random_state=42
        )
        
        print(f"  训练集: {X_train.shape[0]}, 测试集: {X_test.shape[0]}")
        
        dkgp = create_deep_kernel_gp(
            input_dim=X_train.shape[1],
            architecture='small',
            latent_dim=X_train.shape[1] * 2,
            kernel_type='spectral_mixture',
            n_mixtures=2,
            random_state=42
        )
        
        print("  训练DKGP...")
        dkgp.fit(
            X_train, y_train,
            optimize=True,
            n_iterations=2,
            gpr_optimize_restarts=1,
            verbose=False
        )
        
        y_pred = dkgp.predict_mean(X_test)
        
        r2 = r2_score(y_test, y_pred)
        print(f"  OK: DKGP R² = {r2:.4f}")
        
        Z_train = dkgp.get_latent_features(X_train)
        print(f"  OK: 隐空间特征形状: {Z_train.shape}")
        
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)
    print("\n系统模块总结:")
    print("  - neural_network.py: 神经网络特征提取器")
    print("  - spectral_mixture_kernel.py: 谱混合核")
    print("  - deep_kernel_gp.py: 深度核高斯过程模型")
    print("  - bayesian_optimization.py: 贝叶斯优化器")
    print("  - comparison_experiments.py: 对比实验框架")
    print("  - latent_space_visualization.py: 隐空间可视化")


if __name__ == '__main__':
    main()
