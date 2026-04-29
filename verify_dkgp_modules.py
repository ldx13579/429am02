"""
验证所有DKGP模块能否正常导入
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=" * 60)
print("验证DKGP模块导入")
print("=" * 60)

print("\n[1] 测试神经网络模块...")
try:
    from gpr_alloy.neural_network import (
        NeuralNetworkFeatureExtractor,
        create_feature_extractor,
        get_architecture_search_space
    )
    print("  OK: 神经网络模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2] 测试谱混合核模块...")
try:
    from gpr_alloy.spectral_mixture_kernel import (
        SpectralMixtureKernel,
        create_spectral_mixture_kernel,
    )
    print("  OK: 谱混合核模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3] 测试深度核GPR模块...")
try:
    from gpr_alloy.deep_kernel_gp import (
        DeepKernelGaussianProcess,
        create_deep_kernel_gp,
    )
    print("  OK: 深度核GPR模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[4] 测试贝叶斯优化模块...")
try:
    from gpr_alloy.bayesian_optimization import (
        HyperparameterSearchSpace,
        BayesianOptimizer,
        ExpectedImprovement,
    )
    print("  OK: 贝叶斯优化模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[5] 测试对比实验模块...")
try:
    from gpr_alloy.comparison_experiments import (
        run_comparison_experiment,
        run_small_sample_experiment,
    )
    print("  OK: 对比实验模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[6] 测试隐空间可视化模块...")
try:
    from gpr_alloy.latent_space_visualization import (
        LatentSpaceVisualizer,
        plot_latent_space_2d,
        plot_cluster_analysis,
    )
    print("  OK: 隐空间可视化模块导入成功")
except Exception as e:
    print(f"  失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("所有DKGP模块验证成功！")
print("=" * 60)

print("\n新增模块列表:")
print("  - neural_network.py: 神经网络特征提取器")
print("  - spectral_mixture_kernel.py: 谱混合核")
print("  - deep_kernel_gp.py: 深度核高斯过程")
print("  - bayesian_optimization.py: 贝叶斯优化器")
print("  - comparison_experiments.py: 对比实验框架")
print("  - latent_space_visualization.py: 隐空间可视化")

print("\n核心功能:")
print("  1. 神经网络特征提取 - 将原始特征映射到高维隐空间")
print("  2. 谱混合核 - 捕捉复杂函数关系")
print("  3. 深度核GPR - 端到端训练神经网络和GPR")
print("  4. 贝叶斯优化 - 自动搜索网络结构和核参数")
print("  5. 对比实验 - 与标准GPR对比外推性能")
print("  6. 隐空间可视化 - 分析合金聚类结构")
