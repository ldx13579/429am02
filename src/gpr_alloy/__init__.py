"""
基于高斯过程回归的合金材料弹性模量预测系统
"""

__version__ = "0.2.0"
__author__ = "Materials Informatics Team"

from .data_generation import AlloyDataset, generate_alloy_data
from .kernels import RBF, Matern, CompositeKernel, create_kernel
from .gpr_model import GaussianProcessRegressor, train_gpr, predict_gpr
from .evaluation import evaluate_model, compare_kernels, analyze_extrapolation
from .density_analysis import calculate_sample_density, analyze_ci_density_correlation
from .visualization import plot_prediction_ci, plot_kernel_comparison, plot_density_ci_relation

from .neural_network import (
    NeuralNetworkFeatureExtractor,
    create_feature_extractor,
    get_architecture_search_space,
)
from .spectral_mixture_kernel import (
    SpectralMixtureKernel,
    SpectralMixtureRBFKernel,
    create_spectral_mixture_kernel,
    get_spectral_mixture_search_space,
)
from .deep_kernel_gp import (
    DeepKernelGaussianProcess,
    create_deep_kernel_gp,
)
from .bayesian_optimization import (
    HyperparameterSearchSpace,
    AcquisitionFunction,
    ExpectedImprovement,
    UpperConfidenceBound,
    ProbabilityOfImprovement,
    BayesianOptimizer,
    get_default_dkgp_search_space,
    create_objective_function,
)
from .comparison_experiments import (
    run_comparison_experiment,
    run_small_sample_experiment,
    analyze_confidence_interval_reliability,
)
from .latent_space_visualization import (
    LatentSpaceVisualizer,
    plot_latent_space_2d,
    plot_latent_space_comparison,
    plot_cluster_analysis,
    analyze_cluster_properties,
)
