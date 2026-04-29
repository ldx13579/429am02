"""
基于高斯过程回归的合金材料弹性模量预测系统
"""

__version__ = "0.1.0"
__author__ = "Materials Informatics Team"

from .data_generation import AlloyDataset, generate_alloy_data
from .kernels import RBF, Matern, CompositeKernel, create_kernel
from .gpr_model import GaussianProcessRegressor, train_gpr, predict_gpr
from .evaluation import evaluate_model, compare_kernels, analyze_extrapolation
from .density_analysis import calculate_sample_density, analyze_ci_density_correlation
from .visualization import plot_prediction_ci, plot_kernel_comparison, plot_density_ci_relation
