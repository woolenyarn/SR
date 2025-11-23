"""
GNN-GAN Fluid Super-Resolution Project
=====================================

A deep learning framework for super-resolution reconstruction of 3D aircraft surface flow fields
using Graph Neural Networks (GNN) and Generative Adversarial Networks (GAN).

This package provides:
- Data processing for PLT files and graph construction
- Hybrid GNN-GAN models for super-resolution
- Physics-informed training and evaluation
- Comprehensive visualization and analysis tools

Author: Research Team
License: MIT
"""

__version__ = "0.1.0"
__author__ = "Research Team"

# Core data structures and utilities
from .data import GraphBuilder, FluidGraphData, TrainingBatch, PLTDataParser, MultiScaleDownsampler
from .utils import (
    setup_logging, 
    load_config, 
    get_default_config,
    create_experiment_dir
)

# Models will be available after tasks 4-5
# from .models import HybridGenerator, MultiScaleDiscriminator

# Training framework will be available after task 6
# from .training import TrainingConfig, CompositeLoss, GNNGANTrainer

# Evaluation tools will be available after task 7
# from .evaluation import EvaluationMetrics, InferenceService

__all__ = [
    # Core data structures
    "GraphBuilder", 
    "FluidGraphData",
    "TrainingBatch",
    "PLTDataParser",
    "MultiScaleDownsampler",
    
    # Utility functions
    "setup_logging",
    "load_config",
    "get_default_config", 
    "create_experiment_dir",
    
    # Models (available after tasks 4-5)
    # "HybridGenerator",
    # "MultiScaleDiscriminator",
    
    # Training (available after task 6)
    # "TrainingConfig",
    # "CompositeLoss", 
    # "GNNGANTrainer",
    
    # Evaluation (available after task 7)
    # "EvaluationMetrics",
    # "InferenceService",
]