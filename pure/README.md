# GNN-GAN Fluid Super-Resolution

A deep learning framework for super-resolution reconstruction of 3D aircraft surface flow fields using Graph Neural Networks (GNN) and Generative Adversarial Networks (GAN).

## Overview

This project implements a novel approach to enhance the resolution of computational fluid dynamics (CFD) simulations by combining:

- **Graph Neural Networks (GNN)** for spatial and spectral domain processing
- **Generative Adversarial Networks (GAN)** for high-quality reconstruction
- **Multi-scale discriminators** for comprehensive quality assessment
- **Physics-informed constraints** for fluid dynamics consistency

## Features

- 🔬 **PLT File Support**: Direct parsing of Tecplot format CFD data
- 🕸️ **Graph Construction**: Automatic mesh-to-graph conversion with spectral analysis
- 📊 **Multi-scale Downsampling**: Topological, geometric, and spectral downsampling methods
- 🧠 **Hybrid Generator**: Combined spatial and spectral domain super-resolution
- 🎯 **Multi-scale Discriminator**: Patch-based, spectral, and physics-aware discrimination
- ⚡ **Physics Constraints**: Divergence, vorticity, and NSE residual enforcement
- 📈 **Comprehensive Evaluation**: Quantitative metrics and flow field visualization

## Project Structure

```
├── src/                          # Source code
│   ├── data/                     # Data processing modules
│   │   ├── parser.py            # PLT file parsing
│   │   ├── graph_builder.py     # Graph construction
│   │   ├── downsampler.py       # Multi-scale downsampling
│   │   └── structures.py        # Core data structures
│   ├── models/                   # Neural network models
│   │   ├── generator.py         # Hybrid generator network
│   │   ├── discriminator.py     # Multi-scale discriminator
│   │   └── layers.py            # Custom GNN layers
│   ├── training/                 # Training framework
│   │   ├── trainer.py           # GAN training loop
│   │   ├── losses.py            # Composite loss functions
│   │   └── config.py            # Training configuration
│   ├── evaluation/               # Evaluation and inference
│   │   ├── metrics.py           # Evaluation metrics
│   │   ├── visualizer.py        # Flow field visualization
│   │   └── inference.py         # Model inference
│   └── utils/                    # Utility functions
│       ├── config.py            # Configuration management
│       ├── logging.py           # Logging setup
│       ├── math_utils.py        # Mathematical operations
│       └── io_utils.py          # File I/O utilities
├── config/                       # Configuration files
│   └── default.yaml             # Default configuration
├── data1/                        # Sample data directory
├── experiments/                  # Experiment outputs
├── main.py                      # Main entry point
├── test_setup.py               # Setup verification script
└── requirements.txt            # Python dependencies
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd gnn-gan-fluid-superresolution
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python test_setup.py
   ```

## Quick Start

### 1. Data Preprocessing
```bash
python main.py preprocess --data-dir data1 --config config/default.yaml
```

### 2. Model Training
```bash
python main.py train --experiment-name my_experiment --config config/default.yaml
```

### 3. Model Evaluation
```bash
python main.py eval --checkpoint experiments/my_experiment/checkpoints/best_model.pth
```

### 4. Inference
```bash
python main.py infer --checkpoint experiments/my_experiment/checkpoints/best_model.pth --data-dir test_data
```

## Configuration

The system uses YAML configuration files. Key sections include:

- **data**: Data paths, graph construction, and downsampling parameters
- **model**: Generator and discriminator architecture settings
- **training**: Optimization, loss weights, and training schedule
- **evaluation**: Metrics and visualization options
- **system**: Device, logging, and reproducibility settings

Example configuration:
```yaml
model:
  generator:
    hidden_dim: 256
    num_layers: 6
    spatial:
      conv_type: "GraphSAGE"
    spectral:
      num_eigenvectors: 64

training:
  batch_size: 8
  generator_lr: 1.0e-4
  loss_weights:
    gan: 0.01
    physics: 1.0
    spectral: 0.1
```

## Data Format

The system supports PLT (Tecplot) format files with the following structure:
- Node coordinates (X, Y, Z)
- Physical quantities (Pressure, Temperature)
- Element connectivity information

Example PLT file header:
```
TITLE = "CFD++ results"
VARIABLES = "X" "Y" "Z" "P" "T"
ZONE T="BODY"
Nodes=30448, Elements=60892, ZONETYPE=FETriangle
```

## Model Architecture

### Hybrid Generator
- **Spatial Branch**: GraphSAGE-based upsampling with learnable interpolation
- **Spectral Branch**: Graph Fourier Transform with frequency domain reconstruction
- **Attention Fusion**: Adaptive combination of spatial and spectral features

### Multi-Scale Discriminator
- **Patch Discriminator**: Local geometric and topological authenticity
- **Spectral Discriminator**: Frequency domain distribution validation
- **Physics Discriminator**: Fluid dynamics consistency checking

## Evaluation Metrics

### Quantitative Metrics
- **Reconstruction**: RMSE, MAE, PSNR
- **Physics**: Divergence error, vorticity error, NSE residual
- **Spectral**: Frequency domain similarity, energy preservation

### Qualitative Assessment
- Flow streamlines visualization
- Pressure contour comparison
- Velocity vector field analysis

## Development Status

This project is currently in active development. The following components are implemented:

- ✅ Project structure and configuration system
- ✅ Core data structures and interfaces
- ✅ PLT file parsing framework
- ✅ Graph construction utilities
- 🚧 Multi-scale downsampling algorithms
- 🚧 Hybrid generator network
- 🚧 Multi-scale discriminator
- 🚧 Training framework
- 🚧 Evaluation and visualization tools

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{gnn_gan_fluid_sr,
  title={GNN-GAN Fluid Super-Resolution},
  author={Research Team},
  year={2024},
  url={https://github.com/your-repo/gnn-gan-fluid-superresolution}
}
```

## Acknowledgments

This work is inspired by recent advances in:
- Graph Neural Networks for mesh-based simulations
- Generative Adversarial Networks for super-resolution
- Physics-informed deep learning for fluid dynamics