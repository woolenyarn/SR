"""
Data processing module for GNN-GAN fluid super-resolution.

This module contains classes and functions for:
- PLT file parsing
- Graph construction and manipulation
- Data structures for fluid flow fields
- Downsampling algorithms
"""

from .structures import (
    FluidGraphData,
    TrainingBatch,
    PLTFileInfo,
    DataParsingError,
    GraphConstructionError
)

from .graph_builder import GraphBuilder
from .parser import PLTDataParser, safe_parse_plt
from .downsampler import MultiScaleDownsampler

__all__ = [
    # Core data structures
    "FluidGraphData",
    "TrainingBatch", 
    "PLTFileInfo",
    
    # Exceptions
    "DataParsingError",
    "GraphConstructionError",
    
    # Core classes
    "GraphBuilder",
    "PLTDataParser",
    "safe_parse_plt",
    "MultiScaleDownsampler",
]