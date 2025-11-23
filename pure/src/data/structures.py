"""
Core data structures for fluid flow field representation.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import torch
import numpy as np


@dataclass
class FluidGraphData:
    """
    Core data structure for representing fluid flow field as a graph.
    
    Attributes:
        nodes: Node coordinates [N, 3] (X, Y, Z)
        features: Node features [N, F] (pressure, temperature, velocity components)
        edges: Edge connectivity [2, E] 
        edge_weights: Edge weights [E]
        laplacian_matrix: Graph Laplacian matrix [N, N]
        eigenvalues: Laplacian eigenvalues [K]
        eigenvectors: Laplacian eigenvectors [N, K]
        velocity: Velocity field [N, 3]
        pressure: Pressure field [N, 1]
        temperature: Temperature field [N, 1]
        resolution_level: Resolution level identifier
        original_size: Original graph size before downsampling
        downsample_ratio: Downsampling ratio applied
        metadata: Additional metadata dictionary
    """
    # Graph structure
    nodes: torch.Tensor  # [N, 3]
    features: torch.Tensor  # [N, F] 
    edges: torch.Tensor  # [2, E]
    edge_weights: Optional[torch.Tensor] = None  # [E]
    
    # Spectral information
    laplacian_matrix: Optional[torch.Tensor] = None  # [N, N]
    eigenvalues: Optional[torch.Tensor] = None  # [K]
    eigenvectors: Optional[torch.Tensor] = None  # [N, K]
    
    # Physical quantities
    velocity: Optional[torch.Tensor] = None  # [N, 3]
    pressure: Optional[torch.Tensor] = None  # [N, 1]
    temperature: Optional[torch.Tensor] = None  # [N, 1]
    
    # Metadata
    resolution_level: int = 0
    original_size: Optional[int] = None
    downsample_ratio: float = 1.0
    metadata: Optional[Dict[str, Any]] = None
    
    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        return self.nodes.shape[0]
    
    @property
    def num_edges(self) -> int:
        """Number of edges in the graph."""
        return self.edges.shape[1]
    
    @property
    def num_features(self) -> int:
        """Number of node features."""
        return self.features.shape[1]
    
    def to(self, device: torch.device) -> 'FluidGraphData':
        """Move all tensors to specified device."""
        new_data = FluidGraphData(
            nodes=self.nodes.to(device),
            features=self.features.to(device),
            edges=self.edges.to(device),
            edge_weights=self.edge_weights.to(device) if self.edge_weights is not None else None,
            laplacian_matrix=self.laplacian_matrix.to(device) if self.laplacian_matrix is not None else None,
            eigenvalues=self.eigenvalues.to(device) if self.eigenvalues is not None else None,
            eigenvectors=self.eigenvectors.to(device) if self.eigenvectors is not None else None,
            velocity=self.velocity.to(device) if self.velocity is not None else None,
            pressure=self.pressure.to(device) if self.pressure is not None else None,
            temperature=self.temperature.to(device) if self.temperature is not None else None,
            resolution_level=self.resolution_level,
            original_size=self.original_size,
            downsample_ratio=self.downsample_ratio,
            metadata=self.metadata
        )
        return new_data
    
    def clone(self) -> 'FluidGraphData':
        """Create a deep copy of the graph data."""
        return FluidGraphData(
            nodes=self.nodes.clone(),
            features=self.features.clone(),
            edges=self.edges.clone(),
            edge_weights=self.edge_weights.clone() if self.edge_weights is not None else None,
            laplacian_matrix=self.laplacian_matrix.clone() if self.laplacian_matrix is not None else None,
            eigenvalues=self.eigenvalues.clone() if self.eigenvalues is not None else None,
            eigenvectors=self.eigenvectors.clone() if self.eigenvectors is not None else None,
            velocity=self.velocity.clone() if self.velocity is not None else None,
            pressure=self.pressure.clone() if self.pressure is not None else None,
            temperature=self.temperature.clone() if self.temperature is not None else None,
            resolution_level=self.resolution_level,
            original_size=self.original_size,
            downsample_ratio=self.downsample_ratio,
            metadata=self.metadata.copy() if self.metadata is not None else None
        )


@dataclass
class TrainingBatch:
    """
    Training batch containing low-resolution and high-resolution graph pairs.
    
    Attributes:
        lr_graphs: List of low-resolution graphs
        hr_graphs: List of corresponding high-resolution graphs
        mapping_matrices: List of LR to HR mapping matrices
        batch_size: Number of graphs in the batch
        device: Device where tensors are located
    """
    lr_graphs: List[FluidGraphData]
    hr_graphs: List[FluidGraphData]
    mapping_matrices: Optional[List[torch.Tensor]] = None
    batch_size: Optional[int] = None
    device: Optional[torch.device] = None
    
    def __post_init__(self):
        if self.batch_size is None:
            self.batch_size = len(self.lr_graphs)
        
        if self.device is None and len(self.lr_graphs) > 0:
            self.device = self.lr_graphs[0].nodes.device
    
    def to(self, device: torch.device) -> 'TrainingBatch':
        """Move all graphs to specified device."""
        return TrainingBatch(
            lr_graphs=[graph.to(device) for graph in self.lr_graphs],
            hr_graphs=[graph.to(device) for graph in self.hr_graphs],
            mapping_matrices=[mat.to(device) for mat in self.mapping_matrices] if self.mapping_matrices else None,
            batch_size=self.batch_size,
            device=device
        )


@dataclass 
class PLTFileInfo:
    """
    Information extracted from PLT file header.
    
    Attributes:
        title: Dataset title
        variables: List of variable names
        num_nodes: Number of nodes
        num_elements: Number of elements
        zone_type: Element zone type
        data_packing: Data packing format
        data_types: Data type for each variable
    """
    title: str
    variables: List[str]
    num_nodes: int
    num_elements: int
    zone_type: str
    data_packing: str
    data_types: List[str]
    
    def __str__(self) -> str:
        return (f"PLTFileInfo(title='{self.title}', "
                f"variables={self.variables}, "
                f"nodes={self.num_nodes}, "
                f"elements={self.num_elements})")


class DataParsingError(Exception):
    """Exception raised during data parsing operations."""
    pass


class GraphConstructionError(Exception):
    """Exception raised during graph construction operations."""
    pass


class ModelError(Exception):
    """Exception raised during model operations."""
    pass


class TrainingError(Exception):
    """Exception raised during training operations."""
    pass