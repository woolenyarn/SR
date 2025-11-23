#!/usr/bin/env python3
"""
Spatial domain upsampling backbone network for GNN-GAN fluid super-resolution.

This module implements:
1. GraphSAGE-Upsample layers for spatial upsampling
2. Learnable neighborhood interpolation algorithms
3. Spatial domain backbone network architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List

# Try to import PyTorch Geometric components, fallback if not available
try:
    from torch_geometric.nn import SAGEConv, GCNConv
    from torch_geometric.utils import add_self_loops, degree
    HAS_TORCH_GEOMETRIC = True
except (ImportError, OSError) as e:
    HAS_TORCH_GEOMETRIC = False
    print(f"Warning: PyTorch Geometric not available ({e}). Using fallback implementations.")

# Try to import torch_scatter, fallback if not available
try:
    from torch_scatter import scatter_add, scatter_mean
    HAS_TORCH_SCATTER = True
except (ImportError, OSError) as e:
    HAS_TORCH_SCATTER = False
    print(f"Warning: torch_scatter not available ({e}). Using fallback implementations.")


# Fallback implementations for missing dependencies
def fallback_scatter_add(src, index, dim=0, out=None, dim_size=None):
    """Fallback implementation for scatter_add when torch_scatter is not available."""
    if dim_size is None:
        dim_size = int(index.max()) + 1
    
    if out is None:
        size = list(src.shape)
        size[dim] = dim_size
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
    
    # Use index_add_ for scatter addition
    out.index_add_(dim, index, src)
    return out


def fallback_scatter_mean(src, index, dim=0, out=None, dim_size=None):
    """Fallback implementation for scatter_mean when torch_scatter is not available."""
    if dim_size is None:
        dim_size = int(index.max()) + 1
    
    # Calculate sum using scatter_add
    sum_result = fallback_scatter_add(src, index, dim, dim_size=dim_size)
    
    # Calculate count for each index
    ones = torch.ones_like(src)
    count = fallback_scatter_add(ones, index, dim, dim_size=dim_size)
    
    # Avoid division by zero
    count = torch.clamp(count, min=1)
    
    return sum_result / count


class FallbackSAGEConv(nn.Module):
    """Fallback implementation for SAGEConv when PyTorch Geometric is not available."""
    
    def __init__(self, in_channels, out_channels, aggr='mean'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aggr = aggr
        
        self.lin_l = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=True)
        
    def forward(self, x, edge_index):
        # Simple message passing implementation
        row, col = edge_index
        
        # Aggregate neighbor features
        if self.aggr == 'mean':
            if HAS_TORCH_SCATTER:
                out = scatter_mean(x[col], row, dim=0, dim_size=x.size(0))
            else:
                out = fallback_scatter_mean(x[col], row, dim=0, dim_size=x.size(0))
        else:  # sum aggregation
            if HAS_TORCH_SCATTER:
                out = scatter_add(x[col], row, dim=0, dim_size=x.size(0))
            else:
                out = fallback_scatter_add(x[col], row, dim=0, dim_size=x.size(0))
        
        # Apply linear transformations
        out = self.lin_l(out) + self.lin_r(x)
        
        return out


class FallbackGCNConv(nn.Module):
    """Fallback implementation for GCNConv when PyTorch Geometric is not available."""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
    def forward(self, x, edge_index):
        # Simple GCN implementation
        row, col = edge_index
        
        # Calculate degree normalization
        deg = torch.zeros(x.size(0), device=x.device)
        deg.index_add_(0, row, torch.ones(row.size(0), device=x.device))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        # Normalize features
        x_norm = deg_inv_sqrt.view(-1, 1) * x
        
        # Message passing
        if HAS_TORCH_SCATTER:
            out = scatter_add(x_norm[col], row, dim=0, dim_size=x.size(0))
        else:
            out = fallback_scatter_add(x_norm[col], row, dim=0, dim_size=x.size(0))
        
        # Apply degree normalization and linear transformation
        out = deg_inv_sqrt.view(-1, 1) * out
        out = self.lin(out) + self.bias
        
        return out


# Use appropriate implementations based on availability
if HAS_TORCH_GEOMETRIC:
    SAGEConvLayer = SAGEConv
    GCNConvLayer = GCNConv
else:
    SAGEConvLayer = FallbackSAGEConv
    GCNConvLayer = FallbackGCNConv


class GraphSAGEUpsample(nn.Module):
    """
    GraphSAGE-based upsampling layer that learns to interpolate features
    from low-resolution to high-resolution graph nodes.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        aggr: str = 'mean'
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.aggr = aggr
        
        # GraphSAGE layers for feature propagation
        self.sage_layers = nn.ModuleList()
        
        # Input layer
        self.sage_layers.append(
            SAGEConvLayer(in_channels, hidden_channels, aggr=aggr)
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.sage_layers.append(
                SAGEConvLayer(hidden_channels, hidden_channels, aggr=aggr)
            )
        
        # Output layer
        self.sage_layers.append(
            SAGEConvLayer(hidden_channels, out_channels, aggr=aggr)
        )
        
        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_channels) for _ in range(num_layers - 1)
        ])
        
        # Learnable interpolation weights
        self.interpolation_mlp = nn.Sequential(
            nn.Linear(3, hidden_channels),  # 3D coordinates
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid()
        )
        
        # Feature enhancement layers
        self.feature_enhance = nn.Sequential(
            nn.Linear(out_channels, out_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 2, out_channels)
        )
        
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        lr_to_hr_mapping: torch.Tensor,
        hr_pos: torch.Tensor,
        lr_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of GraphSAGE upsampling.
        
        Args:
            x: Low-resolution node features [num_lr_nodes, in_channels]
            edge_index: Edge connectivity [2, num_edges]
            lr_to_hr_mapping: Mapping from LR to HR nodes [num_hr_nodes, k]
            hr_pos: High-resolution node positions [num_hr_nodes, 3]
            lr_pos: Low-resolution node positions [num_lr_nodes, 3]
            
        Returns:
            High-resolution node features [num_hr_nodes, out_channels]
        """
        
        # Apply GraphSAGE layers to propagate features
        h = x
        for i, sage_layer in enumerate(self.sage_layers[:-1]):
            h = sage_layer(h, edge_index)
            h = self.batch_norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        # Final layer without activation
        h = self.sage_layers[-1](h, edge_index)
        
        # Perform learnable interpolation to HR nodes
        hr_features = self._learnable_interpolation(
            h, lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Enhance features
        hr_features = self.feature_enhance(hr_features)
        
        return hr_features
    
    def _learnable_interpolation(
        self,
        lr_features: torch.Tensor,
        lr_to_hr_mapping: torch.Tensor,
        hr_pos: torch.Tensor,
        lr_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Learnable neighborhood interpolation from LR to HR nodes.
        
        Args:
            lr_features: LR node features [num_lr_nodes, channels]
            lr_to_hr_mapping: Mapping indices [num_hr_nodes, k]
            hr_pos: HR node positions [num_hr_nodes, 3]
            lr_pos: LR node positions [num_lr_nodes, 3]
            
        Returns:
            Interpolated HR features [num_hr_nodes, channels]
        """
        num_hr_nodes, k = lr_to_hr_mapping.shape
        device = lr_features.device
        
        # Get neighbor features for each HR node
        neighbor_features = lr_features[lr_to_hr_mapping]  # [num_hr_nodes, k, channels]
        neighbor_positions = lr_pos[lr_to_hr_mapping]      # [num_hr_nodes, k, 3]
        
        # Compute relative positions
        hr_pos_expanded = hr_pos.unsqueeze(1).expand(-1, k, -1)  # [num_hr_nodes, k, 3]
        relative_pos = hr_pos_expanded - neighbor_positions       # [num_hr_nodes, k, 3]
        
        # Compute learnable interpolation weights
        weights = self.interpolation_mlp(relative_pos)  # [num_hr_nodes, k, 1]
        
        # Normalize weights
        weights = F.softmax(weights.squeeze(-1), dim=1)  # [num_hr_nodes, k]
        
        # Weighted interpolation
        hr_features = torch.sum(
            neighbor_features * weights.unsqueeze(-1), 
            dim=1
        )  # [num_hr_nodes, channels]
        
        return hr_features


class ResidualGraphBlock(nn.Module):
    """Residual block for graph neural networks."""
    
    def __init__(
        self,
        channels: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.conv1 = GCNConvLayer(channels, channels)
        self.conv2 = GCNConvLayer(channels, channels)
        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = dropout
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        residual = x
        
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        
        x = x + residual  # Residual connection
        x = F.relu(x)
        
        return x


class SpatialBackbone(nn.Module):
    """
    Spatial domain backbone network for fluid super-resolution.
    
    This network uses GraphSAGE-based upsampling to generate high-resolution
    fluid field features from low-resolution inputs.
    """
    
    def __init__(
        self,
        input_channels: int = 2,  # Pressure, Temperature
        output_channels: int = 2,
        hidden_channels: int = 128,
        num_upsample_layers: int = 3,
        num_residual_blocks: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_channels = hidden_channels
        self.num_upsample_layers = num_upsample_layers
        self.num_residual_blocks = num_residual_blocks
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_channels)
        )
        
        # GraphSAGE upsampling layers
        self.upsample_layers = nn.ModuleList()
        for i in range(num_upsample_layers):
            self.upsample_layers.append(
                GraphSAGEUpsample(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    hidden_channels=hidden_channels,
                    dropout=dropout
                )
            )
        
        # Residual blocks for feature refinement
        self.residual_blocks = nn.ModuleList()
        for _ in range(num_residual_blocks):
            self.residual_blocks.append(
                ResidualGraphBlock(hidden_channels, dropout)
            )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, output_channels)
        )
        
        # Feature attention mechanism
        self.feature_attention = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(
        self,
        lr_features: torch.Tensor,
        lr_edge_index: torch.Tensor,
        hr_edge_index: torch.Tensor,
        lr_to_hr_mapping: torch.Tensor,
        hr_pos: torch.Tensor,
        lr_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of spatial backbone network.
        
        Args:
            lr_features: Low-resolution features [num_lr_nodes, input_channels]
            lr_edge_index: LR graph edges [2, num_lr_edges]
            hr_edge_index: HR graph edges [2, num_hr_edges]
            lr_to_hr_mapping: LR to HR mapping [num_hr_nodes, k]
            hr_pos: HR node positions [num_hr_nodes, 3]
            lr_pos: LR node positions [num_lr_nodes, 3]
            
        Returns:
            High-resolution features [num_hr_nodes, output_channels]
        """
        
        # Input projection
        x = self.input_proj(lr_features)
        
        # Progressive upsampling
        current_features = x
        current_edge_index = lr_edge_index
        
        for i, upsample_layer in enumerate(self.upsample_layers):
            # Upsample features
            current_features = upsample_layer(
                current_features,
                current_edge_index,
                lr_to_hr_mapping,
                hr_pos,
                lr_pos
            )
            
            # Switch to HR graph for subsequent layers
            if i == 0:
                current_edge_index = hr_edge_index
        
        # Apply residual blocks for feature refinement
        for residual_block in self.residual_blocks:
            current_features = residual_block(current_features, hr_edge_index)
        
        # Apply self-attention for global feature interaction
        # Reshape for attention: [batch_size=1, seq_len=num_nodes, embed_dim]
        attn_input = current_features.unsqueeze(0)
        attn_output, _ = self.feature_attention(attn_input, attn_input, attn_input)
        current_features = attn_output.squeeze(0)
        
        # Output projection
        output = self.output_proj(current_features)
        
        return output


class LearnableInterpolation(nn.Module):
    """
    Standalone learnable interpolation module for upsampling.
    """
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        num_neighbors: int = 4
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_neighbors = num_neighbors
        
        # Distance-based weight network
        self.weight_net = nn.Sequential(
            nn.Linear(3, hidden_dim),  # 3D relative position
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Feature transformation network
        self.feature_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
    def forward(
        self,
        lr_features: torch.Tensor,
        lr_positions: torch.Tensor,
        hr_positions: torch.Tensor,
        neighbor_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Perform learnable interpolation.
        
        Args:
            lr_features: [num_lr_nodes, feature_dim]
            lr_positions: [num_lr_nodes, 3]
            hr_positions: [num_hr_nodes, 3]
            neighbor_indices: [num_hr_nodes, num_neighbors]
            
        Returns:
            Interpolated features: [num_hr_nodes, feature_dim]
        """
        
        # Get neighbor features and positions
        neighbor_features = lr_features[neighbor_indices]  # [num_hr_nodes, k, feature_dim]
        neighbor_positions = lr_positions[neighbor_indices]  # [num_hr_nodes, k, 3]
        
        # Compute relative positions
        hr_pos_expanded = hr_positions.unsqueeze(1)  # [num_hr_nodes, 1, 3]
        relative_pos = hr_pos_expanded - neighbor_positions  # [num_hr_nodes, k, 3]
        
        # Compute interpolation weights
        weights = self.weight_net(relative_pos)  # [num_hr_nodes, k, 1]
        weights = F.softmax(weights.squeeze(-1), dim=1)  # [num_hr_nodes, k]
        
        # Transform features
        transformed_features = self.feature_net(neighbor_features)  # [num_hr_nodes, k, feature_dim]
        
        # Weighted interpolation
        interpolated = torch.sum(
            transformed_features * weights.unsqueeze(-1),
            dim=1
        )  # [num_hr_nodes, feature_dim]
        
        return interpolated


def create_spatial_backbone(config: dict) -> SpatialBackbone:
    """
    Factory function to create spatial backbone network from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured SpatialBackbone instance
    """
    
    return SpatialBackbone(
        input_channels=config.get('input_channels', 2),
        output_channels=config.get('output_channels', 2),
        hidden_channels=config.get('hidden_channels', 128),
        num_upsample_layers=config.get('num_upsample_layers', 3),
        num_residual_blocks=config.get('num_residual_blocks', 2),
        dropout=config.get('dropout', 0.1)
    )


# Example usage and testing
if __name__ == "__main__":
    # Test the spatial backbone network
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create test data
    num_lr_nodes = 1000
    num_hr_nodes = 4000
    input_channels = 2
    output_channels = 2
    
    # Create spatial backbone
    backbone = SpatialBackbone(
        input_channels=input_channels,
        output_channels=output_channels,
        hidden_channels=128
    ).to(device)
    
    # Test forward pass
    lr_features = torch.randn(num_lr_nodes, input_channels).to(device)
    lr_edge_index = torch.randint(0, num_lr_nodes, (2, num_lr_nodes * 3)).to(device)
    hr_edge_index = torch.randint(0, num_hr_nodes, (2, num_hr_nodes * 3)).to(device)
    lr_to_hr_mapping = torch.randint(0, num_lr_nodes, (num_hr_nodes, 4)).to(device)
    hr_pos = torch.randn(num_hr_nodes, 3).to(device)
    lr_pos = torch.randn(num_lr_nodes, 3).to(device)
    
    with torch.no_grad():
        output = backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
    
    print(f"Input shape: {lr_features.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Network parameters: {sum(p.numel() for p in backbone.parameters()):,}")
    print("Spatial backbone test completed successfully!")