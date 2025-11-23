#!/usr/bin/env python3
"""
Complete Hybrid Generator Network for GNN-GAN fluid super-resolution.

This module implements:
1. Integration of spatial and spectral branches
2. Forward propagation logic
3. Output dimension matching with HR graphs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import sys
from pathlib import Path

# Import our custom modules
sys.path.insert(0, str(Path(__file__).parent))

from spatial_generator import SpatialBackbone
from spectral_generator import SpectralReconstructionBranch
from hybrid_attention import HybridAttentionLayer, AdaptiveFeatureFusion


class HybridGenerator(nn.Module):
    """
    Complete hybrid generator network combining spatial and spectral approaches.
    
    Integrates:
    - Spatial domain upsampling backbone
    - Spectral domain reconstruction branch
    - Hybrid attention mechanism for feature fusion
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        hidden_dim: int = 256,
        num_upsample_layers: int = 3,
        num_residual_blocks: int = 2,
        num_eigenvectors: int = 512,
        num_frequency_bands: int = 8,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        fusion_method: str = 'adaptive'
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_dim = hidden_dim
        
        # Spatial domain backbone
        self.spatial_backbone = SpatialBackbone(
            input_channels=input_channels,
            output_channels=hidden_dim,  # Output to hidden_dim for fusion
            hidden_channels=hidden_dim,
            num_upsample_layers=num_upsample_layers,
            num_residual_blocks=num_residual_blocks,
            dropout=dropout
        )
        
        # Spectral domain reconstruction branch
        self.spectral_branch = SpectralReconstructionBranch(
            input_channels=input_channels,
            output_channels=hidden_dim,  # Output to hidden_dim for fusion
            hidden_dim=hidden_dim,
            num_eigenvectors=num_eigenvectors,
            num_frequency_bands=num_frequency_bands,
            dropout=dropout
        )
        
        # Hybrid attention for feature fusion
        # Note: spectral_input_dim is set to input_channels because spectral_branch
        # outputs features in the original input dimension before projection
        self.hybrid_attention = HybridAttentionLayer(
            feature_dim=hidden_dim,
            num_heads=num_attention_heads,
            dropout=dropout,
            fusion_method=fusion_method,
            spectral_input_dim=input_channels  # Spectral features start with input_channels dimension
        )
        
        # Additional fusion module
        self.adaptive_fusion = AdaptiveFeatureFusion(
            feature_dim=hidden_dim,
            num_sources=2,
            dropout=dropout
        )
        
        # Output projection to match target channels
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_channels)
        )
        
        # Residual connection weight
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(
        self,
        lr_features: torch.Tensor,
        lr_edge_index: torch.Tensor,
        hr_edge_index: torch.Tensor,
        lr_to_hr_mapping: torch.Tensor,
        hr_pos: torch.Tensor,
        lr_pos: torch.Tensor,
        return_intermediate: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        """
        Forward pass of hybrid generator.
        
        Args:
            lr_features: Low-resolution features [num_lr_nodes, input_channels]
            lr_edge_index: LR graph edges [2, num_lr_edges]
            hr_edge_index: HR graph edges [2, num_hr_edges]
            lr_to_hr_mapping: LR to HR mapping [num_hr_nodes, k]
            hr_pos: HR node positions [num_hr_nodes, 3]
            lr_pos: LR node positions [num_lr_nodes, 3]
            return_intermediate: Whether to return intermediate results
            
        Returns:
            hr_features: Generated high-resolution features [num_hr_nodes, output_channels]
            intermediate_results: Dictionary of intermediate results (optional)
        """
        
        # Spatial domain upsampling
        spatial_features = self.spatial_backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )  # [num_hr_nodes, hidden_dim]
        
        # Spectral domain reconstruction
        spectral_features, spectral_info = self.spectral_branch(
            lr_features, lr_edge_index
        )  # [num_lr_nodes, hidden_dim]
        
        # Get spectral information for attention
        eigenvals = spectral_info['eigenvals']
        eigenvecs = spectral_info['eigenvecs']
        spectral_features_freq = spectral_info['enhanced_spectral']
        
        # Apply hybrid attention to fuse spatial and spectral features
        fused_features, attention_info = self.hybrid_attention(
            spatial_features,
            spectral_features_freq,
            hr_edge_index,
            eigenvals,
            eigenvecs
        )  # [num_hr_nodes, hidden_dim]
        
        # Additional adaptive fusion
        final_fused, fusion_weights = self.adaptive_fusion(
            spatial_features,
            fused_features
        )  # [num_hr_nodes, hidden_dim]
        
        # Project to output channels
        hr_features = self.output_projection(final_fused)  # [num_hr_nodes, output_channels]
        
        # Prepare intermediate results if requested
        intermediate_results = None
        if return_intermediate:
            intermediate_results = {
                'spatial_features': spatial_features,
                'spectral_features': spectral_features,
                'spectral_info': spectral_info,
                'fused_features': fused_features,
                'attention_info': attention_info,
                'fusion_weights': fusion_weights,
                'final_fused': final_fused
            }
        
        return hr_features, intermediate_results
    
    def generate(
        self,
        lr_features: torch.Tensor,
        lr_edge_index: torch.Tensor,
        hr_edge_index: torch.Tensor,
        lr_to_hr_mapping: torch.Tensor,
        hr_pos: torch.Tensor,
        lr_pos: torch.Tensor
    ) -> torch.Tensor:
        """
        Simplified generation interface without intermediate results.
        
        Args:
            Same as forward()
            
        Returns:
            hr_features: Generated high-resolution features
        """
        hr_features, _ = self.forward(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos,
            return_intermediate=False
        )
        return hr_features


class LightweightHybridGenerator(nn.Module):
    """
    Lightweight version of hybrid generator for faster inference.
    
    Uses fewer layers and smaller hidden dimensions.
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        hidden_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_dim = hidden_dim
        
        # Simplified spatial backbone
        self.spatial_backbone = SpatialBackbone(
            input_channels=input_channels,
            output_channels=hidden_dim,
            hidden_channels=hidden_dim,
            num_upsample_layers=2,
            num_residual_blocks=1,
            dropout=dropout
        )
        
        # Simplified spectral branch
        self.spectral_branch = SpectralReconstructionBranch(
            input_channels=input_channels,
            output_channels=hidden_dim,
            hidden_dim=hidden_dim,
            num_eigenvectors=256,
            num_frequency_bands=4,
            dropout=dropout
        )
        
        # Simple fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_channels)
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
        """Forward pass of lightweight generator."""
        
        # Spatial upsampling
        spatial_features = self.spatial_backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Spectral reconstruction
        spectral_features, spectral_info = self.spectral_branch(
            lr_features, lr_edge_index
        )
        
        # Upsample spectral features to match spatial
        if spectral_features.size(0) < spatial_features.size(0):
            # Pad with zeros
            padding = torch.zeros(
                spatial_features.size(0) - spectral_features.size(0),
                spectral_features.size(1),
                device=spectral_features.device
            )
            spectral_features = torch.cat([spectral_features, padding], dim=0)
        elif spectral_features.size(0) > spatial_features.size(0):
            # Truncate
            spectral_features = spectral_features[:spatial_features.size(0)]
        
        # Simple concatenation and fusion
        combined = torch.cat([spatial_features, spectral_features], dim=-1)
        hr_features = self.fusion(combined)
        
        return hr_features


def create_hybrid_generator(config: dict) -> nn.Module:
    """
    Factory function to create hybrid generator from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured HybridGenerator or LightweightHybridGenerator instance
    """
    
    model_type = config.get('model_type', 'full')
    
    if model_type == 'lightweight':
        return LightweightHybridGenerator(
            input_channels=config.get('input_channels', 2),
            output_channels=config.get('output_channels', 2),
            hidden_dim=config.get('hidden_dim', 128),
            dropout=config.get('dropout', 0.1)
        )
    else:
        return HybridGenerator(
            input_channels=config.get('input_channels', 2),
            output_channels=config.get('output_channels', 2),
            hidden_dim=config.get('hidden_dim', 256),
            num_upsample_layers=config.get('num_upsample_layers', 3),
            num_residual_blocks=config.get('num_residual_blocks', 2),
            num_eigenvectors=config.get('num_eigenvectors', 512),
            num_frequency_bands=config.get('num_frequency_bands', 8),
            num_attention_heads=config.get('num_attention_heads', 8),
            dropout=config.get('dropout', 0.1),
            fusion_method=config.get('fusion_method', 'adaptive')
        )


# Example usage and testing
if __name__ == "__main__":
    # Test the hybrid generator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create test data
    num_lr_nodes = 500
    num_hr_nodes = 2000
    input_channels = 2
    output_channels = 2
    
    # Create hybrid generator
    generator = HybridGenerator(
        input_channels=input_channels,
        output_channels=output_channels,
        hidden_dim=128,
        num_upsample_layers=2,
        num_residual_blocks=1,
        num_eigenvectors=256
    ).to(device)
    
    # Test forward pass
    lr_features = torch.randn(num_lr_nodes, input_channels).to(device)
    lr_edge_index = torch.randint(0, num_lr_nodes, (2, num_lr_nodes * 3)).to(device)
    hr_edge_index = torch.randint(0, num_hr_nodes, (2, num_hr_nodes * 3)).to(device)
    lr_to_hr_mapping = torch.randint(0, num_lr_nodes, (num_hr_nodes, 4)).to(device)
    hr_pos = torch.randn(num_hr_nodes, 3).to(device)
    lr_pos = torch.randn(num_lr_nodes, 3).to(device)
    
    with torch.no_grad():
        hr_features, intermediate = generator(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos,
            return_intermediate=True
        )
    
    print(f"LR features shape: {lr_features.shape}")
    print(f"HR features shape: {hr_features.shape}")
    print(f"Upsampling ratio: {hr_features.size(0) / lr_features.size(0):.2f}x")
    print(f"Network parameters: {sum(p.numel() for p in generator.parameters()):,}")
    
    if intermediate:
        print(f"\nIntermediate results:")
        print(f"  Spatial features: {intermediate['spatial_features'].shape}")
        print(f"  Spectral features: {intermediate['spectral_features'].shape}")
        print(f"  Fused features: {intermediate['fused_features'].shape}")
    
    print("\nHybrid generator test completed successfully!")
