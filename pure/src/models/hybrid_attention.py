#!/usr/bin/env python3
"""
Hybrid Spectral-Spatial Attention Mechanism for GNN-GAN fluid super-resolution.

This module implements:
1. Hybrid attention layers combining spatial and spectral features
2. Adaptive feature fusion mechanisms
3. Integration with generator networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


class SpatialAttention(nn.Module):
    """
    Spatial attention mechanism for graph neural networks.
    
    Computes attention weights based on spatial relationships between nodes.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Query, Key, Value projections
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass of spatial attention.
        
        Args:
            x: Node features [num_nodes, feature_dim]
            edge_index: Edge connectivity [2, num_edges] (optional)
            return_attention: Whether to return attention weights
            
        Returns:
            attended_features: Attention-weighted features [num_nodes, feature_dim]
            attention_weights: Attention weights (optional) [num_nodes, num_nodes]
        """
        batch_size, num_nodes, _ = x.size(0), x.size(0), x.size(1)
        
        # Project to Q, K, V
        Q = self.query_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        K = self.key_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        V = self.value_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        
        # Compute attention scores
        # [num_nodes, num_heads, head_dim] @ [num_nodes, head_dim, num_heads]
        # -> [num_nodes, num_heads, num_nodes]
        attention_scores = torch.einsum('nhd,mhd->nhm', Q, K) / self.scale
        
        # Softmax to get attention weights (before masking for proper normalization)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply edge mask if provided
        if edge_index is not None:
            # Create adjacency mask
            mask = torch.zeros(num_nodes, num_nodes, device=x.device)
            mask[edge_index[0], edge_index[1]] = 1.0
            mask = mask.unsqueeze(1)  # [num_nodes, 1, num_nodes]
            
            # Apply mask and renormalize
            attention_weights = attention_weights * mask
            # Renormalize to ensure sum to 1
            row_sums = attention_weights.sum(dim=-1, keepdim=True)
            row_sums = torch.clamp(row_sums, min=1e-9)  # Avoid division by zero
            attention_weights = attention_weights / row_sums
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        # [num_nodes, num_heads, num_nodes] @ [num_nodes, num_heads, head_dim]
        attended = torch.einsum('nhm,mhd->nhd', attention_weights, V)
        
        # Reshape and project
        attended = attended.reshape(num_nodes, self.feature_dim)
        output = self.out_proj(attended)
        
        if return_attention:
            # Average attention across heads
            avg_attention = attention_weights.mean(dim=1)
            return output, avg_attention
        
        return output, None


class SpectralAttention(nn.Module):
    """
    Spectral attention mechanism for frequency domain features.
    
    Computes attention weights based on spectral (frequency) relationships.
    Handles arbitrary input dimensions through adaptive projection.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        input_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.input_dim = input_dim if input_dim is not None else feature_dim
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Adaptive input projection layer
        # Projects spectral features from arbitrary input_dim to feature_dim
        # This is crucial for handling spectral features from different sources
        if self.input_dim != feature_dim:
            self.input_projection = nn.Sequential(
                nn.Linear(self.input_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout / 2),  # Lighter dropout in projection
                nn.Linear(feature_dim // 2, feature_dim),
                nn.LayerNorm(feature_dim)
            )
        else:
            self.input_projection = nn.Identity()
        
        # Frequency-aware projections
        self.freq_query = nn.Linear(feature_dim, feature_dim)
        self.freq_key = nn.Linear(feature_dim, feature_dim)
        self.freq_value = nn.Linear(feature_dim, feature_dim)
        
        # Eigenvalue encoding - provides positional information in frequency domain
        self.eigenval_encoder = nn.Sequential(
            nn.Linear(1, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, feature_dim)
        )
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
    def forward(
        self,
        spectral_features: torch.Tensor,
        eigenvals: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass of spectral attention.
        
        Args:
            spectral_features: Spectral domain features [num_eigenvectors, input_dim]
            eigenvals: Eigenvalues [num_eigenvectors] (optional)
            return_attention: Whether to return attention weights
            
        Returns:
            attended_features: Attention-weighted spectral features [num_eigenvectors, feature_dim]
            attention_weights: Attention weights (optional)
        """
        num_freqs = spectral_features.size(0)
        
        # Project input to feature_dim if necessary
        # This handles spectral features from different sources with varying dimensions
        spectral_features = self.input_projection(spectral_features)  # [num_freqs, feature_dim]
        
        # Encode eigenvalues if provided and add as positional encoding
        # Eigenvalues provide frequency information in the spectral domain
        if eigenvals is not None:
            eigenval_encoding = self.eigenval_encoder(eigenvals.unsqueeze(-1))  # [num_freqs, feature_dim]
            spectral_features = spectral_features + eigenval_encoding
        
        # Project to Q, K, V
        Q = self.freq_query(spectral_features).view(num_freqs, self.num_heads, self.head_dim)
        K = self.freq_key(spectral_features).view(num_freqs, self.num_heads, self.head_dim)
        V = self.freq_value(spectral_features).view(num_freqs, self.num_heads, self.head_dim)
        
        # Compute attention scores
        attention_scores = torch.einsum('nhd,mhd->nhm', Q, K) / self.scale
        
        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended = torch.einsum('nhm,mhd->nhd', attention_weights, V)
        
        # Reshape and project
        attended = attended.reshape(num_freqs, self.feature_dim)
        output = self.out_proj(attended)
        
        if return_attention:
            avg_attention = attention_weights.mean(dim=1)
            return output, avg_attention
        
        return output, None


class HybridAttentionLayer(nn.Module):
    """
    Hybrid attention layer combining spatial and spectral attention.
    
    Fuses spatial domain and spectral domain features using adaptive attention.
    Automatically handles dimension mismatches between spatial and spectral features.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        fusion_method: str = 'adaptive',  # 'adaptive', 'concat', 'add'
        spectral_input_dim: Optional[int] = None  # Dimension of spectral input features
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.fusion_method = fusion_method
        
        # Spatial and spectral attention modules
        self.spatial_attention = SpatialAttention(feature_dim, num_heads, dropout)
        # SpectralAttention with adaptive input projection
        self.spectral_attention = SpectralAttention(
            feature_dim, 
            num_heads, 
            dropout,
            input_dim=spectral_input_dim  # Allow different input dimension
        )
        
        # Fusion mechanisms
        if fusion_method == 'adaptive':
            # Learnable fusion weights
            self.fusion_gate = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, 2),
                nn.Softmax(dim=-1)
            )
        elif fusion_method == 'concat':
            # Concatenation followed by projection
            self.fusion_proj = nn.Linear(feature_dim * 2, feature_dim)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Dropout(dropout)
        )
        
        self.norm3 = nn.LayerNorm(feature_dim)
        
    def forward(
        self,
        spatial_features: torch.Tensor,
        spectral_features: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        eigenvals: Optional[torch.Tensor] = None,
        eigenvecs: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass of hybrid attention layer.
        
        Args:
            spatial_features: Spatial domain features [num_nodes, feature_dim]
            spectral_features: Spectral domain features [num_eigenvectors, feature_dim]
            edge_index: Edge connectivity [2, num_edges]
            eigenvals: Eigenvalues [num_eigenvectors]
            eigenvecs: Eigenvectors [num_nodes, num_eigenvectors]
            
        Returns:
            fused_features: Fused features [num_nodes, feature_dim]
            attention_info: Dictionary containing attention information
        """
        
        # Apply spatial attention
        spatial_attended, spatial_attn = self.spatial_attention(
            spatial_features, edge_index, return_attention=True
        )
        spatial_attended = self.norm1(spatial_features + spatial_attended)
        
        # Apply spectral attention
        # Note: spectral_attention internally projects spectral_features to feature_dim
        # Store the projected features for residual connection
        spectral_projected = self.spectral_attention.input_projection(spectral_features)
        
        spectral_attended, spectral_attn = self.spectral_attention(
            spectral_features, eigenvals, return_attention=True
        )
        # Residual connection with projected features (same dimension)
        spectral_attended = self.norm2(spectral_projected + spectral_attended)
        
        # Transform spectral features back to spatial domain
        if eigenvecs is not None:
            spectral_spatial = eigenvecs @ spectral_attended
        else:
            # If eigenvectors not provided, use simple projection
            spectral_spatial = spectral_attended[:spatial_features.size(0)]
        
        # Ensure same size
        if spectral_spatial.size(0) != spatial_attended.size(0):
            # Interpolate or pad
            if spectral_spatial.size(0) < spatial_attended.size(0):
                # Pad with zeros
                padding = torch.zeros(
                    spatial_attended.size(0) - spectral_spatial.size(0),
                    spectral_spatial.size(1),
                    device=spectral_spatial.device
                )
                spectral_spatial = torch.cat([spectral_spatial, padding], dim=0)
            else:
                # Truncate
                spectral_spatial = spectral_spatial[:spatial_attended.size(0)]
        
        # Fuse spatial and spectral features
        if self.fusion_method == 'adaptive':
            # Adaptive fusion with learnable gates
            combined = torch.cat([spatial_attended, spectral_spatial], dim=-1)
            fusion_weights = self.fusion_gate(combined)  # [num_nodes, 2]
            
            fused = (fusion_weights[:, 0:1] * spatial_attended + 
                    fusion_weights[:, 1:2] * spectral_spatial)
            
        elif self.fusion_method == 'concat':
            # Concatenation and projection
            combined = torch.cat([spatial_attended, spectral_spatial], dim=-1)
            fused = self.fusion_proj(combined)
            
        else:  # 'add'
            # Simple addition
            fused = spatial_attended + spectral_spatial
        
        # Feed-forward network with residual connection
        fused_out = self.norm3(fused + self.ffn(fused))
        
        # Prepare attention information
        attention_info = {
            'spatial_attention': spatial_attn,
            'spectral_attention': spectral_attn,
            'fusion_weights': fusion_weights if self.fusion_method == 'adaptive' else None
        }
        
        return fused_out, attention_info


class AdaptiveFeatureFusion(nn.Module):
    """
    Adaptive feature fusion module for combining multiple feature streams.
    
    Learns to dynamically weight different feature sources based on input.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_sources: int = 2,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_sources = num_sources
        self.hidden_dim = hidden_dim or feature_dim
        
        # Attention network for computing fusion weights
        self.attention_net = nn.Sequential(
            nn.Linear(feature_dim * num_sources, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim // 2, num_sources),
            nn.Softmax(dim=-1)
        )
        
        # Feature transformation networks
        self.feature_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim)
            ) for _ in range(num_sources)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
    def forward(self, *feature_sources: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of adaptive feature fusion.
        
        Args:
            *feature_sources: Variable number of feature tensors [num_nodes, feature_dim]
            
        Returns:
            fused_features: Fused features [num_nodes, feature_dim]
            fusion_weights: Fusion weights [num_nodes, num_sources]
        """
        assert len(feature_sources) == self.num_sources, \
            f"Expected {self.num_sources} feature sources, got {len(feature_sources)}"
        
        # Concatenate all features
        concatenated = torch.cat(feature_sources, dim=-1)
        
        # Compute fusion weights
        fusion_weights = self.attention_net(concatenated)  # [num_nodes, num_sources]
        
        # Transform each feature source
        transformed_features = []
        for i, (feature, transform) in enumerate(zip(feature_sources, self.feature_transforms)):
            transformed = transform(feature)
            transformed_features.append(transformed)
        
        # Weighted fusion
        fused = torch.zeros_like(transformed_features[0])
        for i, transformed in enumerate(transformed_features):
            fused += fusion_weights[:, i:i+1] * transformed
        
        # Output projection
        output = self.output_proj(fused)
        
        return output, fusion_weights


class CrossDomainAttention(nn.Module):
    """
    Cross-domain attention for attending between spatial and spectral domains.
    
    Allows spatial features to attend to spectral features and vice versa.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0
        
        # Cross-attention projections
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
    def forward(
        self,
        query_features: torch.Tensor,
        key_value_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of cross-domain attention.
        
        Args:
            query_features: Query features [num_query, feature_dim]
            key_value_features: Key and value features [num_kv, feature_dim]
            
        Returns:
            attended_features: Cross-attended features [num_query, feature_dim]
        """
        num_query = query_features.size(0)
        num_kv = key_value_features.size(0)
        
        # Project
        Q = self.query_proj(query_features).view(num_query, self.num_heads, self.head_dim)
        K = self.key_proj(key_value_features).view(num_kv, self.num_heads, self.head_dim)
        V = self.value_proj(key_value_features).view(num_kv, self.num_heads, self.head_dim)
        
        # Compute cross-attention
        attention_scores = torch.einsum('qhd,khd->qhk', Q, K) / self.scale
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention
        attended = torch.einsum('qhk,khd->qhd', attention_weights, V)
        attended = attended.reshape(num_query, self.feature_dim)
        
        # Output projection
        output = self.out_proj(attended)
        
        return output


def create_hybrid_attention(config: dict) -> HybridAttentionLayer:
    """
    Factory function to create hybrid attention layer from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured HybridAttentionLayer instance
    """
    
    return HybridAttentionLayer(
        feature_dim=config.get('feature_dim', 128),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.1),
        fusion_method=config.get('fusion_method', 'adaptive')
    )


# Example usage and testing
if __name__ == "__main__":
    # Test the hybrid attention mechanism
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create test data
    num_nodes = 500
    num_eigenvectors = 200
    feature_dim = 128
    
    # Create hybrid attention layer
    hybrid_attention = HybridAttentionLayer(
        feature_dim=feature_dim,
        num_heads=8,
        fusion_method='adaptive'
    ).to(device)
    
    # Test forward pass
    spatial_features = torch.randn(num_nodes, feature_dim).to(device)
    spectral_features = torch.randn(num_eigenvectors, feature_dim).to(device)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 3)).to(device)
    eigenvals = torch.linspace(0, 2, num_eigenvectors).to(device)
    eigenvecs = torch.randn(num_nodes, num_eigenvectors).to(device)
    eigenvecs = F.normalize(eigenvecs, dim=0)
    
    with torch.no_grad():
        fused_features, attention_info = hybrid_attention(
            spatial_features, spectral_features,
            edge_index, eigenvals, eigenvecs
        )
    
    print(f"Spatial features shape: {spatial_features.shape}")
    print(f"Spectral features shape: {spectral_features.shape}")
    print(f"Fused features shape: {fused_features.shape}")
    print(f"Network parameters: {sum(p.numel() for p in hybrid_attention.parameters()):,}")
    print("Hybrid attention mechanism test completed successfully!")
