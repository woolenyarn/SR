#!/usr/bin/env python3
"""
Spectral domain reconstruction branch network for GNN-GAN fluid super-resolution.

This module implements:
1. Graph Fourier Transform layers for spectral analysis
2. Spectral energy recovery algorithms for frequency domain reconstruction
3. Spectral domain reconstruction branch architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict
import math


class GraphFourierTransform(nn.Module):
    """
    Graph Fourier Transform layer for spectral domain analysis.
    
    Implements graph signal processing using eigendecomposition of the graph Laplacian.
    """
    
    def __init__(
        self,
        max_nodes: int = 10000,
        num_eigenvectors: int = 512,
        normalize: bool = True
    ):
        super().__init__()
        
        self.max_nodes = max_nodes
        self.num_eigenvectors = num_eigenvectors
        self.normalize = normalize
        
        # Cache for eigendecomposition results
        self.register_buffer('cached_eigenvals', torch.empty(0))
        self.register_buffer('cached_eigenvecs', torch.empty(0))
        self.register_buffer('cached_laplacian_hash', torch.empty(0))
        
    def compute_laplacian(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute normalized graph Laplacian matrix.
        
        Args:
            edge_index: Edge connectivity [2, num_edges]
            num_nodes: Number of nodes in the graph
            
        Returns:
            Normalized Laplacian matrix [num_nodes, num_nodes]
        """
        device = edge_index.device
        
        # Compute degree matrix
        row, col = edge_index
        deg = torch.zeros(num_nodes, device=device)
        deg.scatter_add_(0, row, torch.ones(row.size(0), device=device))
        deg.scatter_add_(0, col, torch.ones(col.size(0), device=device))
        
        # Avoid division by zero
        deg = torch.clamp(deg, min=1e-6)
        
        # Compute normalized Laplacian: L = I - D^(-1/2) A D^(-1/2)
        deg_inv_sqrt = deg.pow(-0.5)
        
        # Create adjacency matrix
        adj = torch.zeros(num_nodes, num_nodes, device=device)
        adj[row, col] = 1.0
        adj[col, row] = 1.0  # Make symmetric
        
        # Normalize adjacency matrix
        deg_matrix = torch.diag(deg_inv_sqrt)
        normalized_adj = deg_matrix @ adj @ deg_matrix
        
        # Compute Laplacian
        identity = torch.eye(num_nodes, device=device)
        laplacian = identity - normalized_adj
        
        return laplacian
    
    def eigendecomposition(self, laplacian: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute eigendecomposition of the Laplacian matrix.
        
        Args:
            laplacian: Laplacian matrix [num_nodes, num_nodes]
            
        Returns:
            eigenvals: Eigenvalues [num_eigenvectors]
            eigenvecs: Eigenvectors [num_nodes, num_eigenvectors]
        """
        try:
            # Use symmetric eigendecomposition for better numerical stability
            eigenvals, eigenvecs = torch.linalg.eigh(laplacian)
            
            # Sort by eigenvalues (ascending order)
            sorted_indices = torch.argsort(eigenvals)
            eigenvals = eigenvals[sorted_indices]
            eigenvecs = eigenvecs[:, sorted_indices]
            
            # Take only the first k eigenvectors (lowest frequencies)
            k = min(self.num_eigenvectors, eigenvals.size(0))
            eigenvals = eigenvals[:k]
            eigenvecs = eigenvecs[:, :k]
            
            return eigenvals, eigenvecs
            
        except Exception as e:
            # Fallback to random initialization if eigendecomposition fails
            print(f"Warning: Eigendecomposition failed ({e}), using random initialization")
            num_nodes = laplacian.size(0)
            k = min(self.num_eigenvectors, num_nodes)
            
            eigenvals = torch.linspace(0, 2, k, device=laplacian.device)
            eigenvecs = torch.randn(num_nodes, k, device=laplacian.device)
            eigenvecs = F.normalize(eigenvecs, dim=0)
            
            return eigenvals, eigenvecs
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        return_spectral_coords: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Forward pass of Graph Fourier Transform.
        
        Args:
            x: Node features [num_nodes, feature_dim]
            edge_index: Edge connectivity [2, num_edges]
            return_spectral_coords: Whether to return spectral coordinates
            
        Returns:
            spectral_features: Spectral domain features [num_eigenvectors, feature_dim]
            spectral_coords: Spectral coordinates (optional) [num_nodes, num_eigenvectors]
            eigenvals: Eigenvalues [num_eigenvectors]
            eigenvecs: Eigenvectors [num_nodes, num_eigenvectors]
        """
        num_nodes = x.size(0)
        
        # Compute Laplacian matrix
        laplacian = self.compute_laplacian(edge_index, num_nodes)
        
        # Compute eigendecomposition
        eigenvals, eigenvecs = self.eigendecomposition(laplacian)
        
        # Transform to spectral domain: F = U^T * X
        spectral_features = eigenvecs.T @ x  # [num_eigenvectors, feature_dim]
        
        # Optionally return spectral coordinates
        spectral_coords = None
        if return_spectral_coords:
            spectral_coords = eigenvecs  # [num_nodes, num_eigenvectors]
        
        return spectral_features, spectral_coords, eigenvals, eigenvecs


class SpectralEnergyRecovery(nn.Module):
    """
    Spectral energy recovery module for frequency domain reconstruction.
    
    Learns to recover high-frequency components that are lost during downsampling.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_frequency_bands: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_frequency_bands = num_frequency_bands
        
        # Frequency band analysis network
        self.frequency_analyzer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_frequency_bands)
        )
        
        # Energy recovery networks for each frequency band
        self.energy_recovery_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, input_dim),
                nn.Tanh()  # Bounded output for stability
            ) for _ in range(num_frequency_bands)
        ])
        
        # Spectral filter learning
        self.spectral_filter = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),  # Input: eigenvalue
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Filter coefficient in [0, 1]
        )
        
        # Adaptive weighting for frequency bands
        self.band_weights = nn.Parameter(torch.ones(num_frequency_bands))
        
    def create_frequency_bands(self, eigenvals: torch.Tensor) -> List[torch.Tensor]:
        """
        Create frequency bands based on eigenvalues.
        
        Args:
            eigenvals: Eigenvalues [num_eigenvectors]
            
        Returns:
            List of frequency band masks
        """
        max_eigenval = eigenvals.max()
        min_eigenval = eigenvals.min()
        
        # Create logarithmic frequency bands
        bands = []
        for i in range(self.num_frequency_bands):
            if i == 0:
                # Low frequency band
                threshold = min_eigenval + 0.1 * (max_eigenval - min_eigenval)
                mask = eigenvals <= threshold
            elif i == self.num_frequency_bands - 1:
                # High frequency band
                threshold = min_eigenval + 0.8 * (max_eigenval - min_eigenval)
                mask = eigenvals > threshold
            else:
                # Middle frequency bands
                low_threshold = min_eigenval + (i * 0.7 / (self.num_frequency_bands - 2)) * (max_eigenval - min_eigenval)
                high_threshold = min_eigenval + ((i + 1) * 0.7 / (self.num_frequency_bands - 2)) * (max_eigenval - min_eigenval)
                mask = (eigenvals > low_threshold) & (eigenvals <= high_threshold)
            
            bands.append(mask)
        
        return bands
    
    def forward(
        self,
        spectral_features: torch.Tensor,
        eigenvals: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of spectral energy recovery.
        
        Args:
            spectral_features: Spectral domain features [num_eigenvectors, feature_dim]
            eigenvals: Eigenvalues [num_eigenvectors]
            
        Returns:
            Enhanced spectral features [num_eigenvectors, feature_dim]
        """
        device = spectral_features.device
        num_eigenvectors, feature_dim = spectral_features.shape
        
        # Analyze frequency content
        frequency_analysis = self.frequency_analyzer(spectral_features.mean(dim=0))  # [num_frequency_bands]
        frequency_weights = F.softmax(frequency_analysis, dim=0)
        
        # Create frequency bands
        frequency_bands = self.create_frequency_bands(eigenvals)
        
        # Recover energy for each frequency band
        enhanced_features = spectral_features.clone()
        
        for i, (band_mask, recovery_net) in enumerate(zip(frequency_bands, self.energy_recovery_nets)):
            if band_mask.sum() > 0:  # Check if band has any components
                band_features = spectral_features[band_mask]  # [band_size, feature_dim]
                
                # Recover energy for this band
                recovered_energy = recovery_net(band_features)  # [band_size, feature_dim]
                
                # Apply adaptive weighting
                band_weight = self.band_weights[i] * frequency_weights[i]
                enhanced_features[band_mask] = band_features + band_weight * recovered_energy
        
        # Apply spectral filtering
        eigenval_filters = self.spectral_filter(eigenvals.unsqueeze(-1)).squeeze(-1)  # [num_eigenvectors]
        enhanced_features = enhanced_features * eigenval_filters.unsqueeze(-1)
        
        return enhanced_features


class SpectralReconstructionBranch(nn.Module):
    """
    Complete spectral domain reconstruction branch.
    
    Combines Graph Fourier Transform and Spectral Energy Recovery for
    frequency domain super-resolution reconstruction.
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        hidden_dim: int = 256,
        num_eigenvectors: int = 512,
        num_frequency_bands: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_dim = hidden_dim
        self.num_eigenvectors = num_eigenvectors
        
        # Graph Fourier Transform
        self.gft = GraphFourierTransform(
            num_eigenvectors=num_eigenvectors,
            normalize=True
        )
        
        # Spectral Energy Recovery
        self.energy_recovery = SpectralEnergyRecovery(
            input_dim=input_channels,
            hidden_dim=hidden_dim,
            num_frequency_bands=num_frequency_bands,
            dropout=dropout
        )
        
        # Spectral feature processing
        self.spectral_processor = nn.Sequential(
            nn.Linear(input_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_channels)
        )
        
        # Inverse transform projection
        self.inverse_projection = nn.Sequential(
            nn.Linear(output_channels, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_channels)
        )
        
        # Residual connection weight
        self.residual_weight = nn.Parameter(torch.tensor(0.1))
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_num_nodes: Optional[int] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass of spectral reconstruction branch.
        
        Args:
            x: Input node features [num_nodes, input_channels]
            edge_index: Edge connectivity [2, num_edges]
            target_num_nodes: Target number of nodes for upsampling
            
        Returns:
            reconstructed_features: Reconstructed features [num_nodes, output_channels]
            spectral_info: Dictionary containing spectral analysis information
        """
        
        # Forward Graph Fourier Transform
        spectral_features, spectral_coords, eigenvals, eigenvecs = self.gft(
            x, edge_index, return_spectral_coords=True
        )
        
        # Spectral energy recovery
        enhanced_spectral = self.energy_recovery(spectral_features, eigenvals)
        
        # Process spectral features
        processed_spectral = self.spectral_processor(enhanced_spectral)
        
        # Inverse Graph Fourier Transform: X_reconstructed = U * F_processed
        reconstructed_features = eigenvecs @ processed_spectral
        
        # Apply inverse projection
        reconstructed_features = self.inverse_projection(reconstructed_features)
        
        # Residual connection with input
        if reconstructed_features.shape == x.shape:
            reconstructed_features = reconstructed_features + self.residual_weight * x
        
        # Prepare spectral information for analysis
        spectral_info = {
            'eigenvals': eigenvals,
            'eigenvecs': eigenvecs,
            'spectral_features': spectral_features,
            'enhanced_spectral': enhanced_spectral,
            'spectral_coords': spectral_coords
        }
        
        return reconstructed_features, spectral_info


class ChebyshevSpectralConv(nn.Module):
    """
    Chebyshev spectral convolution for efficient spectral filtering.
    
    Uses Chebyshev polynomial approximation to avoid explicit eigendecomposition.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int = 10,  # Order of Chebyshev polynomial
        bias: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        
        # Learnable Chebyshev coefficients
        self.weight = nn.Parameter(torch.randn(K, in_channels, out_channels))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def chebyshev_basis(self, laplacian: torch.Tensor, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Compute Chebyshev polynomial basis.
        
        Args:
            laplacian: Normalized Laplacian matrix
            x: Input features
            
        Returns:
            List of Chebyshev basis functions applied to x
        """
        # Rescale Laplacian to [-1, 1]
        max_eigenval = 2.0  # Theoretical maximum for normalized Laplacian
        scaled_laplacian = (2.0 / max_eigenval) * laplacian - torch.eye(
            laplacian.size(0), device=laplacian.device
        )
        
        # Compute Chebyshev polynomials
        basis = []
        
        # T_0(L) = I
        basis.append(x)
        
        if self.K > 1:
            # T_1(L) = L
            basis.append(scaled_laplacian @ x)
        
        # T_k(L) = 2L * T_{k-1}(L) - T_{k-2}(L)
        for k in range(2, self.K):
            basis.append(2 * (scaled_laplacian @ basis[k-1]) - basis[k-2])
        
        return basis
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of Chebyshev spectral convolution.
        
        Args:
            x: Input features [num_nodes, in_channels]
            edge_index: Edge connectivity [2, num_edges]
            
        Returns:
            Output features [num_nodes, out_channels]
        """
        num_nodes = x.size(0)
        
        # Compute Laplacian (reuse from GFT)
        gft_temp = GraphFourierTransform()
        laplacian = gft_temp.compute_laplacian(edge_index, num_nodes)
        
        # Compute Chebyshev basis
        basis = self.chebyshev_basis(laplacian, x)
        
        # Apply learnable weights
        out = torch.zeros(num_nodes, self.out_channels, device=x.device)
        
        for k in range(self.K):
            if k < len(basis):
                out += basis[k] @ self.weight[k]
        
        if self.bias is not None:
            out += self.bias
        
        return out


def create_spectral_branch(config: dict) -> SpectralReconstructionBranch:
    """
    Factory function to create spectral reconstruction branch from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured SpectralReconstructionBranch instance
    """
    
    return SpectralReconstructionBranch(
        input_channels=config.get('input_channels', 2),
        output_channels=config.get('output_channels', 2),
        hidden_dim=config.get('hidden_dim', 256),
        num_eigenvectors=config.get('num_eigenvectors', 512),
        num_frequency_bands=config.get('num_frequency_bands', 8),
        dropout=config.get('dropout', 0.1)
    )


# Example usage and testing
if __name__ == "__main__":
    # Test the spectral reconstruction branch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create test data
    num_nodes = 1000
    input_channels = 2
    output_channels = 2
    
    # Create spectral branch
    spectral_branch = SpectralReconstructionBranch(
        input_channels=input_channels,
        output_channels=output_channels,
        hidden_dim=128,
        num_eigenvectors=256
    ).to(device)
    
    # Test forward pass
    x = torch.randn(num_nodes, input_channels).to(device)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 3)).to(device)
    
    with torch.no_grad():
        output, spectral_info = spectral_branch(x, edge_index)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of eigenvalues: {spectral_info['eigenvals'].shape[0]}")
    print(f"Spectral features shape: {spectral_info['spectral_features'].shape}")
    print(f"Network parameters: {sum(p.numel() for p in spectral_branch.parameters()):,}")
    print("Spectral reconstruction branch test completed successfully!")