"""
Mathematical utility functions for graph operations.
"""

import torch
import numpy as np
from typing import Tuple, Optional
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def compute_laplacian(edge_index: torch.Tensor, 
                     num_nodes: int,
                     edge_weight: Optional[torch.Tensor] = None,
                     normalization: str = 'sym') -> torch.Tensor:
    """
    Compute graph Laplacian matrix.
    
    Args:
        edge_index: Edge connectivity [2, E]
        num_nodes: Number of nodes
        edge_weight: Optional edge weights [E]
        normalization: Type of normalization ('sym', 'rw', 'none')
        
    Returns:
        Laplacian matrix [N, N]
    """
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1])
    
    row, col = edge_index[0], edge_index[1]
    
    # Compute degree
    deg = torch.zeros(num_nodes, dtype=edge_weight.dtype, device=edge_weight.device)
    deg.scatter_add_(0, row, edge_weight)
    deg.scatter_add_(0, col, edge_weight)
    
    if normalization == 'sym':
        # Symmetric normalization: D^(-1/2) L D^(-1/2)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
        
        # Create normalized Laplacian
        edge_weight_norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        
        # L = I - D^(-1/2) A D^(-1/2)
        laplacian_indices = torch.cat([
            edge_index,
            torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)])
        ], dim=1)
        
        laplacian_values = torch.cat([
            -edge_weight_norm,
            torch.ones(num_nodes)
        ])
        
    elif normalization == 'rw':
        # Random walk normalization: D^(-1) L
        deg_inv = deg.pow(-1)
        deg_inv.masked_fill_(deg_inv == float('inf'), 0)
        
        edge_weight_norm = deg_inv[row] * edge_weight
        
        laplacian_indices = torch.cat([
            edge_index,
            torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)])
        ], dim=1)
        
        laplacian_values = torch.cat([
            -edge_weight_norm,
            torch.ones(num_nodes)
        ])
        
    else:  # normalization == 'none'
        # Combinatorial Laplacian: L = D - A
        laplacian_indices = torch.cat([
            edge_index,
            torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)])
        ], dim=1)
        
        laplacian_values = torch.cat([
            -edge_weight,
            deg
        ])
    
    laplacian = torch.sparse_coo_tensor(
        laplacian_indices, laplacian_values, (num_nodes, num_nodes)
    ).coalesce()
    
    return laplacian.to_dense()


def spectral_decomposition(laplacian: torch.Tensor, 
                          k: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute spectral decomposition of Laplacian matrix.
    
    Args:
        laplacian: Laplacian matrix [N, N]
        k: Number of eigenvectors to compute
        
    Returns:
        Tuple of (eigenvalues, eigenvectors)
    """
    try:
        # Convert to numpy for scipy
        L_np = laplacian.detach().cpu().numpy()
        
        # Ensure k is valid
        n = L_np.shape[0]
        k = min(k, n - 2) if n > 2 else 1
        
        # Compute k smallest eigenvalues and eigenvectors
        eigenvals, eigenvecs = eigsh(L_np, k=k, which='SM', tol=1e-6)
        
        # Convert back to tensors
        eigenvals = torch.from_numpy(eigenvals).float()
        eigenvecs = torch.from_numpy(eigenvecs).float()
        
        # Move to same device as input
        eigenvals = eigenvals.to(laplacian.device)
        eigenvecs = eigenvecs.to(laplacian.device)
        
        return eigenvals, eigenvecs
        
    except Exception as e:
        # Fallback to identity if decomposition fails
        n = laplacian.shape[0]
        k = min(k, n)
        eigenvals = torch.zeros(k, device=laplacian.device)
        eigenvecs = torch.eye(n, device=laplacian.device)[:, :k]
        return eigenvals, eigenvecs


def graph_fourier_transform(x: torch.Tensor, eigenvecs: torch.Tensor) -> torch.Tensor:
    """
    Compute graph Fourier transform.
    
    Args:
        x: Graph signal [N, F]
        eigenvecs: Laplacian eigenvectors [N, K]
        
    Returns:
        Fourier coefficients [K, F]
    """
    return torch.matmul(eigenvecs.T, x)


def inverse_graph_fourier_transform(x_hat: torch.Tensor, eigenvecs: torch.Tensor) -> torch.Tensor:
    """
    Compute inverse graph Fourier transform.
    
    Args:
        x_hat: Fourier coefficients [K, F]
        eigenvecs: Laplacian eigenvectors [N, K]
        
    Returns:
        Graph signal [N, F]
    """
    return torch.matmul(eigenvecs, x_hat)


def chebyshev_polynomials(x: torch.Tensor, order: int) -> torch.Tensor:
    """
    Compute Chebyshev polynomials up to given order.
    
    Args:
        x: Input tensor
        order: Maximum order of polynomials
        
    Returns:
        Chebyshev polynomials [order+1, ...] + x.shape
    """
    if order == 0:
        return torch.ones_like(x).unsqueeze(0)
    elif order == 1:
        return torch.stack([torch.ones_like(x), x])
    
    # Initialize with T_0 and T_1
    polys = [torch.ones_like(x), x]
    
    # Compute higher order polynomials using recurrence relation
    # T_n(x) = 2x * T_{n-1}(x) - T_{n-2}(x)
    for i in range(2, order + 1):
        poly_i = 2 * x * polys[i-1] - polys[i-2]
        polys.append(poly_i)
    
    return torch.stack(polys)


def compute_divergence(velocity: torch.Tensor, 
                      edge_index: torch.Tensor,
                      edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Compute divergence of velocity field on graph.
    
    Args:
        velocity: Velocity field [N, 3]
        edge_index: Edge connectivity [2, E]
        edge_weight: Optional edge weights [E]
        
    Returns:
        Divergence at each node [N]
    """
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1])
    
    row, col = edge_index[0], edge_index[1]
    
    # Compute velocity differences along edges
    vel_diff = velocity[col] - velocity[row]  # [E, 3]
    
    # Weight by edge weights
    weighted_diff = vel_diff * edge_weight.unsqueeze(1)  # [E, 3]
    
    # Sum contributions for each node
    divergence = torch.zeros(velocity.shape[0], device=velocity.device)
    divergence.scatter_add_(0, row, weighted_diff.sum(dim=1))
    
    return divergence


def compute_vorticity(velocity: torch.Tensor,
                     edge_index: torch.Tensor,
                     edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Compute vorticity (curl) of velocity field on graph.
    
    Args:
        velocity: Velocity field [N, 3]
        edge_index: Edge connectivity [2, E]
        edge_weight: Optional edge weights [E]
        
    Returns:
        Vorticity magnitude at each node [N]
    """
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1])
    
    row, col = edge_index[0], edge_index[1]
    
    # Compute velocity differences along edges
    vel_diff = velocity[col] - velocity[row]  # [E, 3]
    
    # Approximate curl using cross product (simplified for 2D-like flow)
    # This is a simplified approximation - full 3D curl requires more complex computation
    curl_z = vel_diff[:, 1] - vel_diff[:, 0]  # Simplified curl in z-direction
    
    # Weight by edge weights
    weighted_curl = curl_z * edge_weight
    
    # Sum contributions for each node
    vorticity = torch.zeros(velocity.shape[0], device=velocity.device)
    vorticity.scatter_add_(0, row, weighted_curl.abs())
    
    return vorticity


def normalize_tensor(x: torch.Tensor, dim: int = 0, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalize tensor to zero mean and unit variance.
    
    Args:
        x: Input tensor
        dim: Dimension along which to normalize
        eps: Small constant for numerical stability
        
    Returns:
        Normalized tensor
    """
    mean = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True)
    std = torch.where(std > eps, std, torch.ones_like(std))
    return (x - mean) / std


def normalize_features(features: torch.Tensor, method: str = 'standard') -> torch.Tensor:
    """
    Normalize node features using different methods.
    
    Args:
        features: Node features [N, F]
        method: Normalization method ('standard', 'minmax', 'l2')
        
    Returns:
        Normalized features
    """
    if method == 'standard':
        return normalize_tensor(features, dim=0)
    elif method == 'minmax':
        min_vals = features.min(dim=0, keepdim=True)[0]
        max_vals = features.max(dim=0, keepdim=True)[0]
        range_vals = max_vals - min_vals
        range_vals = torch.where(range_vals > 1e-8, range_vals, torch.ones_like(range_vals))
        return (features - min_vals) / range_vals
    elif method == 'l2':
        return torch.nn.functional.normalize(features, p=2, dim=1)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def compute_graph_statistics(graph_data) -> dict:
    """
    Compute various statistics of a graph.
    
    Args:
        graph_data: FluidGraphData object
        
    Returns:
        Dictionary of graph statistics
    """
    num_nodes = graph_data.num_nodes
    num_edges = graph_data.num_edges
    
    # Compute degree statistics
    row, col = graph_data.edges[0], graph_data.edges[1]
    degrees = torch.zeros(num_nodes, dtype=torch.long)
    degrees.scatter_add_(0, row, torch.ones_like(row))
    degrees.scatter_add_(0, col, torch.ones_like(col))
    
    stats = {
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'avg_degree': degrees.float().mean().item(),
        'max_degree': degrees.max().item(),
        'min_degree': degrees.min().item(),
        'degree_std': degrees.float().std().item(),
    }
    
    # Feature statistics
    if graph_data.features is not None:
        features = graph_data.features
        stats.update({
            'num_features': features.shape[1],
            'feature_mean': features.mean().item(),
            'feature_std': features.std().item(),
            'feature_min': features.min().item(),
            'feature_max': features.max().item(),
        })
    
    # Physical quantity statistics
    if graph_data.velocity is not None:
        vel = graph_data.velocity
        vel_magnitude = torch.norm(vel, dim=1)
        stats.update({
            'velocity_mean': vel_magnitude.mean().item(),
            'velocity_max': vel_magnitude.max().item(),
            'velocity_std': vel_magnitude.std().item(),
        })
    
    if graph_data.pressure is not None:
        pressure = graph_data.pressure.squeeze()
        stats.update({
            'pressure_mean': pressure.mean().item(),
            'pressure_std': pressure.std().item(),
            'pressure_min': pressure.min().item(),
            'pressure_max': pressure.max().item(),
        })
    
    return stats