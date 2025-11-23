"""
Graph construction from mesh data and PLT files.

This module provides functionality to construct graph representations
from mesh data, including connectivity-based and coordinate-based graph construction.
"""

from typing import Optional, Tuple, Dict, Any, List
import torch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import networkx as nx

from .structures import FluidGraphData, GraphConstructionError
from .parser import PLTDataParser
from ..utils.logging import LoggerMixin
from ..utils.math_utils import compute_laplacian, spectral_decomposition


class GraphBuilder(LoggerMixin):
    """
    Builder class for constructing graph representations from mesh data and PLT files.
    
    This class supports:
    - Building graphs from PLT files directly
    - Building graphs from node coordinates and connectivity
    - Computing spectral features (Laplacian eigendecomposition)
    - Extracting physical quantities from flow field data
    """
    
    def __init__(self, 
                 k_neighbors: int = 8,
                 edge_threshold: float = 0.1,
                 normalize_features: bool = True,
                 compute_spectral: bool = True,
                 max_eigenvalues: int = 100):
        """
        Initialize GraphBuilder.
        
        Args:
            k_neighbors: Number of nearest neighbors for coordinate-based edges
            edge_threshold: Distance threshold for edge creation
            normalize_features: Whether to normalize node features
            compute_spectral: Whether to compute spectral decomposition
            max_eigenvalues: Maximum number of eigenvalues to compute
        """
        self.k_neighbors = k_neighbors
        self.edge_threshold = edge_threshold
        self.normalize_features = normalize_features
        self.compute_spectral = compute_spectral
        self.max_eigenvalues = max_eigenvalues
        
    def build_graph_from_plt(self, plt_file_path: str, 
                            variable_mapping: Optional[Dict[str, str]] = None) -> FluidGraphData:
        """
        Build graph directly from PLT file.
        
        Args:
            plt_file_path: Path to PLT file
            variable_mapping: Optional mapping of variable names to standard names
            
        Returns:
            FluidGraphData object
            
        Raises:
            GraphConstructionError: If graph construction fails
        """
        try:
            self.logger.info(f"Building graph from PLT file: {plt_file_path}")
            
            # Parse PLT file
            parser = PLTDataParser()
            plt_data = parser.parse_plt_file(plt_file_path)
            
            # Extract data
            nodes = plt_data['nodes']
            features = plt_data['features']
            connectivity = plt_data['connectivity']
            variables = plt_data['file_info'].variables
            
            # Build graph with connectivity information
            return self.build_graph(nodes, features, connectivity, variables, variable_mapping)
            
        except Exception as e:
            raise GraphConstructionError(f"Failed to build graph from PLT file: {str(e)}")
    
    def build_graph(self, 
                   nodes: np.ndarray,
                   features: np.ndarray,
                   connectivity: Optional[np.ndarray] = None,
                   variable_names: Optional[List[str]] = None,
                   variable_mapping: Optional[Dict[str, str]] = None) -> FluidGraphData:
        """
        Build graph from node coordinates and features.
        
        Args:
            nodes: Node coordinates [N, 3]
            features: Node features [N, F]
            connectivity: Optional connectivity matrix [E, nodes_per_element]
            variable_names: Names of variables in features
            variable_mapping: Optional mapping of variable names to standard names
            
        Returns:
            FluidGraphData object
            
        Raises:
            GraphConstructionError: If graph construction fails
        """
        try:
            self.logger.info(f"Building graph with {nodes.shape[0]} nodes")
            
            # Convert to tensors
            nodes_tensor = torch.from_numpy(nodes).float()
            features_tensor = torch.from_numpy(features).float() if features.size > 0 else torch.zeros((nodes.shape[0], 0))
            
            # Normalize features if requested
            if self.normalize_features and features_tensor.shape[1] > 0:
                features_tensor = self._normalize_features(features_tensor)
            
            # Build edges from connectivity or coordinates
            if connectivity is not None and connectivity.size > 0:
                edges, edge_weights = self._build_edges_from_connectivity(nodes_tensor, connectivity)
            else:
                edges, edge_weights = self._build_edges_from_coordinates(nodes_tensor)
            
            # Compute Laplacian and spectral decomposition
            laplacian = None
            eigenvals = None
            eigenvecs = None
            
            if self.compute_spectral:
                laplacian = compute_laplacian(edges, nodes_tensor.shape[0])
                eigenvals, eigenvecs = spectral_decomposition(laplacian, k=self.max_eigenvalues)
            
            # Extract physical quantities
            velocity, pressure, temperature = self._extract_physical_quantities(
                features_tensor, variable_names, variable_mapping
            )
            
            # Create graph data
            graph_data = FluidGraphData(
                nodes=nodes_tensor,
                features=features_tensor,
                edges=edges,
                edge_weights=edge_weights,
                laplacian_matrix=laplacian,
                eigenvalues=eigenvals,
                eigenvectors=eigenvecs,
                velocity=velocity,
                pressure=pressure,
                temperature=temperature,
                resolution_level=0,
                original_size=nodes_tensor.shape[0],
                downsample_ratio=1.0,
                metadata={
                    'variable_names': variable_names,
                    'variable_mapping': variable_mapping,
                    'num_nodes': nodes_tensor.shape[0],
                    'num_edges': edges.shape[1],
                    'num_features': features_tensor.shape[1]
                }
            )
            
            self.logger.info(f"Graph built successfully: {graph_data.num_nodes} nodes, {graph_data.num_edges} edges")
            return graph_data
            
        except Exception as e:
            raise GraphConstructionError(f"Failed to build graph: {str(e)}")
    
    def _build_edges_from_connectivity(self, nodes: torch.Tensor, 
                                      connectivity: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edges from mesh connectivity information.
        
        Args:
            nodes: Node coordinates [N, 3]
            connectivity: Connectivity matrix [E, nodes_per_element]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        edges_list = []
        
        # Extract edges from elements (triangles/tetrahedra)
        for element in connectivity:
            # Remove padding (-1 values) and get valid nodes
            valid_nodes = element[element >= 0]
            
            if len(valid_nodes) >= 3:  # Triangle or higher order element
                # Create edges between all pairs of nodes in the element
                for i in range(len(valid_nodes)):
                    for j in range(i + 1, len(valid_nodes)):
                        node_i, node_j = valid_nodes[i], valid_nodes[j]
                        edges_list.append([node_i, node_j])
                        edges_list.append([node_j, node_i])  # Bidirectional
        
        if not edges_list:
            self.logger.warning("No valid edges found in connectivity, falling back to coordinate-based edges")
            return self._build_edges_from_coordinates(nodes)
        
        # Convert to tensor and remove duplicates
        edges_array = np.array(edges_list)
        edges_tensor = torch.from_numpy(edges_array.T).long()
        
        # Remove duplicate edges
        edges_tensor = torch.unique(edges_tensor, dim=1)
        
        # Compute edge weights
        edge_weights = self._compute_edge_weights(nodes, edges_tensor)
        
        return edges_tensor, edge_weights
    
    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize features to zero mean and unit variance."""
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        return (features - mean) / std
    
    def _build_edges_from_coordinates(self, nodes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edges based on spatial proximity using k-nearest neighbors.
        
        Args:
            nodes: Node coordinates [N, 3]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        num_nodes = nodes.shape[0]
        
        # For large graphs, use a more efficient approach
        if num_nodes > 10000:
            return self._build_edges_efficient(nodes)
        
        # Compute pairwise distances
        dist_matrix = torch.cdist(nodes, nodes)
        
        # Find k-nearest neighbors for each node
        k = min(self.k_neighbors, num_nodes - 1)
        _, indices = torch.topk(dist_matrix, k=k + 1, largest=False, dim=1)
        indices = indices[:, 1:]  # Remove self-loops
        
        # Create edge list
        source_nodes = torch.arange(num_nodes).unsqueeze(1).repeat(1, k)
        target_nodes = indices
        
        # Flatten and create bidirectional edges
        source_flat = source_nodes.flatten()
        target_flat = target_nodes.flatten()
        
        # Create bidirectional edges
        edge_index = torch.stack([
            torch.cat([source_flat, target_flat]),
            torch.cat([target_flat, source_flat])
        ])
        
        # Remove duplicate edges
        edge_index = torch.unique(edge_index, dim=1)
        
        # Compute edge weights (inverse distance)
        edge_weights = self._compute_edge_weights(nodes, edge_index)
        
        return edge_index, edge_weights
    
    def _build_edges_efficient(self, nodes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edges efficiently for large graphs using spatial partitioning.
        
        Args:
            nodes: Node coordinates [N, 3]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        num_nodes = nodes.shape[0]
        self.logger.info(f"Building edges efficiently for {num_nodes} nodes")
        
        # Use adaptive threshold based on graph density
        min_coords = nodes.min(dim=0)[0]
        max_coords = nodes.max(dim=0)[0]
        volume = torch.prod(max_coords - min_coords)
        avg_distance = (volume / num_nodes) ** (1/3)
        adaptive_threshold = avg_distance * 2.0  # Adaptive threshold
        
        # Use a more efficient sampling approach for very large graphs
        if num_nodes > 20000:
            return self._build_edges_sampling(nodes, adaptive_threshold)
        
        # Create spatial hash for efficiency
        grid_size = max(10, int(np.cbrt(num_nodes / 50)))
        
        # Normalize coordinates to [0, grid_size-1]
        normalized_coords = (nodes - min_coords) / (max_coords - min_coords + 1e-8) * (grid_size - 1)
        grid_coords = normalized_coords.long()
        grid_coords = torch.clamp(grid_coords, 0, grid_size - 1)
        
        # Create spatial hash
        spatial_hash = {}
        for i in range(num_nodes):
            key = tuple(grid_coords[i].tolist())
            if key not in spatial_hash:
                spatial_hash[key] = []
            spatial_hash[key].append(i)
        
        # Build edges efficiently
        edges_list = []
        processed = set()
        
        for key, node_indices in spatial_hash.items():
            # Check current cell and neighboring cells
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        neighbor_key = (key[0] + dx, key[1] + dy, key[2] + dz)
                        
                        # Check bounds
                        if all(0 <= neighbor_key[i] < grid_size for i in range(3)):
                            if neighbor_key in spatial_hash:
                                neighbor_indices = spatial_hash[neighbor_key]
                                
                                # Add edges between nodes in these cells
                                for i in node_indices:
                                    for j in neighbor_indices:
                                        if i < j and (i, j) not in processed:  # Avoid duplicates
                                            dist = torch.norm(nodes[i] - nodes[j])
                                            if dist < adaptive_threshold:
                                                edges_list.append([i, j])
                                                edges_list.append([j, i])  # Bidirectional
                                                processed.add((i, j))
        
        if not edges_list:
            self.logger.warning("Efficient edge building failed, using fallback")
            return self._build_edges_sampling(nodes, adaptive_threshold)
        
        # Convert to tensor
        edges_array = np.array(edges_list)
        edge_index = torch.from_numpy(edges_array.T).long()
        
        # Compute edge weights
        edge_weights = self._compute_edge_weights(nodes, edge_index)
        
        self.logger.info(f"Built {edge_index.shape[1]} edges efficiently")
        return edge_index, edge_weights
    
    def _build_edges_sampling(self, nodes: torch.Tensor, threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build edges using random sampling for very large graphs.
        
        Args:
            nodes: Node coordinates [N, 3]
            threshold: Distance threshold
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        num_nodes = nodes.shape[0]
        self.logger.info(f"Using sampling approach for {num_nodes} nodes")
        
        edges_list = []
        sample_size = min(self.k_neighbors * 2, 50)  # Limit sampling
        
        for i in range(num_nodes):
            # Sample random nodes to check
            if num_nodes > sample_size:
                candidates = torch.randperm(num_nodes)[:sample_size]
            else:
                candidates = torch.arange(num_nodes)
            
            # Remove self
            candidates = candidates[candidates != i]
            
            # Compute distances to candidates
            distances = torch.norm(nodes[candidates] - nodes[i], dim=1)
            
            # Find k nearest within threshold
            valid_mask = distances < threshold
            if valid_mask.sum() > 0:
                valid_candidates = candidates[valid_mask]
                valid_distances = distances[valid_mask]
                
                # Take k nearest
                k = min(self.k_neighbors, len(valid_candidates))
                _, indices = torch.topk(valid_distances, k=k, largest=False)
                
                for idx in indices:
                    j = valid_candidates[idx].item()
                    edges_list.append([i, j])
        
        if not edges_list:
            # Final fallback - connect each node to its immediate neighbors
            self.logger.warning("Sampling failed, using minimal connectivity")
            for i in range(min(num_nodes - 1, 1000)):  # Limit for safety
                edges_list.append([i, i + 1])
                edges_list.append([i + 1, i])
        
        # Convert to tensor
        edges_array = np.array(edges_list)
        edge_index = torch.from_numpy(edges_array.T).long()
        
        # Remove duplicates
        edge_index = torch.unique(edge_index, dim=1)
        
        # Compute edge weights
        edge_weights = self._compute_edge_weights(nodes, edge_index)
        
        self.logger.info(f"Built {edge_index.shape[1]} edges using sampling")
        return edge_index, edge_weights
    
    def _build_edges_simple_knn(self, nodes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simple k-NN edge building for fallback.
        
        Args:
            nodes: Node coordinates [N, 3]
            
        Returns:
            Tuple of (edge_index, edge_weights)
        """
        num_nodes = nodes.shape[0]
        k = min(self.k_neighbors, num_nodes - 1)
        
        edges_list = []
        
        # For each node, find k nearest neighbors
        for i in range(num_nodes):
            distances = torch.norm(nodes - nodes[i], dim=1)
            _, indices = torch.topk(distances, k=k + 1, largest=False)
            indices = indices[1:]  # Remove self
            
            for j in indices:
                edges_list.append([i, j.item()])
        
        # Convert to tensor
        edges_array = np.array(edges_list)
        edge_index = torch.from_numpy(edges_array.T).long()
        
        # Compute edge weights
        edge_weights = self._compute_edge_weights(nodes, edge_index)
        
        return edge_index, edge_weights
    
    def _compute_edge_weights(self, nodes: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """
        Compute edge weights based on Euclidean distance.
        
        Args:
            nodes: Node coordinates [N, 3]
            edges: Edge connectivity [2, E]
            
        Returns:
            Edge weights [E]
        """
        source_nodes = nodes[edges[0]]
        target_nodes = nodes[edges[1]]
        distances = torch.norm(source_nodes - target_nodes, dim=1)
        weights = 1.0 / (distances + 1e-8)
        return weights
    
    def _extract_physical_quantities(self, features: torch.Tensor,
                                   variable_names: Optional[List[str]] = None,
                                   variable_mapping: Optional[Dict[str, str]] = None) -> Tuple[Optional[torch.Tensor], 
                                                                                              Optional[torch.Tensor], 
                                                                                              Optional[torch.Tensor]]:
        """
        Extract physical quantities from features based on variable names.
        
        Args:
            features: Node features [N, F]
            variable_names: Names of variables in features
            variable_mapping: Optional mapping of variable names to standard names
            
        Returns:
            Tuple of (velocity, pressure, temperature)
        """
        if features.shape[1] == 0 or variable_names is None:
            return None, None, None
        
        # Apply variable mapping if provided
        if variable_mapping:
            mapped_names = [variable_mapping.get(name, name) for name in variable_names]
        else:
            mapped_names = variable_names
        
        # Skip coordinate variables (X, Y, Z) - they are not in features array
        # Features array only contains non-coordinate variables
        coord_vars = ['X', 'Y', 'Z']
        non_coord_vars = [name for name in mapped_names if name not in coord_vars]
        feature_vars = [(i, name) for i, name in enumerate(non_coord_vars)]
        
        velocity = None
        pressure = None
        temperature = None
        
        # Extract known physical quantities
        for i, var_name in feature_vars:
            if i >= features.shape[1]:
                break
                
            var_upper = var_name.upper()
            
            # Extract pressure
            if var_upper in ['P', 'PRESSURE', 'PRESS']:
                pressure = features[:, i:i+1]
            
            # Extract temperature
            elif var_upper in ['T', 'TEMPERATURE', 'TEMP']:
                temperature = features[:, i:i+1]
            
            # Extract velocity components
            elif var_upper in ['U', 'VX', 'VELOCITY_X']:
                if velocity is None:
                    velocity = torch.zeros(features.shape[0], 3)
                velocity[:, 0] = features[:, i]
            elif var_upper in ['V', 'VY', 'VELOCITY_Y']:
                if velocity is None:
                    velocity = torch.zeros(features.shape[0], 3)
                velocity[:, 1] = features[:, i]
            elif var_upper in ['W', 'VZ', 'VELOCITY_Z']:
                if velocity is None:
                    velocity = torch.zeros(features.shape[0], 3)
                velocity[:, 2] = features[:, i]
        
        return velocity, pressure, temperature
    
    def get_graph_statistics(self, graph_data: FluidGraphData) -> Dict[str, Any]:
        """
        Compute statistics of the constructed graph.
        
        Args:
            graph_data: FluidGraphData object
            
        Returns:
            Dictionary of graph statistics
        """
        stats = {
            'num_nodes': graph_data.num_nodes,
            'num_edges': graph_data.num_edges,
            'num_features': graph_data.num_features,
        }
        
        # Degree statistics
        if graph_data.edges is not None:
            row, col = graph_data.edges[0], graph_data.edges[1]
            degrees = torch.zeros(graph_data.num_nodes, dtype=torch.long)
            degrees.scatter_add_(0, row, torch.ones_like(row))
            
            stats.update({
                'avg_degree': degrees.float().mean().item(),
                'max_degree': degrees.max().item(),
                'min_degree': degrees.min().item(),
                'degree_std': degrees.float().std().item(),
            })
        
        # Feature statistics
        if graph_data.features is not None and graph_data.features.shape[1] > 0:
            features = graph_data.features
            stats.update({
                'feature_mean': features.mean().item(),
                'feature_std': features.std().item(),
                'feature_min': features.min().item(),
                'feature_max': features.max().item(),
            })
        
        # Physical quantity statistics
        if graph_data.pressure is not None:
            pressure = graph_data.pressure.squeeze()
            stats.update({
                'pressure_mean': pressure.mean().item(),
                'pressure_std': pressure.std().item(),
                'pressure_min': pressure.min().item(),
                'pressure_max': pressure.max().item(),
            })
        
        if graph_data.temperature is not None:
            temperature = graph_data.temperature.squeeze()
            stats.update({
                'temperature_mean': temperature.mean().item(),
                'temperature_std': temperature.std().item(),
                'temperature_min': temperature.min().item(),
                'temperature_max': temperature.max().item(),
            })
        
        if graph_data.velocity is not None:
            vel_magnitude = torch.norm(graph_data.velocity, dim=1)
            stats.update({
                'velocity_mean': vel_magnitude.mean().item(),
                'velocity_max': vel_magnitude.max().item(),
                'velocity_std': vel_magnitude.std().item(),
            })
        
        # Spectral statistics
        if graph_data.eigenvalues is not None:
            stats.update({
                'num_eigenvalues': graph_data.eigenvalues.shape[0],
                'spectral_gap': (graph_data.eigenvalues[1] - graph_data.eigenvalues[0]).item() if graph_data.eigenvalues.shape[0] > 1 else 0.0,
                'max_eigenvalue': graph_data.eigenvalues.max().item(),
            })
        
        return stats