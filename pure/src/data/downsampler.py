"""
Multi-scale downsampling algorithms for graph data.

This module implements various downsampling strategies:
- Topological downsampling (graph pooling methods)
- Geometric downsampling (spatial sampling)
- Spectral downsampling (frequency domain filtering)
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import networkx as nx

from .structures import FluidGraphData, GraphConstructionError
from .graph_builder import GraphBuilder
from ..utils import LoggerMixin
from ..utils.math_utils import compute_laplacian, spectral_decomposition


class MultiScaleDownsampler(LoggerMixin):
    """
    Multi-scale downsampling for fluid flow graphs.
    
    Supports multiple downsampling strategies:
    - Topological: Graph pooling (Graclus, DiffPool-inspired)
    - Geometric: Spatial sampling (FPS, K-means)
    - Spectral: Frequency domain filtering
    """
    
    def __init__(self, 
                 preserve_boundary: bool = True,
                 min_nodes: int = 100,
                 max_coarsening_ratio: float = 0.8):
        """
        Initialize downsampler.
        
        Args:
            preserve_boundary: Whether to preserve boundary nodes
            min_nodes: Minimum number of nodes after downsampling
            max_coarsening_ratio: Maximum ratio for single coarsening step
        """
        self.preserve_boundary = preserve_boundary
        self.min_nodes = min_nodes
        self.max_coarsening_ratio = max_coarsening_ratio
        self.graph_builder = GraphBuilder(compute_spectral=False)  # For reconstruction
    
    def topological_downsample(self, graph: FluidGraphData, ratio: float) -> FluidGraphData:
        """
        Topological downsampling using graph pooling methods.
        
        Args:
            graph: Input graph data
            ratio: Downsampling ratio (0 < ratio < 1)
            
        Returns:
            Downsampled graph
        """
        self.logger.info(f"Topological downsampling with ratio {ratio}")
        
        if ratio >= 1.0 or ratio <= 0.0:
            raise ValueError(f"Invalid downsampling ratio: {ratio}")
        
        target_nodes = max(int(graph.num_nodes * ratio), self.min_nodes)
        
        # Use Graclus-inspired clustering for topological downsampling
        cluster_assignments = self._graclus_clustering(graph, target_nodes)
        
        # Create coarsened graph
        coarsened_graph = self._create_coarsened_graph(graph, cluster_assignments, target_nodes)
        
        # Update metadata
        coarsened_graph.resolution_level = graph.resolution_level + 1
        coarsened_graph.original_size = graph.original_size or graph.num_nodes
        coarsened_graph.downsample_ratio = ratio
        
        self.logger.info(f"Topological downsampling: {graph.num_nodes} -> {coarsened_graph.num_nodes} nodes")
        return coarsened_graph
    
    def geometric_downsample(self, graph: FluidGraphData, ratio: float) -> FluidGraphData:
        """
        Geometric downsampling using spatial sampling methods.
        
        Args:
            graph: Input graph data
            ratio: Downsampling ratio (0 < ratio < 1)
            
        Returns:
            Downsampled graph
        """
        self.logger.info(f"Geometric downsampling with ratio {ratio}")
        
        if ratio >= 1.0 or ratio <= 0.0:
            raise ValueError(f"Invalid downsampling ratio: {ratio}")
        
        target_nodes = max(int(graph.num_nodes * ratio), self.min_nodes)
        
        # Use Farthest Point Sampling (FPS) for geometric downsampling
        selected_indices = self._farthest_point_sampling(graph.nodes, target_nodes)
        
        # Create downsampled graph
        downsampled_graph = self._create_subgraph(graph, selected_indices)
        
        # Update metadata
        downsampled_graph.resolution_level = graph.resolution_level + 1
        downsampled_graph.original_size = graph.original_size or graph.num_nodes
        downsampled_graph.downsample_ratio = ratio
        
        self.logger.info(f"Geometric downsampling: {graph.num_nodes} -> {downsampled_graph.num_nodes} nodes")
        return downsampled_graph
    
    def spectral_downsample(self, graph: FluidGraphData, ratio: float) -> FluidGraphData:
        """
        Spectral downsampling using frequency domain filtering.
        
        Args:
            graph: Input graph data
            ratio: Downsampling ratio (0 < ratio < 1)
            
        Returns:
            Downsampled graph
        """
        self.logger.info(f"Spectral downsampling with ratio {ratio}")
        
        if ratio >= 1.0 or ratio <= 0.0:
            raise ValueError(f"Invalid downsampling ratio: {ratio}")
        
        target_nodes = max(int(graph.num_nodes * ratio), self.min_nodes)
        
        # Compute spectral features if not available
        if graph.eigenvalues is None or graph.eigenvectors is None:
            laplacian = compute_laplacian(graph.edges, graph.num_nodes)
            eigenvals, eigenvecs = spectral_decomposition(laplacian, k=min(100, graph.num_nodes - 2))
        else:
            eigenvals, eigenvecs = graph.eigenvalues, graph.eigenvectors
        
        # Select nodes based on spectral importance
        selected_indices = self._spectral_node_selection(graph, eigenvals, eigenvecs, target_nodes)
        
        # Create downsampled graph
        downsampled_graph = self._create_subgraph(graph, selected_indices)
        
        # Update metadata
        downsampled_graph.resolution_level = graph.resolution_level + 1
        downsampled_graph.original_size = graph.original_size or graph.num_nodes
        downsampled_graph.downsample_ratio = ratio
        
        self.logger.info(f"Spectral downsampling: {graph.num_nodes} -> {downsampled_graph.num_nodes} nodes")
        return downsampled_graph
    
    def generate_multiscale_dataset(self, graph: FluidGraphData, 
                                  ratios: List[float],
                                  methods: List[str] = None) -> List[FluidGraphData]:
        """
        Generate multi-scale dataset with different downsampling ratios.
        
        Args:
            graph: Input high-resolution graph
            ratios: List of downsampling ratios
            methods: List of methods to use ('topological', 'geometric', 'spectral')
            
        Returns:
            List of downsampled graphs
        """
        if methods is None:
            methods = ['topological']
        
        self.logger.info(f"Generating multi-scale dataset with ratios {ratios}")
        
        multiscale_graphs = []
        
        for ratio in ratios:
            for method in methods:
                try:
                    if method == 'topological':
                        downsampled = self.topological_downsample(graph, ratio)
                    elif method == 'geometric':
                        downsampled = self.geometric_downsample(graph, ratio)
                    elif method == 'spectral':
                        downsampled = self.spectral_downsample(graph, ratio)
                    else:
                        self.logger.warning(f"Unknown method: {method}, skipping")
                        continue
                    
                    # Add method info to metadata
                    if downsampled.metadata is None:
                        downsampled.metadata = {}
                    downsampled.metadata['downsampling_method'] = method
                    downsampled.metadata['downsampling_ratio'] = ratio
                    
                    multiscale_graphs.append(downsampled)
                    
                except Exception as e:
                    self.logger.error(f"Failed to downsample with {method} at ratio {ratio}: {e}")
        
        self.logger.info(f"Generated {len(multiscale_graphs)} multi-scale graphs")
        return multiscale_graphs
    
    def _graclus_clustering(self, graph: FluidGraphData, target_nodes: int) -> torch.Tensor:
        """
        Graclus-inspired clustering for topological downsampling.
        
        Args:
            graph: Input graph
            target_nodes: Target number of clusters
            
        Returns:
            Cluster assignments for each node
        """
        # Convert to NetworkX for easier manipulation
        G = nx.Graph()
        
        # Add nodes
        for i in range(graph.num_nodes):
            G.add_node(i)
        
        # Add edges with weights
        edges = graph.edges.numpy()
        if graph.edge_weights is not None:
            weights = graph.edge_weights.numpy()
        else:
            weights = np.ones(edges.shape[1])
        
        for i in range(edges.shape[1]):
            u, v = edges[0, i], edges[1, i]
            w = weights[i]
            if u != v:  # Avoid self-loops
                G.add_edge(u, v, weight=w)
        
        # Use a greedy matching approach similar to Graclus
        cluster_assignments = torch.zeros(graph.num_nodes, dtype=torch.long)
        visited = set()
        cluster_id = 0
        
        # Sort nodes by degree (high degree first)
        degrees = dict(G.degree())
        sorted_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)
        
        for node in sorted_nodes:
            if node in visited:
                continue
            
            # Find best neighbor to match with
            best_neighbor = None
            best_weight = 0
            
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    weight = G[node][neighbor].get('weight', 1.0)
                    if weight > best_weight:
                        best_weight = weight
                        best_neighbor = neighbor
            
            # Assign cluster
            cluster_assignments[node] = cluster_id
            visited.add(node)
            
            if best_neighbor is not None:
                cluster_assignments[best_neighbor] = cluster_id
                visited.add(best_neighbor)
            
            cluster_id += 1
            
            # Stop if we have enough clusters
            if cluster_id >= target_nodes:
                break
        
        # Assign remaining nodes to existing clusters
        for node in range(graph.num_nodes):
            if node not in visited:
                # Find nearest assigned node
                min_dist = float('inf')
                nearest_cluster = 0
                
                node_pos = graph.nodes[node].numpy()
                for assigned_node in visited:
                    assigned_pos = graph.nodes[assigned_node].numpy()
                    dist = np.linalg.norm(node_pos - assigned_pos)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_cluster = cluster_assignments[assigned_node].item()
                
                cluster_assignments[node] = nearest_cluster
        
        return cluster_assignments
    
    def _farthest_point_sampling(self, nodes: torch.Tensor, target_nodes: int) -> torch.Tensor:
        """
        Farthest Point Sampling for geometric downsampling.
        
        Args:
            nodes: Node coordinates [N, 3]
            target_nodes: Number of nodes to sample
            
        Returns:
            Indices of selected nodes
        """
        num_nodes = nodes.shape[0]
        target_nodes = min(target_nodes, num_nodes)
        
        # Convert to numpy for easier computation
        points = nodes.numpy()
        
        # Initialize with random point
        selected_indices = [np.random.randint(0, num_nodes)]
        
        for _ in range(target_nodes - 1):
            # Compute distances from all points to selected points
            distances = np.full(num_nodes, np.inf)
            
            for i in range(num_nodes):
                if i in selected_indices:
                    distances[i] = 0
                else:
                    # Distance to nearest selected point
                    min_dist = np.inf
                    for selected_idx in selected_indices:
                        dist = np.linalg.norm(points[i] - points[selected_idx])
                        min_dist = min(min_dist, dist)
                    distances[i] = min_dist
            
            # Select point with maximum distance
            farthest_idx = np.argmax(distances)
            selected_indices.append(farthest_idx)
        
        return torch.tensor(selected_indices, dtype=torch.long)
    
    def _spectral_node_selection(self, graph: FluidGraphData, 
                                eigenvals: torch.Tensor, 
                                eigenvecs: torch.Tensor, 
                                target_nodes: int) -> torch.Tensor:
        """
        Select nodes based on spectral importance.
        
        Args:
            graph: Input graph
            eigenvals: Eigenvalues
            eigenvecs: Eigenvectors
            target_nodes: Number of nodes to select
            
        Returns:
            Indices of selected nodes
        """
        # Compute spectral importance score for each node
        # Use low-frequency eigenvectors (first few after constant)
        num_eigenvecs = min(10, eigenvecs.shape[1])
        low_freq_eigenvecs = eigenvecs[:, 1:num_eigenvecs+1]  # Skip constant eigenvector
        
        # Compute importance as sum of squared eigenvector components
        importance_scores = torch.sum(low_freq_eigenvecs ** 2, dim=1)
        
        # Add spatial diversity component
        if graph.nodes.shape[0] > target_nodes:
            # Use k-means to ensure spatial diversity
            kmeans = KMeans(n_clusters=target_nodes, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(graph.nodes.numpy())
            
            # Select one representative from each cluster based on importance
            selected_indices = []
            for cluster_id in range(target_nodes):
                cluster_mask = cluster_labels == cluster_id
                cluster_indices = np.where(cluster_mask)[0]
                
                if len(cluster_indices) > 0:
                    # Select node with highest importance in this cluster
                    cluster_importance = importance_scores[cluster_indices]
                    best_idx_in_cluster = torch.argmax(cluster_importance).item()
                    selected_indices.append(cluster_indices[best_idx_in_cluster])
            
            return torch.tensor(selected_indices, dtype=torch.long)
        else:
            # If target_nodes >= current nodes, select top nodes by importance
            _, selected_indices = torch.topk(importance_scores, k=target_nodes, largest=True)
            return selected_indices
    
    def _create_coarsened_graph(self, graph: FluidGraphData, 
                               cluster_assignments: torch.Tensor, 
                               num_clusters: int) -> FluidGraphData:
        """
        Create coarsened graph from cluster assignments.
        
        Args:
            graph: Original graph
            cluster_assignments: Cluster assignment for each node
            num_clusters: Number of clusters
            
        Returns:
            Coarsened graph
        """
        # Aggregate node features by cluster
        coarse_nodes = torch.zeros(num_clusters, 3)
        coarse_features = torch.zeros(num_clusters, graph.num_features) if graph.num_features > 0 else torch.zeros(num_clusters, 0)
        
        # Aggregate physical quantities
        coarse_pressure = None
        coarse_temperature = None
        coarse_velocity = None
        
        if graph.pressure is not None:
            coarse_pressure = torch.zeros(num_clusters, graph.pressure.shape[1])
        if graph.temperature is not None:
            coarse_temperature = torch.zeros(num_clusters, graph.temperature.shape[1])
        if graph.velocity is not None:
            coarse_velocity = torch.zeros(num_clusters, graph.velocity.shape[1])
        
        # Count nodes per cluster
        cluster_counts = torch.zeros(num_clusters)
        
        for node_idx in range(graph.num_nodes):
            cluster_id = cluster_assignments[node_idx].item()
            if cluster_id < num_clusters:
                coarse_nodes[cluster_id] += graph.nodes[node_idx]
                if graph.num_features > 0:
                    coarse_features[cluster_id] += graph.features[node_idx]
                
                if coarse_pressure is not None:
                    coarse_pressure[cluster_id] += graph.pressure[node_idx]
                if coarse_temperature is not None:
                    coarse_temperature[cluster_id] += graph.temperature[node_idx]
                if coarse_velocity is not None:
                    coarse_velocity[cluster_id] += graph.velocity[node_idx]
                
                cluster_counts[cluster_id] += 1
        
        # Average by cluster size
        for cluster_id in range(num_clusters):
            if cluster_counts[cluster_id] > 0:
                coarse_nodes[cluster_id] /= cluster_counts[cluster_id]
                if graph.num_features > 0:
                    coarse_features[cluster_id] /= cluster_counts[cluster_id]
                
                if coarse_pressure is not None:
                    coarse_pressure[cluster_id] /= cluster_counts[cluster_id]
                if coarse_temperature is not None:
                    coarse_temperature[cluster_id] /= cluster_counts[cluster_id]
                if coarse_velocity is not None:
                    coarse_velocity[cluster_id] /= cluster_counts[cluster_id]
        
        # Build edges between clusters
        coarse_edges = []
        edge_weights = []
        
        # Create adjacency matrix for clusters
        cluster_adjacency = torch.zeros(num_clusters, num_clusters)
        
        for edge_idx in range(graph.num_edges):
            u, v = graph.edges[0, edge_idx].item(), graph.edges[1, edge_idx].item()
            cluster_u = cluster_assignments[u].item()
            cluster_v = cluster_assignments[v].item()
            
            if cluster_u != cluster_v and cluster_u < num_clusters and cluster_v < num_clusters:
                weight = graph.edge_weights[edge_idx].item() if graph.edge_weights is not None else 1.0
                cluster_adjacency[cluster_u, cluster_v] += weight
                cluster_adjacency[cluster_v, cluster_u] += weight
        
        # Convert adjacency matrix to edge list
        for i in range(num_clusters):
            for j in range(i + 1, num_clusters):
                if cluster_adjacency[i, j] > 0:
                    coarse_edges.append([i, j])
                    coarse_edges.append([j, i])
                    edge_weights.extend([cluster_adjacency[i, j], cluster_adjacency[i, j]])
        
        if coarse_edges:
            coarse_edge_tensor = torch.tensor(coarse_edges, dtype=torch.long).T
            coarse_edge_weights = torch.tensor(edge_weights, dtype=torch.float)
        else:
            # Create minimal connectivity if no edges
            coarse_edge_tensor = torch.zeros(2, 0, dtype=torch.long)
            coarse_edge_weights = torch.zeros(0, dtype=torch.float)
        
        # Create coarsened graph
        coarsened_graph = FluidGraphData(
            nodes=coarse_nodes,
            features=coarse_features,
            edges=coarse_edge_tensor,
            edge_weights=coarse_edge_weights,
            pressure=coarse_pressure,
            temperature=coarse_temperature,
            velocity=coarse_velocity,
            resolution_level=graph.resolution_level + 1,
            original_size=graph.original_size or graph.num_nodes,
            downsample_ratio=num_clusters / graph.num_nodes,
            metadata={
                'cluster_assignments': cluster_assignments,
                'parent_graph_size': graph.num_nodes
            }
        )
        
        return coarsened_graph
    
    def _create_subgraph(self, graph: FluidGraphData, selected_indices: torch.Tensor) -> FluidGraphData:
        """
        Create subgraph from selected node indices.
        
        Args:
            graph: Original graph
            selected_indices: Indices of selected nodes
            
        Returns:
            Subgraph containing only selected nodes
        """
        num_selected = len(selected_indices)
        
        # Create index mapping
        old_to_new = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(selected_indices)}
        
        # Extract node data
        sub_nodes = graph.nodes[selected_indices]
        sub_features = graph.features[selected_indices] if graph.num_features > 0 else torch.zeros(num_selected, 0)
        
        # Extract physical quantities
        sub_pressure = graph.pressure[selected_indices] if graph.pressure is not None else None
        sub_temperature = graph.temperature[selected_indices] if graph.temperature is not None else None
        sub_velocity = graph.velocity[selected_indices] if graph.velocity is not None else None
        
        # Extract edges between selected nodes
        sub_edges = []
        sub_edge_weights = []
        
        for edge_idx in range(graph.num_edges):
            u, v = graph.edges[0, edge_idx].item(), graph.edges[1, edge_idx].item()
            
            if u in old_to_new and v in old_to_new:
                new_u, new_v = old_to_new[u], old_to_new[v]
                sub_edges.append([new_u, new_v])
                
                if graph.edge_weights is not None:
                    sub_edge_weights.append(graph.edge_weights[edge_idx].item())
                else:
                    sub_edge_weights.append(1.0)
        
        if sub_edges:
            sub_edge_tensor = torch.tensor(sub_edges, dtype=torch.long).T
            sub_edge_weights_tensor = torch.tensor(sub_edge_weights, dtype=torch.float)
        else:
            # Rebuild edges using graph builder if no edges remain
            self.logger.warning("No edges remain after subgraph extraction, rebuilding edges")
            temp_graph = self.graph_builder.build_graph(
                sub_nodes.numpy(), 
                sub_features.numpy() if sub_features.shape[1] > 0 else np.zeros((num_selected, 0))
            )
            sub_edge_tensor = temp_graph.edges
            sub_edge_weights_tensor = temp_graph.edge_weights
        
        # Create subgraph
        subgraph = FluidGraphData(
            nodes=sub_nodes,
            features=sub_features,
            edges=sub_edge_tensor,
            edge_weights=sub_edge_weights_tensor,
            pressure=sub_pressure,
            temperature=sub_temperature,
            velocity=sub_velocity,
            resolution_level=graph.resolution_level + 1,
            original_size=graph.original_size or graph.num_nodes,
            downsample_ratio=num_selected / graph.num_nodes,
            metadata={
                'selected_indices': selected_indices,
                'parent_graph_size': graph.num_nodes
            }
        )
        
        return subgraph