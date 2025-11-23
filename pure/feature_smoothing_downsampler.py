#!/usr/bin/env python3
"""
Feature smoothing downsampler - keeps mesh structure, smooths feature values.
Instead of removing nodes, we reset feature values on selected nodes using
distance-weighted averaging from neighbors.
"""

import sys
import os
import numpy as np
from pathlib import Path
import time
from collections import defaultdict
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data import PLTDataParser
from src.utils import ensure_dir

class FeatureSmoothingDownsampler:
    """Downsampler that smooths feature values instead of removing nodes."""
    
    def __init__(self):
        pass
    
    def feature_smoothing_downsample(self, plt_data, ratio: float):
        """
        Feature smoothing downsampling.
        
        Strategy:
        - Keep ALL nodes and connectivity unchanged
        - Select ratio% nodes to keep original values
        - Smooth (1-ratio)% nodes using distance-weighted averaging from neighbors
        - Result: Complete mesh with smoothed features
        """
        
        nodes = plt_data['nodes']
        connectivity = plt_data['connectivity'] 
        features = plt_data['features']
        
        num_nodes = nodes.shape[0]
        num_keep = int(num_nodes * ratio)
        num_smooth = num_nodes - num_keep
        
        print(f"\n🎨 Feature Smoothing Downsampling:")
        print(f"   Total nodes: {num_nodes:,}")
        print(f"   Keep original: {num_keep:,} nodes ({ratio:.1%})")
        print(f"   Smooth features: {num_smooth:,} nodes ({1-ratio:.1%})")
        print(f"   Mesh structure: UNCHANGED")
        
        # Step 1: Build node adjacency graph
        print(f"\n📊 Step 1/4: Building node adjacency...")
        node_adjacency = self._build_node_adjacency(connectivity, nodes)
        
        # Step 2: Select nodes to keep original values (aircraft-aware)
        print(f"\n✈️  Step 2/4: Selecting nodes to keep original values...")
        keep_indices = self._aircraft_aware_selection(nodes, num_keep)
        
        # Step 3: Smooth features on remaining nodes
        print(f"\n🎨 Step 3/4: Smoothing features using distance-weighted averaging...")
        smoothed_features = self._smooth_features_distance_weighted(
            nodes, features, keep_indices, node_adjacency
        )
        
        # Step 4: Create result
        print(f"\n📦 Step 4/4: Creating result...")
        result = self._create_result(plt_data, keep_indices, smoothed_features)
        
        print(f"\n✅ Feature smoothing downsampling completed!")
        print(f"   Result: {num_nodes:,} nodes (unchanged)")
        print(f"   Connectivity: {len(connectivity):,} triangles (unchanged)")
        print(f"   Features: Smoothed on {num_smooth:,} nodes")
        
        return result
    
    def _build_node_adjacency(self, connectivity, nodes):
        """Build node adjacency graph with distances."""
        
        adjacency = defaultdict(list)
        
        for triangle in tqdm(connectivity, desc="Building adjacency"):
            for i in range(3):
                for j in range(3):
                    if i != j:
                        node_i = triangle[i]
                        node_j = triangle[j]
                        
                        # Compute distance between nodes
                        distance = np.linalg.norm(nodes[node_i] - nodes[node_j])
                        
                        # Store neighbor with distance
                        adjacency[node_i].append((node_j, distance))
        
        # Remove duplicate neighbors
        for node in adjacency:
            # Keep unique neighbors with their distances
            neighbor_dict = {}
            for neighbor, dist in adjacency[node]:
                if neighbor not in neighbor_dict:
                    neighbor_dict[neighbor] = dist
                else:
                    # Keep minimum distance if duplicate
                    neighbor_dict[neighbor] = min(neighbor_dict[neighbor], dist)
            
            adjacency[node] = list(neighbor_dict.items())
        
        print(f"   ✓ Built adjacency for {len(adjacency):,} nodes")
        return adjacency
    
    def _aircraft_aware_selection(self, nodes, num_keep):
        """Aircraft-aware selection of nodes to keep original values."""
        
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]
        
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        print(f"   Aircraft dimensions: X={x_range:.3f}, Y={y_range:.3f}")
        
        selected = set()
        
        # Priority selection for aircraft features
        priorities = [
            (x_coords < (x_min + 0.05 * x_range), 0.95, "Leading edge"),
            (x_coords > (x_max - 0.08 * x_range), 0.85, "Trailing edge"),
            (np.abs(y_coords) > (y_max - 0.12 * y_range), 0.90, "Wing tips"),
            (np.abs(y_coords) < (0.15 * y_range), 0.70, "Wing root"),
        ]
        
        for condition, keep_ratio, description in priorities:
            indices = np.where(condition)[0]
            if len(indices) > 0:
                keep_count = int(len(indices) * keep_ratio)
                selected_from_group = self._grid_sample(nodes, indices, keep_count)
                selected.update(selected_from_group)
                print(f"   ✓ {description}: {len(selected_from_group):,} nodes")
        
        # Fill remaining with grid sampling
        remaining_target = num_keep - len(selected)
        if remaining_target > 0:
            available = [i for i in range(len(nodes)) if i not in selected]
            grid_selected = self._grid_sample(nodes, available, remaining_target)
            selected.update(grid_selected)
            print(f"   ✓ Grid sampling: {len(grid_selected):,} nodes")
        
        print(f"   ✓ Total nodes keeping original values: {len(selected):,}")
        return np.array(list(selected))
    
    def _grid_sample(self, nodes, candidate_indices, target_count):
        """Grid-based sampling for uniform distribution."""
        
        if len(candidate_indices) <= target_count:
            return candidate_indices
        
        candidate_coords = nodes[candidate_indices]
        
        # Create 3D grid
        min_coords = candidate_coords.min(axis=0)
        max_coords = candidate_coords.max(axis=0)
        coord_range = max_coords - min_coords
        coord_range = np.maximum(coord_range, 1e-6)
        
        grid_size = int(np.cbrt(target_count * 1.2))
        
        # Assign to grid cells
        normalized = (candidate_coords - min_coords) / coord_range
        grid_indices = (normalized * (grid_size - 1)).astype(int)
        
        # Group by grid cell
        grid_dict = defaultdict(list)
        for i, grid_idx in enumerate(grid_indices):
            key = tuple(grid_idx)
            grid_dict[key].append(candidate_indices[i])
        
        # Select one from each cell
        selected = []
        for cell_nodes in grid_dict.values():
            if len(selected) < target_count:
                selected.append(cell_nodes[0])
        
        return selected[:target_count]
    
    def _smooth_features_distance_weighted(self, nodes, original_features, keep_indices, node_adjacency):
        """Smooth features using distance-weighted averaging from neighbors."""
        
        keep_set = set(keep_indices)
        smoothed_features = original_features.copy()
        
        # Identify nodes to smooth
        smooth_indices = [i for i in range(len(nodes)) if i not in keep_set]
        
        print(f"   Smoothing {len(smooth_indices):,} nodes...")
        
        # Smooth each node
        for node_idx in tqdm(smooth_indices, desc="Smoothing features"):
            if node_idx not in node_adjacency:
                continue
            
            neighbors_with_dist = node_adjacency[node_idx]
            
            if not neighbors_with_dist:
                continue
            
            # Compute distance-weighted average
            weighted_sum = np.zeros(original_features.shape[1])
            weight_sum = 0.0
            
            for neighbor_idx, distance in neighbors_with_dist:
                # Weight = 1 / distance (closer neighbors have more influence)
                # Add small epsilon to avoid division by zero
                weight = 1.0 / (distance + 1e-8)
                
                weighted_sum += weight * original_features[neighbor_idx]
                weight_sum += weight
            
            # Compute weighted average
            if weight_sum > 0:
                smoothed_features[node_idx] = weighted_sum / weight_sum
        
        print(f"   ✓ Smoothed features on {len(smooth_indices):,} nodes")
        
        # Compute smoothing statistics
        smooth_nodes_original = original_features[smooth_indices]
        smooth_nodes_smoothed = smoothed_features[smooth_indices]
        
        avg_change = np.mean(np.abs(smooth_nodes_smoothed - smooth_nodes_original))
        max_change = np.max(np.abs(smooth_nodes_smoothed - smooth_nodes_original))
        
        print(f"   ✓ Average feature change: {avg_change:.6f}")
        print(f"   ✓ Maximum feature change: {max_change:.6f}")
        
        return smoothed_features
    
    def _create_result(self, original_plt_data, keep_indices, smoothed_features):
        """Create final result with smoothed features."""
        
        # Keep ALL nodes and connectivity unchanged
        nodes = original_plt_data['nodes']
        connectivity = original_plt_data['connectivity']
        
        # Create updated file info
        original_info = original_plt_data['file_info']
        updated_info = type(original_info)(
            title=original_info.title + " - Feature Smoothed",
            variables=original_info.variables,
            num_nodes=len(nodes),
            num_elements=len(connectivity),
            zone_type=original_info.zone_type,
            data_packing=original_info.data_packing,
            data_types=original_info.data_types
        )
        
        return {
            'nodes': nodes,
            'features': smoothed_features,
            'connectivity': connectivity,
            'file_info': updated_info,
            'metadata': {
                'original_nodes': len(nodes),
                'keep_indices': keep_indices,
                'keep_ratio': len(keep_indices) / len(nodes),
                'smooth_ratio': 1.0 - len(keep_indices) / len(nodes),
                'method': 'feature_smoothing_downsample',
                'mesh_unchanged': True,
                'features_smoothed': True
            }
        }

def write_feature_smoothed_plt(plt_data, file_path: str, title: str):
    """Write feature-smoothed PLT file."""
    
    nodes = plt_data['nodes']
    features = plt_data['features'] 
    connectivity = plt_data['connectivity']
    variables = plt_data['file_info'].variables
    
    print(f"   Writing feature-smoothed PLT: {os.path.basename(file_path)}")
    
    with open(file_path, 'w') as f:
        # Header
        f.write(f'TITLE = "{title}"\n')
        f.write('VARIABLES = ')
        for i, var in enumerate(variables):
            f.write(f'"{var}"')
            if i < len(variables) - 1:
                f.write('\n')
        f.write('\n')
        
        f.write(f'ZONE T="FEATURE_SMOOTHED"\n')
        f.write(f' STRANDID=0, SOLUTIONTIME=0\n')
        f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
        f.write(' DATAPACKING=POINT\n')
        f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
        
        # Write nodes and features
        for i in tqdm(range(nodes.shape[0]), desc="Writing nodes"):
            x, y, z = nodes[i]
            f.write(f' {x:.6E} {y:.6E} {z:.6E}')
            for j in range(features.shape[1]):
                f.write(f' {features[i, j]:.6E}')
            f.write('\n')
        
        # Write connectivity
        for triangle in tqdm(connectivity, desc="Writing triangles"):
            f.write(f' {triangle[0]+1} {triangle[1]+1} {triangle[2]+1}\n')

def test_feature_smoothing():
    """Test feature smoothing downsampling."""
    
    print("🎨 Feature Smoothing Downsampling Test")
    print("=" * 55)
    
    output_dir = "outputs/feature_smoothing_test"
    ensure_dir(output_dir)
    
    try:
        # Load data
        print("📂 Loading PLT data...")
        parser = PLTDataParser()
        plt_data = parser.parse_plt_file("data1/HTFJ-01_001_H10M005_A00000B00000.dat")
        
        print(f"✅ Loaded: {plt_data['nodes'].shape[0]:,} nodes")
        
        # Feature smoothing downsampling
        downsampler = FeatureSmoothingDownsampler()
        
        start_time = time.time()
        result = downsampler.feature_smoothing_downsample(plt_data, 0.6)  # 60% keep, 40% smooth
        total_time = time.time() - start_time
        
        # Save result
        print(f"\n💾 Saving feature-smoothed surface...")
        write_feature_smoothed_plt(
            result,
            os.path.join(output_dir, "feature_smoothed_surface.plt"),
            "Feature Smoothed Aircraft Surface"
        )
        
        # Analysis
        metadata = result['metadata']
        print(f"\n📊 Feature Smoothing Analysis:")
        print(f"   Nodes: {result['nodes'].shape[0]:,} (unchanged)")
        print(f"   Triangles: {result['connectivity'].shape[0]:,} (unchanged)")
        print(f"   Keep ratio: {metadata['keep_ratio']:.1%}")
        print(f"   Smooth ratio: {metadata['smooth_ratio']:.1%}")
        
        print(f"\n🎯 Method Advantages:")
        print(f"   ✓ Mesh structure: Completely unchanged")
        print(f"   ✓ Aircraft geometry: Perfect preservation")
        print(f"   ✓ Surface closure: No issues")
        print(f"   ✓ Connectivity: No gaps or holes")
        print(f"   ✓ Features: Distance-weighted smoothing")
        
        print(f"\n🎉 Completed in {total_time:.1f} seconds!")
        print(f"📁 Output: {output_dir}/feature_smoothed_surface.plt")
        print(f"🔧 Ready for Tecplot - Perfect mesh with smoothed features!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_feature_smoothing()
    sys.exit(0 if success else 1)