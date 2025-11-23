#!/usr/bin/env python3
"""
Generate difference PLT file between downsampled and original data.
"""

import sys
import os
import numpy as np
from pathlib import Path
import time
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data import PLTDataParser
from src.utils import ensure_dir

def generate_difference_plt(original_file, downsampled_file, output_file, title="Difference"):
    """Generate difference PLT file."""
    
    print(f"\n📊 Generating Difference PLT File")
    print("=" * 55)
    
    # Load original data
    print(f"📂 Loading original data: {os.path.basename(original_file)}")
    parser = PLTDataParser()
    original_data = parser.parse_plt_file(original_file)
    
    print(f"   ✓ Original: {original_data['nodes'].shape[0]:,} nodes")
    
    # Load downsampled data
    print(f"📂 Loading downsampled data: {os.path.basename(downsampled_file)}")
    downsampled_data = parser.parse_plt_file(downsampled_file)
    
    print(f"   ✓ Downsampled: {downsampled_data['nodes'].shape[0]:,} nodes")
    
    # Verify compatibility
    if original_data['nodes'].shape[0] != downsampled_data['nodes'].shape[0]:
        print(f"\n❌ Error: Node count mismatch!")
        print(f"   Original: {original_data['nodes'].shape[0]:,} nodes")
        print(f"   Downsampled: {downsampled_data['nodes'].shape[0]:,} nodes")
        print(f"   Note: This tool works with feature-smoothing downsampling that keeps all nodes.")
        return False
    
    # Compute differences
    print(f"\n🔢 Computing feature differences...")
    
    original_features = original_data['features']
    downsampled_features = downsampled_data['features']
    
    # Compute absolute difference
    difference_features = np.abs(original_features - downsampled_features)
    
    # Compute relative difference (percentage)
    # Avoid division by zero
    epsilon = 1e-10
    relative_difference = np.abs(original_features - downsampled_features) / (np.abs(original_features) + epsilon) * 100
    
    # Statistics
    print(f"\n📈 Difference Statistics:")
    
    feature_names = original_data['file_info'].variables[3:]  # Skip X, Y, Z
    
    for i, feature_name in enumerate(feature_names):
        abs_diff = difference_features[:, i]
        rel_diff = relative_difference[:, i]
        
        print(f"\n   {feature_name}:")
        print(f"      Mean absolute diff: {np.mean(abs_diff):.6e}")
        print(f"      Max absolute diff:  {np.max(abs_diff):.6e}")
        print(f"      Mean relative diff: {np.mean(rel_diff):.2f}%")
        print(f"      Max relative diff:  {np.max(rel_diff):.2f}%")
    
    # Create difference PLT file
    print(f"\n💾 Writing difference PLT file...")
    
    nodes = original_data['nodes']
    connectivity = original_data['connectivity']
    
    # Create file info for difference
    original_info = original_data['file_info']
    
    # Create new variable names for differences
    diff_variables = ['X', 'Y', 'Z']
    for feature_name in feature_names:
        diff_variables.append(f"DIFF_{feature_name}")
    
    with open(output_file, 'w') as f:
        # Header
        f.write(f'TITLE = "{title}"\n')
        f.write('VARIABLES = ')
        for i, var in enumerate(diff_variables):
            f.write(f'"{var}"')
            if i < len(diff_variables) - 1:
                f.write('\n')
        f.write('\n')
        
        f.write(f'ZONE T="DIFFERENCE"\n')
        f.write(f' STRANDID=0, SOLUTIONTIME=0\n')
        f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
        f.write(' DATAPACKING=POINT\n')
        f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
        
        # Write nodes and difference features
        for i in tqdm(range(nodes.shape[0]), desc="Writing nodes"):
            x, y, z = nodes[i]
            f.write(f' {x:.6E} {y:.6E} {z:.6E}')
            for j in range(difference_features.shape[1]):
                f.write(f' {difference_features[i, j]:.6E}')
            f.write('\n')
        
        # Write connectivity
        for triangle in tqdm(connectivity, desc="Writing triangles"):
            f.write(f' {triangle[0]+1} {triangle[1]+1} {triangle[2]+1}\n')
    
    print(f"\n✅ Difference PLT file created successfully!")
    print(f"📁 Output: {output_file}")
    
    return True

def generate_comparison_set():
    """Generate comparison set with original, downsampled, and difference."""
    
    print("🔍 Generating Comparison Set")
    print("=" * 55)
    
    # Define paths
    original_file = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
    downsampled_file = "outputs/feature_smoothing_test/feature_smoothed_surface.plt"
    output_dir = "outputs/comparison_analysis"
    
    ensure_dir(output_dir)
    
    # Check if files exist
    if not os.path.exists(original_file):
        print(f"❌ Original file not found: {original_file}")
        return False
    
    if not os.path.exists(downsampled_file):
        print(f"❌ Downsampled file not found: {downsampled_file}")
        print(f"   Please run feature_smoothing_downsampler.py first!")
        return False
    
    # Generate difference file
    difference_file = os.path.join(output_dir, "difference_original_vs_downsampled.plt")
    
    success = generate_difference_plt(
        original_file,
        downsampled_file,
        difference_file,
        title="Difference: Original vs Feature-Smoothed Downsampled"
    )
    
    if success:
        print(f"\n🎉 Comparison set generated successfully!")
        print(f"\n📁 Files for visualization:")
        print(f"   1. Original:     {original_file}")
        print(f"   2. Downsampled:  {downsampled_file}")
        print(f"   3. Difference:   {difference_file}")
        print(f"\n🔧 Load all three files in Tecplot to compare!")
    
    return success

def generate_relative_difference_plt(original_file, downsampled_file, output_file):
    """Generate relative difference (percentage) PLT file."""
    
    print(f"\n📊 Generating Relative Difference PLT File")
    print("=" * 55)
    
    # Load data
    print(f"📂 Loading data...")
    parser = PLTDataParser()
    original_data = parser.parse_plt_file(original_file)
    downsampled_data = parser.parse_plt_file(downsampled_file)
    
    # Compute relative differences
    print(f"\n🔢 Computing relative differences (%)...")
    
    original_features = original_data['features']
    downsampled_features = downsampled_data['features']
    
    # Relative difference in percentage
    epsilon = 1e-10
    relative_difference = np.abs(original_features - downsampled_features) / (np.abs(original_features) + epsilon) * 100
    
    # Cap at 1000% for visualization
    relative_difference = np.minimum(relative_difference, 1000.0)
    
    # Write file
    print(f"\n💾 Writing relative difference PLT file...")
    
    nodes = original_data['nodes']
    connectivity = original_data['connectivity']
    feature_names = original_data['file_info'].variables[3:]
    
    # Create variable names
    rel_diff_variables = ['X', 'Y', 'Z']
    for feature_name in feature_names:
        rel_diff_variables.append(f"REL_DIFF_{feature_name}_PCT")
    
    with open(output_file, 'w') as f:
        # Header
        f.write(f'TITLE = "Relative Difference (%)"\n')
        f.write('VARIABLES = ')
        for i, var in enumerate(rel_diff_variables):
            f.write(f'"{var}"')
            if i < len(rel_diff_variables) - 1:
                f.write('\n')
        f.write('\n')
        
        f.write(f'ZONE T="RELATIVE_DIFFERENCE"\n')
        f.write(f' STRANDID=0, SOLUTIONTIME=0\n')
        f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
        f.write(' DATAPACKING=POINT\n')
        f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
        
        # Write data
        for i in tqdm(range(nodes.shape[0]), desc="Writing nodes"):
            x, y, z = nodes[i]
            f.write(f' {x:.6E} {y:.6E} {z:.6E}')
            for j in range(relative_difference.shape[1]):
                f.write(f' {relative_difference[i, j]:.6E}')
            f.write('\n')
        
        for triangle in tqdm(connectivity, desc="Writing triangles"):
            f.write(f' {triangle[0]+1} {triangle[1]+1} {triangle[2]+1}\n')
    
    print(f"\n✅ Relative difference PLT file created!")
    print(f"📁 Output: {output_file}")
    
    return True

def generate_all_comparisons():
    """Generate all comparison files."""
    
    print("🎨 Generating All Comparison Files")
    print("=" * 55)
    
    original_file = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
    downsampled_file = "outputs/feature_smoothing_test/feature_smoothed_surface.plt"
    output_dir = "outputs/comparison_analysis"
    
    ensure_dir(output_dir)
    
    # Check files
    if not os.path.exists(original_file):
        print(f"❌ Original file not found: {original_file}")
        return False
    
    if not os.path.exists(downsampled_file):
        print(f"❌ Downsampled file not found: {downsampled_file}")
        print(f"   Run: python feature_smoothing_downsampler.py")
        return False
    
    # Generate absolute difference
    print(f"\n{'='*55}")
    print("1️⃣  Generating Absolute Difference File")
    print(f"{'='*55}")
    
    abs_diff_file = os.path.join(output_dir, "absolute_difference.plt")
    success1 = generate_difference_plt(
        original_file,
        downsampled_file,
        abs_diff_file,
        title="Absolute Difference: Original vs Downsampled"
    )
    
    # Generate relative difference
    print(f"\n{'='*55}")
    print("2️⃣  Generating Relative Difference File")
    print(f"{'='*55}")
    
    rel_diff_file = os.path.join(output_dir, "relative_difference.plt")
    success2 = generate_relative_difference_plt(
        original_file,
        downsampled_file,
        rel_diff_file
    )
    
    if success1 and success2:
        print(f"\n{'='*55}")
        print("🎉 All Comparison Files Generated!")
        print(f"{'='*55}")
        print(f"\n📁 Comparison files in: {output_dir}/")
        print(f"\n   1. Absolute difference:  absolute_difference.plt")
        print(f"   2. Relative difference:  relative_difference.plt")
        print(f"\n🔧 Visualization in Tecplot:")
        print(f"   • Load original:     {original_file}")
        print(f"   • Load downsampled:  {downsampled_file}")
        print(f"   • Load differences:  {output_dir}/*.plt")
        print(f"\n💡 Tips:")
        print(f"   • Use contour plots to visualize differences")
        print(f"   • Compare pressure/temperature distributions")
        print(f"   • Check where smoothing had the most impact")
    
    return success1 and success2

if __name__ == "__main__":
    success = generate_all_comparisons()
    sys.exit(0 if success else 1)