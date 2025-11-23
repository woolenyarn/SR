#!/usr/bin/env python3
"""
Batch feature smoothing downsampling with random ratios.
"""

import sys
import os
import numpy as np
from pathlib import Path
import time
import random
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data import PLTDataParser
from src.utils import ensure_dir
from feature_smoothing_downsampler import FeatureSmoothingDownsampler, write_feature_smoothed_plt

def generate_random_ratios(min_ratio=0.3, max_ratio=0.7, count=20):
    """Generate random ratios between min_ratio and max_ratio."""
    ratios = []
    for i in range(count):
        ratio = random.uniform(min_ratio, max_ratio)
        ratios.append(round(ratio, 3))  # Round to 3 decimal places
    return ratios

def generate_difference_plt_simple(original_data, downsampled_data, output_file):
    """Generate difference PLT file between original and downsampled data."""
    
    # Compute differences
    original_features = original_data['features']
    downsampled_features = downsampled_data['features']
    
    # Absolute difference
    difference_features = np.abs(original_features - downsampled_features)
    
    # Use original nodes and connectivity
    nodes = original_data['nodes']
    connectivity = original_data['connectivity']
    
    # Write difference PLT
    variables = original_data['file_info'].variables
    feature_names = variables[3:]  # Skip X, Y, Z
    
    with open(output_file, 'w') as f:
        # Header
        f.write(f'TITLE = "Difference File"\n')
        f.write('VARIABLES = ')
        for i, var in enumerate(['X', 'Y', 'Z'] + [f"DIFF_{name}" for name in feature_names]):
            f.write(f'"{var}"')
            if i < len(variables) - 1:
                f.write('\n')
        f.write('\n')
        
        f.write(f'ZONE T="DIFFERENCE"\n')
        f.write(f' STRANDID=0, SOLUTIONTIME=0\n')
        f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
        f.write(' DATAPACKING=POINT\n')
        f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
        
        # Write data
        for i in range(nodes.shape[0]):
            x, y, z = nodes[i]
            f.write(f' {x:.6E} {y:.6E} {z:.6E}')
            for j in range(difference_features.shape[1]):
                f.write(f' {difference_features[i, j]:.6E}')
            f.write('\n')
        
        for triangle in connectivity:
            f.write(f' {triangle[0]+1} {triangle[1]+1} {triangle[2]+1}\n')

def batch_feature_smoothing():
    """Batch feature smoothing with random ratios."""
    
    print("🎨 Batch Feature Smoothing Downsampling")
    print("=" * 60)
    
    # Setup
    original_file = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
    output_dir = "outputs/batch_feature_smoothing"
    ensure_dir(output_dir)
    
    # Generate random ratios
    ratios = generate_random_ratios(0.3, 0.7, 20)
    print(f"\n📊 Generated 20 random ratios:")
    print(f"   Range: 0.3 - 0.7")
    print(f"   Ratios: {ratios}")
    
    # Load original data
    print(f"\n📂 Loading original data...")
    parser = PLTDataParser()
    original_data = parser.parse_plt_file(original_file)
    print(f"   ✓ Loaded: {original_data['nodes'].shape[0]:,} nodes")
    
    # Create downsampler
    downsampler = FeatureSmoothingDownsampler()
    
    # Process each ratio
    results_summary = []
    
    for i, ratio in enumerate(tqdm(ratios, desc="Processing ratios")):
        print(f"\n{'='*60}")
        print(f"🎯 Processing {i+1}/20: ratio = {ratio:.3f}")
        print(f"{'='*60}")
        
        try:
            # Generate downsampled data
            start_time = time.time()
            result = downsampler.feature_smoothing_downsample(original_data, ratio)
            process_time = time.time() - start_time
            
            # Save downsampled PLT
            downsampled_file = os.path.join(output_dir, f"downsampled_r{ratio:.3f}.plt")
            write_feature_smoothed_plt(
                result,
                downsampled_file,
                f"Feature Smoothed - Ratio {ratio:.3f}"
            )
            
            # Generate difference file
            difference_file = os.path.join(output_dir, f"difference_r{ratio:.3f}.plt")
            generate_difference_plt_simple(original_data, result, difference_file)
            
            # Record results
            metadata = result['metadata']
            results_summary.append({
                'ratio': ratio,
                'keep_ratio': metadata['keep_ratio'],
                'smooth_ratio': metadata['smooth_ratio'],
                'process_time': process_time,
                'downsampled_file': downsampled_file,
                'difference_file': difference_file
            })
            
            print(f"   ✅ Completed ratio {ratio:.3f} in {process_time:.1f}s")
            
        except Exception as e:
            print(f"   ❌ Failed ratio {ratio:.3f}: {str(e)}")
            continue
    
    # Generate summary report
    summary_file = os.path.join(output_dir, "batch_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("Batch Feature Smoothing Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total processed: {len(results_summary)}/20\n")
        f.write(f"Original data: {original_data['nodes'].shape[0]:,} nodes\n\n")
        
        f.write("Results:\n")
        f.write("-" * 50 + "\n")
        for result in results_summary:
            f.write(f"Ratio: {result['ratio']:.3f}\n")
            f.write(f"  Keep: {result['keep_ratio']:.1%}, Smooth: {result['smooth_ratio']:.1%}\n")
            f.write(f"  Time: {result['process_time']:.1f}s\n")
            f.write(f"  Files: {os.path.basename(result['downsampled_file'])}\n")
            f.write(f"         {os.path.basename(result['difference_file'])}\n\n")
    
    print(f"\n🎉 Batch processing completed!")
    print(f"   Processed: {len(results_summary)}/20 ratios")
    print(f"   Output directory: {output_dir}")
    print(f"   Summary: {summary_file}")
    
    return True

if __name__ == "__main__":
    success = batch_feature_smoothing()
    sys.exit(0 if success else 1)