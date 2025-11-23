#!/usr/bin/env python3
"""
Simple test script to verify the dimension mismatch fix.
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models.hybrid_generator import HybridGenerator

def test_dimension_fix():
    """Test that the dimension mismatch is fixed."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing dimension mismatch fix...")
    print("=" * 60)
    
    # Create test data with the problematic dimensions
    num_lr_nodes = 100
    num_hr_nodes = 400
    input_channels = 2  # This was causing the problem
    output_channels = 2
    hidden_dim = 64
    
    print(f"\nTest Configuration:")
    print(f"  LR nodes: {num_lr_nodes}")
    print(f"  HR nodes: {num_hr_nodes}")
    print(f"  Input channels: {input_channels}")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Upsampling factor: {num_hr_nodes // num_lr_nodes}x")
    
    # Create hybrid generator
    generator = HybridGenerator(
        input_channels=input_channels,
        output_channels=output_channels,
        hidden_dim=hidden_dim,
        num_upsample_layers=2,
        num_residual_blocks=1,
        num_eigenvectors=min(num_lr_nodes, 256),
        num_attention_heads=8
    ).to(device)
    
    print(f"\nGenerator created with {sum(p.numel() for p in generator.parameters()):,} parameters")
    
    # Create test inputs
    lr_features = torch.randn(num_lr_nodes, input_channels).to(device)
    lr_edge_index = torch.randint(0, num_lr_nodes, (2, num_lr_nodes * 3)).to(device)
    hr_edge_index = torch.randint(0, num_hr_nodes, (2, num_hr_nodes * 3)).to(device)
    lr_to_hr_mapping = torch.randint(0, num_lr_nodes, (num_hr_nodes, 4)).to(device)
    hr_pos = torch.randn(num_hr_nodes, 3).to(device)
    lr_pos = torch.randn(num_lr_nodes, 3).to(device)
    
    print("\nRunning forward pass...")
    
    try:
        with torch.no_grad():
            hr_features, intermediate = generator(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos,
                return_intermediate=True
            )
        
        print("\n✓ Forward pass successful!")
        print(f"\nOutput shapes:")
        print(f"  LR features: {lr_features.shape}")
        print(f"  HR features: {hr_features.shape}")
        print(f"  Upsampling ratio: {hr_features.size(0) / lr_features.size(0):.2f}x")
        
        if intermediate:
            print(f"\nIntermediate feature shapes:")
            print(f"  Spatial features: {intermediate['spatial_features'].shape}")
            print(f"  Spectral features: {intermediate['spectral_features'].shape}")
            print(f"  Fused features: {intermediate['fused_features'].shape}")
        
        # Verify dimensions
        assert hr_features.shape == (num_hr_nodes, output_channels), \
            f"Expected shape ({num_hr_nodes}, {output_channels}), got {hr_features.shape}"
        assert torch.isfinite(hr_features).all(), "Output contains NaN or Inf values"
        
        print("\n" + "=" * 60)
        print("✓ All tests passed! Dimension mismatch is fixed.")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Test failed with error:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_dimension_fix()
    sys.exit(0 if success else 1)
