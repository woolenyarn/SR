#!/usr/bin/env python3
"""
Unit tests for spatial domain generator components.
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.spatial_generator import (
    GraphSAGEUpsample,
    ResidualGraphBlock,
    SpatialBackbone,
    LearnableInterpolation,
    create_spatial_backbone
)


class TestGraphSAGEUpsample(unittest.TestCase):
    """Test GraphSAGE upsampling layer."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.in_channels = 64
        self.out_channels = 128
        self.num_lr_nodes = 100
        self.num_hr_nodes = 400
        
        self.upsample_layer = GraphSAGEUpsample(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            hidden_channels=64
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass with correct input/output dimensions."""
        
        # Create test data
        x = torch.randn(self.num_lr_nodes, self.in_channels).to(self.device)
        edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        output = self.upsample_layer(x, edge_index, lr_to_hr_mapping, hr_pos, lr_pos)
        
        # Check output shape
        self.assertEqual(output.shape, (self.num_hr_nodes, self.out_channels))
        
        # Check output is not NaN or Inf
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())
        
    def test_gradient_flow(self):
        """Test that gradients flow properly through the layer."""
        
        # Create test data
        x = torch.randn(self.num_lr_nodes, self.in_channels, requires_grad=True).to(self.device)
        edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        output = self.upsample_layer(x, edge_index, lr_to_hr_mapping, hr_pos, lr_pos)
        
        # Backward pass
        loss = output.sum()
        loss.backward()
        
        # Check gradients exist
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())


class TestResidualGraphBlock(unittest.TestCase):
    """Test residual graph block."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.channels = 128
        self.num_nodes = 500
        
        self.residual_block = ResidualGraphBlock(self.channels).to(self.device)
        
    def test_residual_connection(self):
        """Test that residual connection works correctly."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.channels).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 3)).to(self.device)
        
        # Forward pass
        output = self.residual_block(x, edge_index)
        
        # Check output shape
        self.assertEqual(output.shape, x.shape)
        
        # Check output is not identical to input (should be modified)
        self.assertFalse(torch.allclose(output, x))


class TestSpatialBackbone(unittest.TestCase):
    """Test complete spatial backbone network."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_channels = 2
        self.output_channels = 2
        self.num_lr_nodes = 200
        self.num_hr_nodes = 800
        
        self.backbone = SpatialBackbone(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_channels=64,
            num_upsample_layers=2,
            num_residual_blocks=1
        ).to(self.device)
        
    def test_end_to_end_forward(self):
        """Test complete forward pass through backbone."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        output = self.backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Check output shape
        self.assertEqual(output.shape, (self.num_hr_nodes, self.output_channels))
        
        # Check output range is reasonable
        self.assertTrue(output.abs().max() < 100)  # Not exploding
        
    def test_parameter_count(self):
        """Test that network has reasonable number of parameters."""
        
        param_count = sum(p.numel() for p in self.backbone.parameters())
        
        # Should have reasonable number of parameters (not too few, not too many)
        self.assertGreater(param_count, 1000)
        self.assertLess(param_count, 10_000_000)
        
    def test_training_mode(self):
        """Test network behavior in training vs eval mode."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Test training mode
        self.backbone.train()
        output_train = self.backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Test eval mode
        self.backbone.eval()
        with torch.no_grad():
            output_eval = self.backbone(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos
            )
        
        # Outputs should be different due to dropout
        self.assertFalse(torch.allclose(output_train, output_eval, atol=1e-6))


class TestLearnableInterpolation(unittest.TestCase):
    """Test learnable interpolation module."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_dim = 64
        self.num_lr_nodes = 100
        self.num_hr_nodes = 400
        self.num_neighbors = 4
        
        self.interpolation = LearnableInterpolation(
            feature_dim=self.feature_dim,
            num_neighbors=self.num_neighbors
        ).to(self.device)
        
    def test_interpolation_forward(self):
        """Test interpolation forward pass."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.feature_dim).to(self.device)
        lr_positions = torch.randn(self.num_lr_nodes, 3).to(self.device)
        hr_positions = torch.randn(self.num_hr_nodes, 3).to(self.device)
        neighbor_indices = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, self.num_neighbors)).to(self.device)
        
        # Forward pass
        output = self.interpolation(lr_features, lr_positions, hr_positions, neighbor_indices)
        
        # Check output shape
        self.assertEqual(output.shape, (self.num_hr_nodes, self.feature_dim))
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all())


class TestFactoryFunction(unittest.TestCase):
    """Test factory function for creating spatial backbone."""
    
    def test_create_spatial_backbone(self):
        """Test factory function with different configurations."""
        
        # Test default config
        config = {}
        backbone = create_spatial_backbone(config)
        self.assertIsInstance(backbone, SpatialBackbone)
        
        # Test custom config
        config = {
            'input_channels': 3,
            'output_channels': 3,
            'hidden_channels': 256,
            'num_upsample_layers': 4,
            'num_residual_blocks': 3,
            'dropout': 0.2
        }
        backbone = create_spatial_backbone(config)
        self.assertEqual(backbone.input_channels, 3)
        self.assertEqual(backbone.output_channels, 3)
        self.assertEqual(backbone.hidden_channels, 256)


class TestNumericalStability(unittest.TestCase):
    """Test numerical stability of the networks."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_large_input_stability(self):
        """Test network stability with large input values."""
        
        backbone = SpatialBackbone(
            input_channels=2,
            output_channels=2,
            hidden_channels=64
        ).to(self.device)
        
        # Create large input values
        lr_features = torch.randn(100, 2).to(self.device) * 100  # Large values
        lr_edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        hr_edge_index = torch.randint(0, 400, (2, 800)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, 100, (400, 4)).to(self.device)
        hr_pos = torch.randn(400, 3).to(self.device)
        lr_pos = torch.randn(100, 3).to(self.device)
        
        # Forward pass
        output = backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all())
        
    def test_gradient_clipping_needed(self):
        """Test if gradients can become large (indicating need for clipping)."""
        
        backbone = SpatialBackbone(
            input_channels=2,
            output_channels=2,
            hidden_channels=64
        ).to(self.device)
        
        # Create test data
        lr_features = torch.randn(100, 2, requires_grad=True).to(self.device)
        lr_edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        hr_edge_index = torch.randint(0, 400, (2, 800)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, 100, (400, 4)).to(self.device)
        hr_pos = torch.randn(400, 3).to(self.device)
        lr_pos = torch.randn(100, 3).to(self.device)
        
        # Forward and backward pass
        output = backbone(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        loss = output.sum()
        loss.backward()
        
        # Check gradient magnitudes
        grad_norm = torch.norm(lr_features.grad)
        self.assertTrue(grad_norm < 1000)  # Reasonable gradient magnitude


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)