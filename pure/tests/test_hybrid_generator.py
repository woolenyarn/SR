#!/usr/bin/env python3
"""
Unit tests for hybrid generator network.
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_generator import (
    HybridGenerator,
    LightweightHybridGenerator,
    create_hybrid_generator
)


class TestHybridGenerator(unittest.TestCase):
    """Test complete hybrid generator network."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_lr_nodes = 200
        self.num_hr_nodes = 800
        self.input_channels = 2
        self.output_channels = 2
        
        self.generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64,
            num_upsample_layers=2,
            num_residual_blocks=1,
            num_eigenvectors=100
        ).to(self.device)
        
    def test_end_to_end_forward(self):
        """Test complete forward pass through hybrid generator."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        hr_features, intermediate = self.generator(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos,
            return_intermediate=True
        )
        
        # Check output shape
        self.assertEqual(hr_features.shape, (self.num_hr_nodes, self.output_channels))
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(hr_features).all())
        
        # Check intermediate results
        self.assertIsNotNone(intermediate)
        required_keys = ['spatial_features', 'spectral_features', 'fused_features']
        for key in required_keys:
            self.assertIn(key, intermediate)
        
    def test_generate_method(self):
        """Test simplified generate interface."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Generate
        hr_features = self.generator.generate(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Check output shape
        self.assertEqual(hr_features.shape, (self.num_hr_nodes, self.output_channels))
        
    def test_gradient_flow(self):
        """Test that gradients flow properly through the generator."""
        
        # Create test data with gradient tracking
        lr_features = torch.randn(
            self.num_lr_nodes, self.input_channels, requires_grad=True
        ).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        hr_features, _ = self.generator(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Backward pass
        loss = hr_features.sum()
        loss.backward()
        
        # Check gradients exist
        self.assertIsNotNone(lr_features.grad)
        self.assertFalse(torch.isnan(lr_features.grad).any())
        
    def test_upsampling_ratio(self):
        """Test that generator produces correct upsampling ratio."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Generate
        hr_features = self.generator.generate(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Check upsampling ratio
        expected_ratio = self.num_hr_nodes / self.num_lr_nodes
        actual_ratio = hr_features.size(0) / lr_features.size(0)
        self.assertAlmostEqual(actual_ratio, expected_ratio, places=2)
        
    def test_parameter_count(self):
        """Test that network has reasonable number of parameters."""
        
        param_count = sum(p.numel() for p in self.generator.parameters())
        
        # Should have reasonable number of parameters
        self.assertGreater(param_count, 10000)
        self.assertLess(param_count, 10_000_000)


class TestLightweightHybridGenerator(unittest.TestCase):
    """Test lightweight hybrid generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_lr_nodes = 200
        self.num_hr_nodes = 800
        self.input_channels = 2
        self.output_channels = 2
        
        self.generator = LightweightHybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass of lightweight generator."""
        
        # Create test data
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        hr_features = self.generator(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Check output shape
        self.assertEqual(hr_features.shape, (self.num_hr_nodes, self.output_channels))
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(hr_features).all())
        
    def test_fewer_parameters(self):
        """Test that lightweight version has fewer parameters."""
        
        # Create full version for comparison
        full_generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64
        ).to(self.device)
        
        lightweight_params = sum(p.numel() for p in self.generator.parameters())
        full_params = sum(p.numel() for p in full_generator.parameters())
        
        # Lightweight should have fewer parameters
        self.assertLess(lightweight_params, full_params)


class TestFactoryFunction(unittest.TestCase):
    """Test factory function for creating generators."""
    
    def test_create_full_generator(self):
        """Test creating full hybrid generator."""
        
        config = {
            'model_type': 'full',
            'input_channels': 3,
            'output_channels': 3,
            'hidden_dim': 128
        }
        
        generator = create_hybrid_generator(config)
        self.assertIsInstance(generator, HybridGenerator)
        self.assertEqual(generator.input_channels, 3)
        self.assertEqual(generator.output_channels, 3)
        
    def test_create_lightweight_generator(self):
        """Test creating lightweight generator."""
        
        config = {
            'model_type': 'lightweight',
            'input_channels': 2,
            'output_channels': 2,
            'hidden_dim': 64
        }
        
        generator = create_hybrid_generator(config)
        self.assertIsInstance(generator, LightweightHybridGenerator)
        self.assertEqual(generator.input_channels, 2)
        
    def test_default_config(self):
        """Test factory with default configuration."""
        
        config = {}
        generator = create_hybrid_generator(config)
        self.assertIsInstance(generator, HybridGenerator)


class TestGeneratorProperties(unittest.TestCase):
    """Test mathematical and physical properties of generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_output_range(self):
        """Test that output values are in reasonable range."""
        
        num_lr_nodes = 100
        num_hr_nodes = 400
        
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            num_eigenvectors=50
        ).to(self.device)
        
        # Create normalized input
        lr_features = torch.randn(num_lr_nodes, 2).to(self.device)
        lr_features = F.normalize(lr_features, dim=-1)
        
        lr_edge_index = torch.randint(0, num_lr_nodes, (2, num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, num_hr_nodes, (2, num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, num_lr_nodes, (num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(num_lr_nodes, 3).to(self.device)
        
        with torch.no_grad():
            hr_features = generator.generate(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos
            )
        
        # Output should be finite
        self.assertTrue(torch.isfinite(hr_features).all())
        
        # Output should not explode
        self.assertTrue(hr_features.abs().max() < 100)
        
    def test_consistency(self):
        """Test that generator produces consistent outputs."""
        
        num_lr_nodes = 100
        num_hr_nodes = 400
        
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64
        ).to(self.device)
        generator.eval()
        
        # Create test data
        lr_features = torch.randn(num_lr_nodes, 2).to(self.device)
        lr_edge_index = torch.randint(0, num_lr_nodes, (2, num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, num_hr_nodes, (2, num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, num_lr_nodes, (num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(num_lr_nodes, 3).to(self.device)
        
        # Generate twice
        with torch.no_grad():
            output1 = generator.generate(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos
            )
            output2 = generator.generate(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos
            )
        
        # Outputs should be identical in eval mode
        self.assertTrue(torch.allclose(output1, output2, atol=1e-6))


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)
