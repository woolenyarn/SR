#!/usr/bin/env python3
"""
Unit tests for generator network components - Task 4.5
Tests output dimensions, gradient propagation, and numerical stability.
"""
import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_generator import HybridGenerator


class TestGeneratorDimensions(unittest.TestCase):
    """Test output dimensions of generator components."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_lr_nodes = 100
        self.num_hr_nodes = 400
        self.input_channels = 2
        self.output_channels = 2
        self.hidden_dim = 64
        
    def test_hybrid_generator_output_dimensions(self):
        """Test HybridGenerator produces correct output dimensions."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=self.hidden_dim,
            num_upsample_layers=2,
            num_residual_blocks=1,
            num_eigenvectors=64,
            num_attention_heads=8
        ).to(self.device)
        
        # Create test inputs
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        with torch.no_grad():
            output, intermediate = generator(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos,
                return_intermediate=True
            )
        
        # Check output dimensions
        expected_shape = (self.num_hr_nodes, self.output_channels)
        self.assertEqual(output.shape, expected_shape,
                        f"Expected {expected_shape}, got {output.shape}")
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all(),
                       "Generator output contains NaN or Inf")
        
        # Check intermediate results exist
        self.assertIsNotNone(intermediate)
        required_keys = ['spatial_features', 'spectral_features', 'fused_features']
        for key in required_keys:
            self.assertIn(key, intermediate, f"Missing intermediate key: {key}")


class TestGeneratorGradients(unittest.TestCase):
    """Test gradient propagation through generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_lr_nodes = 50
        self.num_hr_nodes = 200
        self.input_channels = 2
        self.output_channels = 2
        self.hidden_dim = 32
        
    def test_gradient_flow(self):
        """Test gradient flow through complete generator."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=self.hidden_dim,
            num_upsample_layers=1,
            num_residual_blocks=1,
            num_eigenvectors=32,
            num_attention_heads=4
        ).to(self.device)
        
        # Create test inputs with gradient tracking
        lr_features = torch.randn(self.num_lr_nodes, self.input_channels, 
                                requires_grad=True).to(self.device)
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Forward pass
        output, _ = generator(
            lr_features, lr_edge_index, hr_edge_index,
            lr_to_hr_mapping, hr_pos, lr_pos
        )
        
        # Backward pass
        loss = output.sum()
        loss.backward()
        
        # Check input gradients
        self.assertIsNotNone(lr_features.grad, "Input gradients are None")
        self.assertTrue(torch.isfinite(lr_features.grad).all(), 
                       "Input gradients contain NaN or Inf")
        
        # Check parameter gradients exist (skip unused parameters)
        param_count = 0
        params_with_grad = 0
        for name, param in generator.named_parameters():
            if param.requires_grad:
                param_count += 1
                if param.grad is not None:
                    params_with_grad += 1
                    self.assertTrue(torch.isfinite(param.grad).all(),
                                   f"Parameter {name} has non-finite gradients")
        
        self.assertGreater(param_count, 0, "No parameters found")
        self.assertGreater(params_with_grad, param_count * 0.8, 
                          f"Too few parameters have gradients: {params_with_grad}/{param_count}")


class TestGeneratorStability(unittest.TestCase):
    """Test numerical stability of generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_lr_nodes = 50
        self.num_hr_nodes = 200
        self.input_channels = 2
        self.output_channels = 2
        self.hidden_dim = 32
        
    def test_extreme_values(self):
        """Test generator with extreme input values."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=self.hidden_dim,
            num_upsample_layers=1,
            num_residual_blocks=1,
            num_eigenvectors=32,
            num_attention_heads=4
        ).to(self.device)
        
        # Common inputs
        lr_edge_index = torch.randint(0, self.num_lr_nodes, (2, self.num_lr_nodes * 2)).to(self.device)
        hr_edge_index = torch.randint(0, self.num_hr_nodes, (2, self.num_hr_nodes * 2)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, self.num_lr_nodes, (self.num_hr_nodes, 4)).to(self.device)
        hr_pos = torch.randn(self.num_hr_nodes, 3).to(self.device)
        lr_pos = torch.randn(self.num_lr_nodes, 3).to(self.device)
        
        # Test cases
        test_cases = [
            ("small values", torch.randn(self.num_lr_nodes, self.input_channels).to(self.device) * 1e-6),
            ("large values", torch.randn(self.num_lr_nodes, self.input_channels).to(self.device) * 1e3),
            ("zero values", torch.zeros(self.num_lr_nodes, self.input_channels).to(self.device))
        ]
        
        for case_name, lr_features in test_cases:
            with self.subTest(case=case_name):
                with torch.no_grad():
                    output, _ = generator(
                        lr_features, lr_edge_index, hr_edge_index,
                        lr_to_hr_mapping, hr_pos, lr_pos
                    )
                
                # Check output is finite
                self.assertTrue(torch.isfinite(output).all(),
                               f"Output contains NaN or Inf for {case_name}")
                
                # Check output shape
                self.assertEqual(output.shape, (self.num_hr_nodes, self.output_channels))
    
    def test_different_sizes(self):
        """Test generator with different graph sizes."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=self.hidden_dim,
            num_upsample_layers=1,
            num_residual_blocks=1,
            num_eigenvectors=16,
            num_attention_heads=4
        ).to(self.device)
        
        test_sizes = [(20, 80), (50, 200), (100, 400)]
        
        for lr_size, hr_size in test_sizes:
            with self.subTest(lr_size=lr_size, hr_size=hr_size):
                # Create inputs
                lr_features = torch.randn(lr_size, self.input_channels).to(self.device)
                lr_edge_index = torch.randint(0, lr_size, (2, lr_size * 2)).to(self.device)
                hr_edge_index = torch.randint(0, hr_size, (2, hr_size * 2)).to(self.device)
                lr_to_hr_mapping = torch.randint(0, lr_size, (hr_size, 4)).to(self.device)
                hr_pos = torch.randn(hr_size, 3).to(self.device)
                lr_pos = torch.randn(lr_size, 3).to(self.device)
                
                with torch.no_grad():
                    output, _ = generator(
                        lr_features, lr_edge_index, hr_edge_index,
                        lr_to_hr_mapping, hr_pos, lr_pos
                    )
                
                # Check output
                self.assertEqual(output.shape, (hr_size, self.output_channels))
                self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)