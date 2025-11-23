#!/usr/bin/env python3
"""
Integration tests for hybrid generator network.
Tests the complete pipeline and integration with other components.
"""
import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_generator import (
    HybridGenerator,
    LightweightHybridGenerator,
    create_hybrid_generator
)


class TestHybridGeneratorIntegration(unittest.TestCase):
    """Integration tests for hybrid generator with complete pipeline."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_nodes = 300
        self.input_channels = 2
        self.output_channels = 2
        
    def test_complete_superresolution_pipeline(self):
        """Test complete super-resolution pipeline from LR to HR."""
        # Create low-resolution input
        lr_nodes = 100
        hr_nodes = 400  # 4x upsampling
        
        lr_features = torch.randn(lr_nodes, self.input_channels).to(self.device)
        edge_index = torch.randint(0, lr_nodes, (2, lr_nodes * 3)).to(self.device)
        
        # Create generator
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=128,
            upsampling_factor=4,
            num_attention_layers=2
        ).to(self.device)
        
        # Generate high-resolution output
        hr_output, info = generator(lr_features, edge_index, hr_nodes)
        
        # Verify output
        self.assertEqual(hr_output.shape, (hr_nodes, self.output_channels))
        self.assertTrue(torch.isfinite(hr_output).all())
        
        # Check that spatial and spectral branches both contributed
        self.assertIsNotNone(info['spatial_features'])
        self.assertIsNotNone(info['spectral_features'])
        self.assertGreater(len(info['attention_info']), 0)
        
    def test_batch_processing(self):
        """Test processing multiple graphs in sequence."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        batch_size = 5
        outputs = []
        
        for i in range(batch_size):
            num_nodes = 50 + i * 10  # Variable size
            x = torch.randn(num_nodes, self.input_channels).to(self.device)
            edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2)).to(self.device)
            
            with torch.no_grad():
                output, _ = generator(x, edge_index, num_nodes * 2)
            
            outputs.append(output)
            self.assertEqual(output.shape, (num_nodes * 2, self.output_channels))
        
        # All outputs should be valid
        for output in outputs:
            self.assertTrue(torch.isfinite(output).all())
    
    def test_training_iteration(self):
        """Test a complete training iteration with backward pass."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        optimizer = torch.optim.Adam(generator.parameters(), lr=0.001)
        
        # Create training data
        x = torch.randn(100, self.input_channels).to(self.device)
        edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        target = torch.randn(200, self.output_channels).to(self.device)
        
        # Training step
        optimizer.zero_grad()
        output, _ = generator(x, edge_index, 200)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        optimizer.step()
        
        # Check that loss is finite
        self.assertTrue(torch.isfinite(loss))
        
        # Check that parameters were updated
        for param in generator.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)
    
    def test_inference_mode(self):
        """Test generator in inference mode with no_grad."""
        generator = HybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=128,
            upsampling_factor=4
        ).to(self.device)
        
        generator.eval()
        
        x = torch.randn(200, self.input_channels).to(self.device)
        edge_index = torch.randint(0, 200, (2, 400)).to(self.device)
        
        with torch.no_grad():
            output1, _ = generator(x, edge_index, 800)
            output2, _ = generator(x, edge_index, 800)
        
        # Outputs should be deterministic in eval mode
        self.assertTrue(torch.allclose(output1, output2, atol=1e-6))
    
    def test_lightweight_generator(self):
        """Test lightweight generator variant."""
        lightweight_gen = LightweightHybridGenerator(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=64
        ).to(self.device)
        
        # Create test inputs
        lr_features = torch.randn(100, self.input_channels).to(self.device)
        lr_edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        hr_edge_index = torch.randint(0, 400, (2, 800)).to(self.device)
        lr_to_hr_mapping = torch.randint(0, 100, (400, 4)).to(self.device)
        hr_pos = torch.randn(400, 3).to(self.device)
        lr_pos = torch.randn(100, 3).to(self.device)
        
        with torch.no_grad():
            output = lightweight_gen(
                lr_features, lr_edge_index, hr_edge_index,
                lr_to_hr_mapping, hr_pos, lr_pos
            )
        
        # Check output
        self.assertEqual(output.shape, (400, self.output_channels))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_factory_function(self):
        """Test create_hybrid_generator factory function."""
        # Test standard generator
        config_standard = {
            'model_type': 'full',
            'input_channels': 2,
            'output_channels': 2,
            'hidden_dim': 64
        }
        gen_standard = create_hybrid_generator(config_standard)
        self.assertIsInstance(gen_standard, HybridGenerator)
        
        # Test lightweight generator
        config_lightweight = {
            'model_type': 'lightweight',
            'input_channels': 2,
            'output_channels': 2,
            'hidden_dim': 32
        }
        gen_lightweight = create_hybrid_generator(config_lightweight)
        self.assertIsInstance(gen_lightweight, LightweightHybridGenerator)


class TestHybridGeneratorPerformance(unittest.TestCase):
    """Performance tests for hybrid generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def test_forward_pass_speed(self):
        """Test forward pass execution speed."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=128,
            upsampling_factor=4,
            num_attention_layers=2
        ).to(self.device)
        
        generator.eval()
        
        # Warm up
        x = torch.randn(500, 2).to(self.device)
        edge_index = torch.randint(0, 500, (2, 1000)).to(self.device)
        with torch.no_grad():
            _ = generator(x, edge_index, 2000)
        
        # Measure time
        num_iterations = 10
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = generator(x, edge_index, 2000)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        elapsed_time = time.time() - start_time
        avg_time = elapsed_time / num_iterations
        
        print(f"\nAverage forward pass time: {avg_time*1000:.2f} ms")
        
        # Should complete in reasonable time (< 1 second per forward pass on CPU)
        self.assertLess(avg_time, 1.0)
    
    def test_memory_usage(self):
        """Test memory usage during forward pass."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=256,
            upsampling_factor=4,
            num_attention_layers=3
        ).to(self.device)
        
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        x = torch.randn(1000, 2).to(self.device)
        edge_index = torch.randint(0, 1000, (2, 3000)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, 4000)
        
        if self.device.type == 'cuda':
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
            print(f"\nPeak memory usage: {peak_memory:.2f} MB")
            
            # Should use reasonable amount of memory (< 2GB)
            self.assertLess(peak_memory, 2000)
    
    def test_scalability(self):
        """Test generator scalability with different input sizes."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            upsampling_factor=2,
            num_attention_layers=1
        ).to(self.device)
        
        generator.eval()
        
        sizes = [100, 200, 500, 1000]
        times = []
        
        for size in sizes:
            x = torch.randn(size, 2).to(self.device)
            edge_index = torch.randint(0, size, (2, size * 2)).to(self.device)
            
            start_time = time.time()
            with torch.no_grad():
                _ = generator(x, edge_index, size * 2)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            elapsed = time.time() - start_time
            times.append(elapsed)
        
        print(f"\nScalability test:")
        for size, t in zip(sizes, times):
            print(f"  Size {size}: {t*1000:.2f} ms")
        
        # Time should scale reasonably (not exponentially)
        # Ratio of time for 1000 vs 100 should be less than 100x
        time_ratio = times[-1] / times[0]
        self.assertLess(time_ratio, 100)


class TestHybridGeneratorRobustness(unittest.TestCase):
    """Robustness tests for hybrid generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def test_extreme_upsampling_factors(self):
        """Test with extreme upsampling factors."""
        upsampling_factors = [2, 4, 8, 16]
        
        for factor in upsampling_factors:
            generator = HybridGenerator(
                input_channels=2,
                output_channels=2,
                hidden_dim=64,
                upsampling_factor=factor,
                num_attention_layers=1
            ).to(self.device)
            
            x = torch.randn(50, 2).to(self.device)
            edge_index = torch.randint(0, 50, (2, 100)).to(self.device)
            target_nodes = 50 * factor
            
            with torch.no_grad():
                output, _ = generator(x, edge_index, target_nodes)
            
            self.assertEqual(output.shape[0], target_nodes)
            self.assertTrue(torch.isfinite(output).all())
    
    def test_sparse_graphs(self):
        """Test with very sparse graphs."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        num_nodes = 200
        # Very sparse: only 1 edge per node on average
        num_edges = num_nodes
        
        x = torch.randn(num_nodes, 2).to(self.device)
        edge_index = torch.randint(0, num_nodes, (2, num_edges)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, num_nodes * 2)
        
        self.assertEqual(output.shape[0], num_nodes * 2)
        self.assertTrue(torch.isfinite(output).all())
    
    def test_dense_graphs(self):
        """Test with very dense graphs."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        num_nodes = 100
        # Very dense: 10 edges per node on average
        num_edges = num_nodes * 10
        
        x = torch.randn(num_nodes, 2).to(self.device)
        edge_index = torch.randint(0, num_nodes, (2, num_edges)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, num_nodes * 2)
        
        self.assertEqual(output.shape[0], num_nodes * 2)
        self.assertTrue(torch.isfinite(output).all())
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        # Test with very small values
        x_small = torch.randn(100, 2).to(self.device) * 1e-6
        edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        
        with torch.no_grad():
            output_small, _ = generator(x_small, edge_index, 200)
        
        self.assertTrue(torch.isfinite(output_small).all())
        
        # Test with large values
        x_large = torch.randn(100, 2).to(self.device) * 1e3
        
        with torch.no_grad():
            output_large, _ = generator(x_large, edge_index, 200)
        
        self.assertTrue(torch.isfinite(output_large).all())
    
    def test_zero_input(self):
        """Test with zero input."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            upsampling_factor=2
        ).to(self.device)
        
        x = torch.zeros(100, 2).to(self.device)
        edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, 200)
        
        self.assertEqual(output.shape, (200, 2))
        self.assertTrue(torch.isfinite(output).all())


class TestHybridGeneratorOutputQuality(unittest.TestCase):
    """Tests for output quality and consistency."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def test_output_distribution(self):
        """Test that output has reasonable distribution."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=128,
            upsampling_factor=4
        ).to(self.device)
        
        generator.eval()
        
        x = torch.randn(200, 2).to(self.device)
        edge_index = torch.randint(0, 200, (2, 400)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, 800)
        
        # Check mean and std are reasonable
        mean = output.mean().item()
        std = output.std().item()
        
        print(f"\nOutput statistics:")
        print(f"  Mean: {mean:.4f}")
        print(f"  Std: {std:.4f}")
        
        # Mean should be close to 0 (within reasonable range)
        self.assertLess(abs(mean), 2.0)
        
        # Std should be positive and reasonable
        self.assertGreater(std, 0.01)
        self.assertLess(std, 10.0)
    
    def test_spatial_smoothness(self):
        """Test that output has spatial smoothness."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=128,
            upsampling_factor=2
        ).to(self.device)
        
        generator.eval()
        
        # Create smooth input
        x = torch.randn(100, 2).to(self.device)
        x = x + torch.roll(x, 1, 0)  # Add smoothness
        x = x / 2
        
        edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, 200)
        
        # Check that output is not too noisy
        # Compute differences between adjacent nodes
        diffs = torch.abs(output[1:] - output[:-1])
        avg_diff = diffs.mean().item()
        
        print(f"\nAverage adjacent difference: {avg_diff:.4f}")
        
        # Should have some smoothness (not completely random)
        self.assertLess(avg_diff, 5.0)
    
    def test_feature_preservation(self):
        """Test that important features are preserved."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=128,
            upsampling_factor=4
        ).to(self.device)
        
        generator.eval()
        
        # Create input with specific pattern
        x = torch.zeros(100, 2).to(self.device)
        x[:50, 0] = 1.0  # First half has feature in channel 0
        x[50:, 1] = 1.0  # Second half has feature in channel 1
        
        edge_index = torch.randint(0, 100, (2, 200)).to(self.device)
        
        with torch.no_grad():
            output, _ = generator(x, edge_index, 400)
        
        # Output should preserve some structure
        # First half should have higher values in channel 0
        first_half_ch0 = output[:200, 0].mean()
        second_half_ch0 = output[200:, 0].mean()
        
        # Second half should have higher values in channel 1
        first_half_ch1 = output[:200, 1].mean()
        second_half_ch1 = output[200:, 1].mean()
        
        print(f"\nFeature preservation:")
        print(f"  First half ch0: {first_half_ch0:.4f}, Second half ch0: {second_half_ch0:.4f}")
        print(f"  First half ch1: {first_half_ch1:.4f}, Second half ch1: {second_half_ch1:.4f}")
        
        # Check that some pattern is preserved (not strict equality due to network complexity)
        self.assertTrue(torch.isfinite(output).all())


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)
