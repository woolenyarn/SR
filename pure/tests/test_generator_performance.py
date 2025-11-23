#!/usr/bin/env python3
"""
Performance and benchmark tests for generator network - Task 4.5
Tests memory usage, inference speed, and scalability.
"""
import unittest
import torch
import time
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_generator import HybridGenerator


class TestGeneratorPerformance(unittest.TestCase):
    """Test performance characteristics of generator."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_inference_speed(self):
        """Test inference speed for different configurations."""
        configs = [
            {"name": "Small", "lr_nodes": 50, "hr_nodes": 200, "hidden_dim": 32},
            {"name": "Medium", "lr_nodes": 100, "hr_nodes": 400, "hidden_dim": 64},
            {"name": "Large", "lr_nodes": 200, "hr_nodes": 800, "hidden_dim": 128}
        ]
        
        print(f"\n{'='*60}")
        print("GENERATOR PERFORMANCE BENCHMARK")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"{'Config':<10} {'Nodes':<15} {'Time (ms)':<12} {'Memory (MB)':<12}")
        print(f"{'-'*60}")
        
        for config in configs:
            generator = HybridGenerator(
                input_channels=2,
                output_channels=2,
                hidden_dim=config["hidden_dim"],
                num_upsample_layers=1,
                num_residual_blocks=1,
                num_eigenvectors=min(config["lr_nodes"], 64),
                num_attention_heads=4
            ).to(self.device)
            
            generator.eval()
            
            # Create test inputs
            lr_features = torch.randn(config["lr_nodes"], 2).to(self.device)
            lr_edge_index = torch.randint(0, config["lr_nodes"], 
                                        (2, config["lr_nodes"] * 2)).to(self.device)
            hr_edge_index = torch.randint(0, config["hr_nodes"], 
                                        (2, config["hr_nodes"] * 2)).to(self.device)
            lr_to_hr_mapping = torch.randint(0, config["lr_nodes"], 
                                           (config["hr_nodes"], 4)).to(self.device)
            hr_pos = torch.randn(config["hr_nodes"], 3).to(self.device)
            lr_pos = torch.randn(config["lr_nodes"], 3).to(self.device)
            
            # Warm up
            with torch.no_grad():
                _ = generator(lr_features, lr_edge_index, hr_edge_index,
                            lr_to_hr_mapping, hr_pos, lr_pos)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            
            # Benchmark
            num_runs = 5
            start_time = time.time()
            
            with torch.no_grad():
                for _ in range(num_runs):
                    _ = generator(lr_features, lr_edge_index, hr_edge_index,
                                lr_to_hr_mapping, hr_pos, lr_pos)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            elapsed_time = (time.time() - start_time) / num_runs * 1000  # ms
            
            # Memory usage
            if self.device.type == 'cuda':
                memory_mb = torch.cuda.max_memory_allocated() / 1024**2
            else:
                memory_mb = 0  # Not easily measurable on CPU
            
            nodes_str = f"{config['lr_nodes']}→{config['hr_nodes']}"
            print(f"{config['name']:<10} {nodes_str:<15} {elapsed_time:<12.2f} {memory_mb:<12.1f}")
            
            # Performance assertions
            self.assertLess(elapsed_time, 5000, f"Inference too slow for {config['name']}")
            if self.device.type == 'cuda':
                self.assertLess(memory_mb, 2000, f"Memory usage too high for {config['name']}")
        
        print(f"{'-'*60}")
    
    def test_parameter_count(self):
        """Test parameter count for different configurations."""
        configs = [
            {"hidden_dim": 32, "expected_max": 100_000},
            {"hidden_dim": 64, "expected_max": 500_000},
            {"hidden_dim": 128, "expected_max": 2_000_000}
        ]
        
        print(f"\nPARAMETER COUNT ANALYSIS")
        print(f"{'-'*40}")
        print(f"{'Hidden Dim':<12} {'Parameters':<12} {'Size (MB)':<10}")
        print(f"{'-'*40}")
        
        for config in configs:
            generator = HybridGenerator(
                input_channels=2,
                output_channels=2,
                hidden_dim=config["hidden_dim"],
                num_upsample_layers=2,
                num_residual_blocks=1,
                num_eigenvectors=64,
                num_attention_heads=8
            )
            
            param_count = sum(p.numel() for p in generator.parameters())
            size_mb = param_count * 4 / 1024**2  # Assuming float32
            
            print(f"{config['hidden_dim']:<12} {param_count:<12,} {size_mb:<10.2f}")
            
            # Assert reasonable parameter count
            self.assertLess(param_count, config["expected_max"],
                           f"Too many parameters for hidden_dim={config['hidden_dim']}")
        
        print(f"{'-'*40}")
    
    def test_scalability(self):
        """Test how performance scales with input size."""
        generator = HybridGenerator(
            input_channels=2,
            output_channels=2,
            hidden_dim=64,
            num_upsample_layers=1,
            num_residual_blocks=1,
            num_eigenvectors=32,
            num_attention_heads=4
        ).to(self.device)
        
        generator.eval()
        
        sizes = [50, 100, 200, 400]
        times = []
        
        print(f"\nSCALABILITY TEST")
        print(f"{'-'*30}")
        print(f"{'LR Nodes':<10} {'Time (ms)':<12}")
        print(f"{'-'*30}")
        
        for lr_nodes in sizes:
            hr_nodes = lr_nodes * 4
            
            # Create inputs
            lr_features = torch.randn(lr_nodes, 2).to(self.device)
            lr_edge_index = torch.randint(0, lr_nodes, (2, lr_nodes * 2)).to(self.device)
            hr_edge_index = torch.randint(0, hr_nodes, (2, hr_nodes * 2)).to(self.device)
            lr_to_hr_mapping = torch.randint(0, lr_nodes, (hr_nodes, 4)).to(self.device)
            hr_pos = torch.randn(hr_nodes, 3).to(self.device)
            lr_pos = torch.randn(lr_nodes, 3).to(self.device)
            
            # Benchmark
            start_time = time.time()
            with torch.no_grad():
                _ = generator(lr_features, lr_edge_index, hr_edge_index,
                            lr_to_hr_mapping, hr_pos, lr_pos)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            
            elapsed_time = (time.time() - start_time) * 1000
            times.append(elapsed_time)
            
            print(f"{lr_nodes:<10} {elapsed_time:<12.2f}")
        
        print(f"{'-'*30}")
        
        # Check that scaling is reasonable (not exponential)
        for i in range(1, len(times)):
            scale_factor = sizes[i] / sizes[i-1]
            time_ratio = times[i] / times[i-1]
            
            # Time should not increase more than quadratically with size
            self.assertLess(time_ratio, scale_factor**2.5,
                           f"Poor scaling: {scale_factor}x size → {time_ratio:.2f}x time")


if __name__ == '__main__':
    # Run performance tests
    unittest.main(verbosity=2)