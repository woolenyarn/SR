#!/usr/bin/env python3
"""
Unit tests for spectral domain generator components.
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.spectral_generator import (
    GraphFourierTransform,
    SpectralEnergyRecovery,
    SpectralReconstructionBranch,
    ChebyshevSpectralConv,
    create_spectral_branch
)


class TestGraphFourierTransform(unittest.TestCase):
    """Test Graph Fourier Transform layer."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_nodes = 100
        self.feature_dim = 64
        self.num_eigenvectors = 50
        
        self.gft = GraphFourierTransform(
            num_eigenvectors=self.num_eigenvectors,
            normalize=True
        ).to(self.device)
        
    def test_laplacian_computation(self):
        """Test Laplacian matrix computation."""
        
        # Create test edge index
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Compute Laplacian
        laplacian = self.gft.compute_laplacian(edge_index, self.num_nodes)
        
        # Check properties
        self.assertEqual(laplacian.shape, (self.num_nodes, self.num_nodes))
        
        # Laplacian should be symmetric
        self.assertTrue(torch.allclose(laplacian, laplacian.T, atol=1e-6))
        
        # Diagonal elements should be non-negative
        self.assertTrue((torch.diag(laplacian) >= 0).all())
        
    def test_eigendecomposition(self):
        """Test eigendecomposition of Laplacian."""
        
        # Create test Laplacian (use a simple one for testing)
        laplacian = torch.eye(self.num_nodes).to(self.device)
        laplacian[0, 1] = laplacian[1, 0] = -0.5
        
        # Compute eigendecomposition
        eigenvals, eigenvecs = self.gft.eigendecomposition(laplacian)
        
        # Check shapes
        expected_k = min(self.num_eigenvectors, self.num_nodes)
        self.assertEqual(eigenvals.shape, (expected_k,))
        self.assertEqual(eigenvecs.shape, (self.num_nodes, expected_k))
        
        # Eigenvalues should be sorted in ascending order
        self.assertTrue(torch.all(eigenvals[:-1] <= eigenvals[1:]))
        
        # Eigenvectors should be orthonormal
        gram_matrix = eigenvecs.T @ eigenvecs
        identity = torch.eye(expected_k, device=self.device)
        self.assertTrue(torch.allclose(gram_matrix, identity, atol=1e-4))
        
    def test_forward_pass(self):
        """Test forward pass of GFT."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Forward pass
        spectral_features, spectral_coords, eigenvals, eigenvecs = self.gft(
            x, edge_index, return_spectral_coords=True
        )
        
        # Check output shapes
        expected_k = min(self.num_eigenvectors, self.num_nodes)
        self.assertEqual(spectral_features.shape, (expected_k, self.feature_dim))
        self.assertEqual(spectral_coords.shape, (self.num_nodes, expected_k))
        self.assertEqual(eigenvals.shape, (expected_k,))
        self.assertEqual(eigenvecs.shape, (self.num_nodes, expected_k))
        
        # Check that outputs are finite
        self.assertTrue(torch.isfinite(spectral_features).all())
        self.assertTrue(torch.isfinite(eigenvals).all())
        self.assertTrue(torch.isfinite(eigenvecs).all())


class TestSpectralEnergyRecovery(unittest.TestCase):
    """Test Spectral Energy Recovery module."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_dim = 64
        self.hidden_dim = 128
        self.num_eigenvectors = 100
        self.num_frequency_bands = 8
        
        self.energy_recovery = SpectralEnergyRecovery(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_frequency_bands=self.num_frequency_bands
        ).to(self.device)
        
    def test_frequency_band_creation(self):
        """Test frequency band creation."""
        
        # Create test eigenvalues
        eigenvals = torch.linspace(0, 2, self.num_eigenvectors).to(self.device)
        
        # Create frequency bands
        bands = self.energy_recovery.create_frequency_bands(eigenvals)
        
        # Check number of bands
        self.assertEqual(len(bands), self.num_frequency_bands)
        
        # Check that all eigenvalues are covered
        total_mask = torch.zeros_like(eigenvals, dtype=torch.bool)
        for band in bands:
            total_mask |= band
        
        # Most eigenvalues should be covered (allowing for some overlap)
        coverage = total_mask.sum().float() / len(eigenvals)
        self.assertGreater(coverage, 0.8)
        
    def test_forward_pass(self):
        """Test forward pass of energy recovery."""
        
        # Create test data
        spectral_features = torch.randn(self.num_eigenvectors, self.input_dim).to(self.device)
        eigenvals = torch.linspace(0, 2, self.num_eigenvectors).to(self.device)
        
        # Forward pass
        enhanced_features = self.energy_recovery(spectral_features, eigenvals)
        
        # Check output shape
        self.assertEqual(enhanced_features.shape, spectral_features.shape)
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(enhanced_features).all())
        
        # Enhanced features should be different from input
        self.assertFalse(torch.allclose(enhanced_features, spectral_features))


class TestSpectralReconstructionBranch(unittest.TestCase):
    """Test complete spectral reconstruction branch."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_channels = 2
        self.output_channels = 2
        self.num_nodes = 200
        
        self.spectral_branch = SpectralReconstructionBranch(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_dim=128,
            num_eigenvectors=100
        ).to(self.device)
        
    def test_end_to_end_forward(self):
        """Test complete forward pass through spectral branch."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.input_channels).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Forward pass
        output, spectral_info = self.spectral_branch(x, edge_index)
        
        # Check output shape
        self.assertEqual(output.shape, (self.num_nodes, self.output_channels))
        
        # Check spectral info contents
        required_keys = ['eigenvals', 'eigenvecs', 'spectral_features', 'enhanced_spectral', 'spectral_coords']
        for key in required_keys:
            self.assertIn(key, spectral_info)
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(output).all())
        
    def test_gradient_flow(self):
        """Test that gradients flow properly through the branch."""
        
        # Create test data with gradient tracking
        x = torch.randn(self.num_nodes, self.input_channels, requires_grad=True).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Forward pass
        output, _ = self.spectral_branch(x, edge_index)
        
        # Backward pass
        loss = output.sum()
        loss.backward()
        
        # Check gradients exist
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())
        
    def test_parameter_count(self):
        """Test that network has reasonable number of parameters."""
        
        param_count = sum(p.numel() for p in self.spectral_branch.parameters())
        
        # Should have reasonable number of parameters
        self.assertGreater(param_count, 1000)
        self.assertLess(param_count, 5_000_000)


class TestChebyshevSpectralConv(unittest.TestCase):
    """Test Chebyshev spectral convolution."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.in_channels = 32
        self.out_channels = 64
        self.num_nodes = 150
        self.K = 10
        
        self.chebyshev_conv = ChebyshevSpectralConv(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            K=self.K
        ).to(self.device)
        
    def test_chebyshev_basis(self):
        """Test Chebyshev polynomial basis computation."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.in_channels).to(self.device)
        laplacian = torch.eye(self.num_nodes).to(self.device)
        
        # Compute basis
        basis = self.chebyshev_conv.chebyshev_basis(laplacian, x)
        
        # Check number of basis functions
        self.assertEqual(len(basis), self.K)
        
        # Check shapes
        for i, basis_func in enumerate(basis):
            self.assertEqual(basis_func.shape, x.shape)
            
        # T_0 should be identity
        self.assertTrue(torch.allclose(basis[0], x))
        
    def test_forward_pass(self):
        """Test forward pass of Chebyshev convolution."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.in_channels).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Forward pass
        output = self.chebyshev_conv(x, edge_index)
        
        # Check output shape
        self.assertEqual(output.shape, (self.num_nodes, self.out_channels))
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(output).all())


class TestFactoryFunction(unittest.TestCase):
    """Test factory function for creating spectral branch."""
    
    def test_create_spectral_branch(self):
        """Test factory function with different configurations."""
        
        # Test default config
        config = {}
        branch = create_spectral_branch(config)
        self.assertIsInstance(branch, SpectralReconstructionBranch)
        
        # Test custom config
        config = {
            'input_channels': 3,
            'output_channels': 3,
            'hidden_dim': 512,
            'num_eigenvectors': 256,
            'num_frequency_bands': 16,
            'dropout': 0.2
        }
        branch = create_spectral_branch(config)
        self.assertEqual(branch.input_channels, 3)
        self.assertEqual(branch.output_channels, 3)
        self.assertEqual(branch.hidden_dim, 512)


class TestSpectralConsistency(unittest.TestCase):
    """Test spectral domain consistency and properties."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_parseval_theorem(self):
        """Test that Parseval's theorem approximately holds."""
        
        # Create simple test case
        num_nodes = 50
        feature_dim = 2
        
        gft = GraphFourierTransform(num_eigenvectors=num_nodes).to(self.device)
        
        # Create test data
        x = torch.randn(num_nodes, feature_dim).to(self.device)
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2)).to(self.device)
        
        # Forward transform
        spectral_features, _, eigenvals, eigenvecs = gft(x, edge_index)
        
        # Inverse transform
        reconstructed = eigenvecs @ spectral_features
        
        # Check reconstruction quality (should be close to original)
        reconstruction_error = torch.norm(x - reconstructed) / torch.norm(x)
        self.assertLess(reconstruction_error.item(), 0.1)  # Less than 10% error
        
    def test_frequency_ordering(self):
        """Test that frequency components are properly ordered."""
        
        num_nodes = 100
        gft = GraphFourierTransform(num_eigenvectors=50).to(self.device)
        
        # Create test data
        x = torch.randn(num_nodes, 2).to(self.device)
        edge_index = torch.randint(0, num_nodes, (2, num_nodes * 2)).to(self.device)
        
        # Forward transform
        _, _, eigenvals, _ = gft(x, edge_index)
        
        # Check that eigenvalues are sorted
        self.assertTrue(torch.all(eigenvals[:-1] <= eigenvals[1:]))
        
        # First eigenvalue should be close to 0 (constant component)
        self.assertLess(eigenvals[0].item(), 0.1)


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)