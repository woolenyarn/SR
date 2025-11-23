#!/usr/bin/env python3
"""
Unit tests for hybrid attention mechanism components.
"""

import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_attention import (
    SpatialAttention,
    SpectralAttention,
    HybridAttentionLayer,
    AdaptiveFeatureFusion,
    CrossDomainAttention,
    create_hybrid_attention
)


class TestSpatialAttention(unittest.TestCase):
    """Test spatial attention mechanism."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_nodes = 100
        self.feature_dim = 64
        self.num_heads = 8
        
        self.spatial_attn = SpatialAttention(
            feature_dim=self.feature_dim,
            num_heads=self.num_heads
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass of spatial attention."""
        
        # Create test data
        x = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        
        # Forward pass
        output, attention_weights = self.spatial_attn(x, edge_index, return_attention=True)
        
        # Check output shape
        self.assertEqual(output.shape, x.shape)
        
        # Check attention weights shape
        self.assertEqual(attention_weights.shape, (self.num_nodes, self.num_nodes))
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(output).all())
        
        # Check that attention weights are non-negative
        self.assertTrue((attention_weights >= 0).all())
        
    def test_without_edges(self):
        """Test spatial attention without edge constraints."""
        
        x = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        
        # Forward pass without edge_index
        output, _ = self.spatial_attn(x, edge_index=None, return_attention=False)
        
        # Check output shape
        self.assertEqual(output.shape, x.shape)
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all())


class TestSpectralAttention(unittest.TestCase):
    """Test spectral attention mechanism."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_eigenvectors = 50
        self.feature_dim = 64
        self.num_heads = 8
        
        self.spectral_attn = SpectralAttention(
            feature_dim=self.feature_dim,
            num_heads=self.num_heads
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass of spectral attention."""
        
        # Create test data
        spectral_features = torch.randn(self.num_eigenvectors, self.feature_dim).to(self.device)
        eigenvals = torch.linspace(0, 2, self.num_eigenvectors).to(self.device)
        
        # Forward pass
        output, attention_weights = self.spectral_attn(
            spectral_features, eigenvals, return_attention=True
        )
        
        # Check output shape
        self.assertEqual(output.shape, spectral_features.shape)
        
        # Check attention weights shape
        self.assertEqual(attention_weights.shape, (self.num_eigenvectors, self.num_eigenvectors))
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all())
        
    def test_without_eigenvalues(self):
        """Test spectral attention without eigenvalue encoding."""
        
        spectral_features = torch.randn(self.num_eigenvectors, self.feature_dim).to(self.device)
        
        # Forward pass without eigenvals
        output, _ = self.spectral_attn(spectral_features, eigenvals=None)
        
        # Check output shape
        self.assertEqual(output.shape, spectral_features.shape)


class TestHybridAttentionLayer(unittest.TestCase):
    """Test complete hybrid attention layer."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_nodes = 200
        self.num_eigenvectors = 100
        self.feature_dim = 128
        
        self.hybrid_attn = HybridAttentionLayer(
            feature_dim=self.feature_dim,
            num_heads=8,
            fusion_method='adaptive'
        ).to(self.device)
        
    def test_end_to_end_forward(self):
        """Test complete forward pass through hybrid attention."""
        
        # Create test data
        spatial_features = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        spectral_features = torch.randn(self.num_eigenvectors, self.feature_dim).to(self.device)
        edge_index = torch.randint(0, self.num_nodes, (2, self.num_nodes * 2)).to(self.device)
        eigenvals = torch.linspace(0, 2, self.num_eigenvectors).to(self.device)
        eigenvecs = torch.randn(self.num_nodes, self.num_eigenvectors).to(self.device)
        eigenvecs = F.normalize(eigenvecs, dim=0)
        
        # Forward pass
        fused_features, attention_info = self.hybrid_attn(
            spatial_features, spectral_features,
            edge_index, eigenvals, eigenvecs
        )
        
        # Check output shape
        self.assertEqual(fused_features.shape, (self.num_nodes, self.feature_dim))
        
        # Check attention info contents
        required_keys = ['spatial_attention', 'spectral_attention', 'fusion_weights']
        for key in required_keys:
            self.assertIn(key, attention_info)
        
        # Check fusion weights sum to 1
        if attention_info['fusion_weights'] is not None:
            fusion_sums = attention_info['fusion_weights'].sum(dim=-1)
            self.assertTrue(torch.allclose(fusion_sums, torch.ones_like(fusion_sums), atol=1e-5))
        
    def test_different_fusion_methods(self):
        """Test different fusion methods."""
        
        fusion_methods = ['adaptive', 'concat', 'add']
        
        for method in fusion_methods:
            hybrid_attn = HybridAttentionLayer(
                feature_dim=self.feature_dim,
                num_heads=8,
                fusion_method=method
            ).to(self.device)
            
            spatial_features = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
            spectral_features = torch.randn(self.num_eigenvectors, self.feature_dim).to(self.device)
            eigenvecs = torch.randn(self.num_nodes, self.num_eigenvectors).to(self.device)
            eigenvecs = F.normalize(eigenvecs, dim=0)
            
            fused_features, _ = hybrid_attn(
                spatial_features, spectral_features,
                eigenvecs=eigenvecs
            )
            
            self.assertEqual(fused_features.shape, (self.num_nodes, self.feature_dim))
            self.assertTrue(torch.isfinite(fused_features).all())
            
    def test_gradient_flow(self):
        """Test that gradients flow properly through the layer."""
        
        # Create test data with gradient tracking
        spatial_features = torch.randn(
            self.num_nodes, self.feature_dim, requires_grad=True
        ).to(self.device)
        spectral_features = torch.randn(
            self.num_eigenvectors, self.feature_dim, requires_grad=True
        ).to(self.device)
        eigenvecs = torch.randn(self.num_nodes, self.num_eigenvectors).to(self.device)
        eigenvecs = F.normalize(eigenvecs, dim=0)
        
        # Forward pass
        fused_features, _ = self.hybrid_attn(
            spatial_features, spectral_features,
            eigenvecs=eigenvecs
        )
        
        # Backward pass
        loss = fused_features.sum()
        loss.backward()
        
        # Check gradients exist
        self.assertIsNotNone(spatial_features.grad)
        self.assertIsNotNone(spectral_features.grad)
        self.assertFalse(torch.isnan(spatial_features.grad).any())
        self.assertFalse(torch.isnan(spectral_features.grad).any())


class TestAdaptiveFeatureFusion(unittest.TestCase):
    """Test adaptive feature fusion module."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_nodes = 150
        self.feature_dim = 64
        self.num_sources = 3
        
        self.fusion = AdaptiveFeatureFusion(
            feature_dim=self.feature_dim,
            num_sources=self.num_sources
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass of adaptive fusion."""
        
        # Create test data
        features = [
            torch.randn(self.num_nodes, self.feature_dim).to(self.device)
            for _ in range(self.num_sources)
        ]
        
        # Forward pass
        fused_features, fusion_weights = self.fusion(*features)
        
        # Check output shape
        self.assertEqual(fused_features.shape, (self.num_nodes, self.feature_dim))
        
        # Check fusion weights shape
        self.assertEqual(fusion_weights.shape, (self.num_nodes, self.num_sources))
        
        # Fusion weights should sum to 1
        weight_sums = fusion_weights.sum(dim=-1)
        self.assertTrue(torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5))
        
    def test_two_source_fusion(self):
        """Test fusion with two sources."""
        
        fusion = AdaptiveFeatureFusion(
            feature_dim=self.feature_dim,
            num_sources=2
        ).to(self.device)
        
        feature1 = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        feature2 = torch.randn(self.num_nodes, self.feature_dim).to(self.device)
        
        fused_features, fusion_weights = fusion(feature1, feature2)
        
        self.assertEqual(fused_features.shape, (self.num_nodes, self.feature_dim))
        self.assertEqual(fusion_weights.shape, (self.num_nodes, 2))


class TestCrossDomainAttention(unittest.TestCase):
    """Test cross-domain attention mechanism."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_query = 200
        self.num_kv = 100
        self.feature_dim = 64
        
        self.cross_attn = CrossDomainAttention(
            feature_dim=self.feature_dim,
            num_heads=8
        ).to(self.device)
        
    def test_forward_pass(self):
        """Test forward pass of cross-domain attention."""
        
        # Create test data
        query_features = torch.randn(self.num_query, self.feature_dim).to(self.device)
        kv_features = torch.randn(self.num_kv, self.feature_dim).to(self.device)
        
        # Forward pass
        output = self.cross_attn(query_features, kv_features)
        
        # Check output shape (should match query shape)
        self.assertEqual(output.shape, query_features.shape)
        
        # Check output is finite
        self.assertTrue(torch.isfinite(output).all())
        
    def test_self_attention(self):
        """Test cross-domain attention as self-attention."""
        
        features = torch.randn(self.num_query, self.feature_dim).to(self.device)
        
        # Use same features for query and key-value
        output = self.cross_attn(features, features)
        
        # Check output shape
        self.assertEqual(output.shape, features.shape)


class TestFactoryFunction(unittest.TestCase):
    """Test factory function for creating hybrid attention."""
    
    def test_create_hybrid_attention(self):
        """Test factory function with different configurations."""
        
        # Test default config
        config = {}
        hybrid_attn = create_hybrid_attention(config)
        self.assertIsInstance(hybrid_attn, HybridAttentionLayer)
        
        # Test custom config
        config = {
            'feature_dim': 256,
            'num_heads': 16,
            'dropout': 0.2,
            'fusion_method': 'concat'
        }
        hybrid_attn = create_hybrid_attention(config)
        self.assertEqual(hybrid_attn.feature_dim, 256)
        self.assertEqual(hybrid_attn.num_heads, 16)
        self.assertEqual(hybrid_attn.fusion_method, 'concat')


class TestAttentionProperties(unittest.TestCase):
    """Test mathematical properties of attention mechanisms."""
    
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_attention_weights_normalization(self):
        """Test that attention weights are properly normalized."""
        
        num_nodes = 50
        feature_dim = 32
        
        spatial_attn = SpatialAttention(feature_dim, num_heads=4).to(self.device)
        
        x = torch.randn(num_nodes, feature_dim).to(self.device)
        output, attention_weights = spatial_attn(x, return_attention=True)
        
        # Check that output is finite
        self.assertTrue(torch.isfinite(output).all())
        
        # Check that attention weights are non-negative
        self.assertTrue((attention_weights >= 0).all())
        
        # Check that attention weights have reasonable values
        self.assertTrue((attention_weights <= 1.0).all())
        
    def test_fusion_weight_properties(self):
        """Test properties of fusion weights."""
        
        num_nodes = 100
        feature_dim = 64
        
        hybrid_attn = HybridAttentionLayer(
            feature_dim=feature_dim,
            fusion_method='adaptive'
        ).to(self.device)
        
        spatial_features = torch.randn(num_nodes, feature_dim).to(self.device)
        spectral_features = torch.randn(num_nodes // 2, feature_dim).to(self.device)
        eigenvecs = torch.randn(num_nodes, num_nodes // 2).to(self.device)
        eigenvecs = F.normalize(eigenvecs, dim=0)
        
        _, attention_info = hybrid_attn(
            spatial_features, spectral_features,
            eigenvecs=eigenvecs
        )
        
        if attention_info['fusion_weights'] is not None:
            fusion_weights = attention_info['fusion_weights']
            
            # Weights should be non-negative
            self.assertTrue((fusion_weights >= 0).all())
            
            # Weights should sum to 1
            weight_sums = fusion_weights.sum(dim=-1)
            self.assertTrue(torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5))


if __name__ == '__main__':
    # Set random seed for reproducible tests
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main(verbosity=2)
