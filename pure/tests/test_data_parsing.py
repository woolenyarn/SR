"""
Unit tests for data parsing modules.

This module contains comprehensive tests for:
- PLT file parsing functionality
- Graph construction from parsed data
- Error handling and edge cases
- Data validation
"""

import unittest
import numpy as np
import torch
import tempfile
import os
from pathlib import Path
import sys

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

try:
    from src.data.parser import PLTDataParser, safe_parse_plt
    from src.data.graph_builder import GraphBuilder
    from src.data.structures import PLTFileInfo, DataParsingError, GraphConstructionError
except ImportError:
    # Alternative import method
    sys.path.insert(0, str(project_root))
    from src.data.parser import PLTDataParser, safe_parse_plt
    from src.data.graph_builder import GraphBuilder
    from src.data.structures import PLTFileInfo, DataParsingError, GraphConstructionError


class TestPLTDataParser(unittest.TestCase):
    """Test cases for PLT data parser."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.parser = PLTDataParser()
        self.test_data_path = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
        
        # Create a simple test PLT file
        self.simple_plt_content = '''TITLE = "Test CFD Data"
VARIABLES = "X" "Y" "Z" "P" "T"
ZONE T="TEST"
Nodes=4, Elements=2, ZONETYPE=FETriangle
DATAPACKING=POINT
DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)
0.0 0.0 0.0 100.0 300.0
1.0 0.0 0.0 101.0 301.0
0.5 1.0 0.0 102.0 302.0
0.5 0.5 1.0 103.0 303.0
1 2 3
2 3 4
'''
    
    def test_parse_real_plt_file(self):
        """Test parsing of real PLT file."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        data = self.parser.parse_plt_file(self.test_data_path)
        
        # Check basic structure
        self.assertIn('file_info', data)
        self.assertIn('nodes', data)
        self.assertIn('features', data)
        self.assertIn('connectivity', data)
        self.assertIn('metadata', data)
        
        # Check data types
        self.assertIsInstance(data['file_info'], PLTFileInfo)
        self.assertIsInstance(data['nodes'], np.ndarray)
        self.assertIsInstance(data['features'], np.ndarray)
        self.assertIsInstance(data['connectivity'], np.ndarray)
        
        # Check dimensions
        self.assertEqual(data['nodes'].shape[1], 3)  # X, Y, Z coordinates
        self.assertGreater(data['nodes'].shape[0], 0)  # Should have nodes
        
        # Check file info
        file_info = data['file_info']
        self.assertIn('X', file_info.variables)
        self.assertIn('Y', file_info.variables)
        self.assertIn('Z', file_info.variables)
        self.assertGreater(file_info.num_nodes, 0)
        self.assertGreater(file_info.num_elements, 0)
    
    def test_parse_simple_plt_file(self):
        """Test parsing of simple PLT file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.plt', delete=False) as f:
            f.write(self.simple_plt_content)
            temp_path = f.name
        
        try:
            data = self.parser.parse_plt_file(temp_path)
            
            # Check parsed data
            self.assertEqual(data['nodes'].shape, (4, 3))
            self.assertEqual(data['features'].shape, (4, 2))  # P, T
            self.assertEqual(data['connectivity'].shape, (2, 3))  # 2 triangles
            
            # Check coordinate values
            expected_coords = np.array([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.5, 0.5, 1.0]
            ])
            np.testing.assert_array_almost_equal(data['nodes'], expected_coords)
            
            # Check feature values (P, T)
            expected_features = np.array([
                [100.0, 300.0],
                [101.0, 301.0],
                [102.0, 302.0],
                [103.0, 303.0]
            ])
            np.testing.assert_array_almost_equal(data['features'], expected_features)
            
            # Check connectivity (converted to 0-based indexing)
            expected_connectivity = np.array([
                [0, 1, 2],
                [1, 2, 3]
            ])
            np.testing.assert_array_equal(data['connectivity'], expected_connectivity)
            
        finally:
            os.unlink(temp_path)
    
    def test_header_parsing(self):
        """Test header parsing functionality."""
        file_info = self.parser._parse_header(self.simple_plt_content)
        
        self.assertEqual(file_info.title, "Test CFD Data")
        self.assertEqual(file_info.variables, ["X", "Y", "Z", "P", "T"])
        self.assertEqual(file_info.num_nodes, 4)
        self.assertEqual(file_info.num_elements, 2)
        self.assertEqual(file_info.zone_type, "FETriangle")
        self.assertEqual(file_info.data_packing, "POINT")
    
    def test_extract_methods(self):
        """Test data extraction methods."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        data = self.parser.parse_plt_file(self.test_data_path)
        
        # Test extraction methods
        nodes = self.parser.extract_nodes(data)
        features = self.parser.extract_features(data)
        connectivity = self.parser.extract_connectivity(data)
        
        self.assertIsInstance(nodes, np.ndarray)
        self.assertIsInstance(features, np.ndarray)
        self.assertIsInstance(connectivity, np.ndarray)
        
        self.assertEqual(nodes.shape[1], 3)
        self.assertEqual(nodes.shape[0], features.shape[0])
    
    def test_physical_quantities_extraction(self):
        """Test physical quantities extraction."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        data = self.parser.parse_plt_file(self.test_data_path)
        quantities = self.parser.get_physical_quantities(data)
        
        self.assertIsInstance(quantities, dict)
        
        # Should have pressure and temperature
        self.assertIn('P', quantities)
        self.assertIn('T', quantities)
        
        # Check data shapes
        for name, values in quantities.items():
            self.assertIsInstance(values, np.ndarray)
            self.assertEqual(len(values), data['nodes'].shape[0])
    
    def test_variable_names(self):
        """Test variable names extraction."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        data = self.parser.parse_plt_file(self.test_data_path)
        variables = self.parser.get_variable_names(data)
        
        self.assertIsInstance(variables, list)
        self.assertIn('X', variables)
        self.assertIn('Y', variables)
        self.assertIn('Z', variables)
    
    def test_error_handling(self):
        """Test error handling for invalid files."""
        # Test non-existent file
        with self.assertRaises(DataParsingError):
            self.parser.parse_plt_file("non_existent_file.plt")
        
        # Test invalid PLT content
        invalid_content = "This is not a valid PLT file"
        with tempfile.NamedTemporaryFile(mode='w', suffix='.plt', delete=False) as f:
            f.write(invalid_content)
            temp_path = f.name
        
        try:
            with self.assertRaises(DataParsingError):
                self.parser.parse_plt_file(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_safe_parse_plt(self):
        """Test safe parsing function."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        # Test successful parsing
        data = safe_parse_plt(self.test_data_path)
        self.assertIsNotNone(data)
        self.assertIn('nodes', data)
        
        # Test failed parsing
        data = safe_parse_plt("non_existent_file.plt")
        self.assertIsNone(data)
    
    def test_data_validation(self):
        """Test data validation functionality."""
        parser = PLTDataParser(validate_data=True)
        
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        # Should not raise exception for valid data
        data = parser.parse_plt_file(self.test_data_path)
        self.assertIsNotNone(data)
        
        # Test validation with invalid data
        invalid_nodes = np.array([[np.nan, 0, 0], [1, 1, 1]])
        invalid_features = np.array([[100], [101]])
        invalid_connectivity = np.array([[0, 1, 2]])  # References non-existent node
        
        with self.assertRaises(DataParsingError):
            parser._validate_parsed_data(invalid_nodes, invalid_features, invalid_connectivity, 
                                        PLTFileInfo("test", ["X", "Y", "Z"], 2, 1, "Triangle", "POINT", ["SINGLE"]))


class TestGraphBuilder(unittest.TestCase):
    """Test cases for graph builder."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.builder = GraphBuilder(k_neighbors=4, compute_spectral=False)  # Fast mode for tests
        self.test_data_path = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
    
    def test_build_graph_from_plt(self):
        """Test building graph directly from PLT file."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        graph_data = self.builder.build_graph_from_plt(self.test_data_path)
        
        # Check basic properties
        self.assertGreater(graph_data.num_nodes, 0)
        self.assertGreater(graph_data.num_edges, 0)
        self.assertEqual(graph_data.nodes.shape[1], 3)
        
        # Check tensor types
        self.assertIsInstance(graph_data.nodes, torch.Tensor)
        self.assertIsInstance(graph_data.features, torch.Tensor)
        self.assertIsInstance(graph_data.edges, torch.Tensor)
    
    def test_build_graph_from_arrays(self):
        """Test building graph from numpy arrays."""
        # Create simple test data
        nodes = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0]
        ])
        features = np.array([
            [100.0, 300.0],
            [101.0, 301.0],
            [102.0, 302.0],
            [103.0, 303.0]
        ])
        connectivity = np.array([
            [0, 1, 2],
            [1, 2, 3]
        ])
        
        graph_data = self.builder.build_graph(nodes, features, connectivity)
        
        # Check dimensions
        self.assertEqual(graph_data.num_nodes, 4)
        self.assertGreater(graph_data.num_edges, 0)
        self.assertEqual(graph_data.nodes.shape, (4, 3))
        self.assertEqual(graph_data.features.shape, (4, 2))
    
    def test_coordinate_based_edges(self):
        """Test coordinate-based edge construction."""
        nodes = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0]
        ])
        features = np.array([[1.0], [2.0], [3.0], [4.0]])
        
        # Build graph without connectivity (force coordinate-based)
        graph_data = self.builder.build_graph(nodes, features, connectivity=None)
        
        self.assertEqual(graph_data.num_nodes, 4)
        self.assertGreater(graph_data.num_edges, 0)
    
    def test_physical_quantities_extraction(self):
        """Test physical quantities extraction in graph building."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        graph_data = self.builder.build_graph_from_plt(self.test_data_path)
        
        # Should extract pressure and temperature
        self.assertIsNotNone(graph_data.pressure)
        self.assertIsNotNone(graph_data.temperature)
        
        # Check shapes
        self.assertEqual(graph_data.pressure.shape[0], graph_data.num_nodes)
        self.assertEqual(graph_data.temperature.shape[0], graph_data.num_nodes)
    
    def test_graph_statistics(self):
        """Test graph statistics computation."""
        if not os.path.exists(self.test_data_path):
            self.skipTest(f"Test data file not found: {self.test_data_path}")
        
        graph_data = self.builder.build_graph_from_plt(self.test_data_path)
        stats = self.builder.get_graph_statistics(graph_data)
        
        # Check required statistics
        self.assertIn('num_nodes', stats)
        self.assertIn('num_edges', stats)
        self.assertIn('avg_degree', stats)
        
        # Check values are reasonable
        self.assertEqual(stats['num_nodes'], graph_data.num_nodes)
        self.assertEqual(stats['num_edges'], graph_data.num_edges)
        self.assertGreater(stats['avg_degree'], 0)
    
    def test_error_handling(self):
        """Test error handling in graph construction."""
        # Test with invalid data
        invalid_nodes = np.array([])  # Empty array
        features = np.array([[1.0]])
        
        with self.assertRaises(GraphConstructionError):
            self.builder.build_graph(invalid_nodes, features)
    
    def test_large_graph_efficiency(self):
        """Test efficiency with larger graphs."""
        # Create a moderately large test case
        n_nodes = 1000
        nodes = np.random.rand(n_nodes, 3) * 10
        features = np.random.rand(n_nodes, 2)
        
        # Should complete without timeout
        graph_data = self.builder.build_graph(nodes, features)
        
        self.assertEqual(graph_data.num_nodes, n_nodes)
        self.assertGreater(graph_data.num_edges, 0)


class TestDataStructures(unittest.TestCase):
    """Test cases for data structures."""
    
    def test_plt_file_info(self):
        """Test PLTFileInfo data structure."""
        info = PLTFileInfo(
            title="Test",
            variables=["X", "Y", "Z", "P"],
            num_nodes=100,
            num_elements=200,
            zone_type="Triangle",
            data_packing="POINT",
            data_types=["SINGLE", "SINGLE", "SINGLE", "SINGLE"]
        )
        
        self.assertEqual(info.title, "Test")
        self.assertEqual(len(info.variables), 4)
        self.assertEqual(info.num_nodes, 100)
        
        # Test string representation
        str_repr = str(info)
        self.assertIn("Test", str_repr)
        self.assertIn("100", str_repr)
    
    def test_fluid_graph_data(self):
        """Test FluidGraphData structure."""
        from src.data.structures import FluidGraphData
        
        nodes = torch.randn(10, 3)
        features = torch.randn(10, 2)
        edges = torch.randint(0, 10, (2, 20))
        
        graph_data = FluidGraphData(
            nodes=nodes,
            features=features,
            edges=edges
        )
        
        self.assertEqual(graph_data.num_nodes, 10)
        self.assertEqual(graph_data.num_edges, 20)
        self.assertEqual(graph_data.num_features, 2)
        
        # Test device movement
        if torch.cuda.is_available():
            graph_data_cuda = graph_data.to(torch.device('cuda'))
            self.assertEqual(graph_data_cuda.nodes.device.type, 'cuda')
        
        # Test cloning
        graph_data_clone = graph_data.clone()
        self.assertTrue(torch.equal(graph_data.nodes, graph_data_clone.nodes))


def run_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTests(loader.loadTestsFromTestCase(TestPLTDataParser))
    suite.addTests(loader.loadTestsFromTestCase(TestGraphBuilder))
    suite.addTests(loader.loadTestsFromTestCase(TestDataStructures))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)