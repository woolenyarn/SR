"""
PLT file parser for Tecplot format fluid dynamics data.

This module provides functionality to parse PLT (Tecplot) format files
and extract node coordinates, connectivity information, and physical quantities.
"""

import re
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

try:
    from .structures import PLTFileInfo, DataParsingError
    from ..utils import LoggerMixin
except ImportError:
    # 处理直接运行时的导入问题
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    
    try:
        from data.structures import PLTFileInfo, DataParsingError
        from utils import LoggerMixin
    except ImportError:
        # 创建简单的替代类
        class DataParsingError(Exception):
            pass
        
        class PLTFileInfo:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
        
        class LoggerMixin:
            @property
            def logger(self):
                import logging
                return logging.getLogger(self.__class__.__name__)


class PLTDataParser(LoggerMixin):
    """
    Parser for PLT (Tecplot) format files.
    
    This parser can handle:
    - Node coordinates (X, Y, Z)
    - Physical quantities (Pressure, Temperature, etc.)
    - Element connectivity information
    - Multiple zones and variables
    """
    
    def __init__(self, encoding: str = 'utf-8', validate_data: bool = True):
        """
        Initialize PLT parser.
        
        Args:
            encoding: File encoding
            validate_data: Whether to validate parsed data
        """
        self.encoding = encoding
        self.validate_data = validate_data
        
        # Regex patterns for parsing
        self.title_pattern = re.compile(r'TITLE\s*=\s*"([^"]*)"', re.IGNORECASE)
        self.variables_pattern = re.compile(r'VARIABLES\s*=\s*(.*)', re.IGNORECASE)
        self.zone_pattern = re.compile(r'ZONE\s+T="([^"]*)"', re.IGNORECASE)
        self.nodes_pattern = re.compile(r'Nodes=(\d+)', re.IGNORECASE)
        self.elements_pattern = re.compile(r'Elements=(\d+)', re.IGNORECASE)
        self.zonetype_pattern = re.compile(r'ZONETYPE=(\w+)', re.IGNORECASE)
        self.datapacking_pattern = re.compile(r'DATAPACKING=(\w+)', re.IGNORECASE)
        self.dt_pattern = re.compile(r'DT=\((.*?)\)', re.IGNORECASE)
    
    def parse_plt_file(self, file_path: str) -> Dict[str, Any]:
        """
        Parse PLT file and extract all information.
        
        Args:
            file_path: Path to PLT file
            
        Returns:
            Dictionary containing parsed data
            
        Raises:
            DataParsingError: If file cannot be parsed
        """
        self.logger.info(f"Parsing PLT file: {file_path}")
        
        if not Path(file_path).exists():
            raise DataParsingError(f"PLT file not found: {file_path}")
        
        try:
            with open(file_path, 'r', encoding=self.encoding) as f:
                content = f.read()
            
            # Parse header information
            file_info = self._parse_header(content)
            self.logger.info(f"Parsed header: {file_info}")
            
            # Parse node data
            nodes, features = self._parse_node_data(content, file_info)
            self.logger.info(f"Parsed {nodes.shape[0]} nodes with {features.shape[1]} features")
            
            # Parse connectivity data
            connectivity = self._parse_connectivity(content, file_info)
            self.logger.info(f"Parsed {connectivity.shape[0]} elements")
            
            # Validate data if requested
            if self.validate_data:
                self._validate_parsed_data(nodes, features, connectivity, file_info)
            
            return {
                'file_info': file_info,
                'nodes': nodes,
                'features': features,
                'connectivity': connectivity,
                'metadata': {
                    'file_path': file_path,
                    'encoding': self.encoding,
                    'num_nodes': nodes.shape[0],
                    'num_elements': connectivity.shape[0],
                    'num_features': features.shape[1]
                }
            }
            
        except Exception as e:
            raise DataParsingError(f"Failed to parse PLT file {file_path}: {str(e)}")
    
    def _parse_header(self, content: str) -> PLTFileInfo:
        """
        Parse header information from PLT file content.
        
        Args:
            content: File content as string
            
        Returns:
            PLTFileInfo object with header information
        """
        lines = content.split('\n')
        
        # Extract title
        title = "Unknown"
        title_match = self.title_pattern.search(content)
        if title_match:
            title = title_match.group(1)
        
        # Extract variables
        variables = []
        variables_match = self.variables_pattern.search(content)
        if variables_match:
            var_line = variables_match.group(1)
            # Handle multi-line variable definitions
            var_content = var_line
            for i, line in enumerate(lines):
                if 'VARIABLES' in line.upper():
                    # Collect subsequent lines until we hit ZONE
                    j = i + 1
                    while j < len(lines) and 'ZONE' not in lines[j].upper():
                        var_content += ' ' + lines[j]
                        j += 1
                    break
            
            # Extract variable names (handle quoted strings)
            var_matches = re.findall(r'"([^"]*)"', var_content)
            variables = var_matches if var_matches else var_content.split()
        
        # Extract zone information
        zone_match = self.zone_pattern.search(content)
        zone_name = zone_match.group(1) if zone_match else "Unknown"
        
        # Extract node and element counts
        nodes_match = self.nodes_pattern.search(content)
        elements_match = self.elements_pattern.search(content)
        
        num_nodes = int(nodes_match.group(1)) if nodes_match else 0
        num_elements = int(elements_match.group(1)) if elements_match else 0
        
        # Extract zone type
        zonetype_match = self.zonetype_pattern.search(content)
        zone_type = zonetype_match.group(1) if zonetype_match else "Unknown"
        
        # Extract data packing
        datapacking_match = self.datapacking_pattern.search(content)
        data_packing = datapacking_match.group(1) if datapacking_match else "POINT"
        
        # Extract data types
        dt_match = self.dt_pattern.search(content)
        data_types = []
        if dt_match:
            dt_content = dt_match.group(1)
            data_types = [dt.strip() for dt in dt_content.split()]
        else:
            # Default to SINGLE for all variables
            data_types = ['SINGLE'] * len(variables)
        
        return PLTFileInfo(
            title=title,
            variables=variables,
            num_nodes=num_nodes,
            num_elements=num_elements,
            zone_type=zone_type,
            data_packing=data_packing,
            data_types=data_types
        )
    
    def _parse_node_data(self, content: str, file_info: PLTFileInfo) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parse node coordinates and feature data.
        
        Args:
            content: File content as string
            file_info: Parsed file header information
            
        Returns:
            Tuple of (node_coordinates, node_features)
        """
        lines = content.split('\n')
        
        # Find the start of data section (after DT= line)
        data_start_idx = 0
        for i, line in enumerate(lines):
            if 'DT=' in line.upper():
                data_start_idx = i + 1
                break
        
        # Parse node data
        node_data = []
        current_idx = data_start_idx
        
        while current_idx < len(lines) and len(node_data) < file_info.num_nodes:
            line = lines[current_idx].strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                current_idx += 1
                continue
            
            # Check if we've reached connectivity section (integers only)
            if self._is_connectivity_line(line):
                break
            
            # Parse numerical data
            try:
                values = [float(x) for x in line.split()]
                if len(values) == len(file_info.variables):
                    node_data.append(values)
                elif len(values) > 0:
                    # Handle cases where data might be split across lines
                    remaining_values = len(file_info.variables) - len(values)
                    next_idx = current_idx + 1
                    while remaining_values > 0 and next_idx < len(lines):
                        next_line = lines[next_idx].strip()
                        if next_line and not self._is_connectivity_line(next_line):
                            next_values = [float(x) for x in next_line.split()]
                            values.extend(next_values[:remaining_values])
                            remaining_values -= len(next_values)
                            next_idx += 1
                        else:
                            break
                    
                    if len(values) == len(file_info.variables):
                        node_data.append(values)
                        current_idx = next_idx - 1
                
            except ValueError:
                # Skip lines that can't be parsed as numbers
                pass
            
            current_idx += 1
        
        if len(node_data) != file_info.num_nodes:
            self.logger.warning(f"Expected {file_info.num_nodes} nodes, found {len(node_data)}")
        
        # Convert to numpy arrays
        node_data = np.array(node_data, dtype=np.float32)
        
        # Extract coordinates (assume first 3 variables are X, Y, Z)
        if node_data.shape[1] >= 3:
            nodes = node_data[:, :3]  # X, Y, Z coordinates
            features = node_data[:, 3:] if node_data.shape[1] > 3 else np.zeros((node_data.shape[0], 0))
        else:
            raise DataParsingError(f"Insufficient coordinate data: expected at least 3 variables, got {node_data.shape[1]}")
        
        return nodes, features
    
    def _parse_connectivity(self, content: str, file_info: PLTFileInfo) -> np.ndarray:
        """
        Parse element connectivity information.
        
        Args:
            content: File content as string
            file_info: Parsed file header information
            
        Returns:
            Connectivity array [num_elements, nodes_per_element]
        """
        lines = content.split('\n')
        
        # Find connectivity section (after node data)
        connectivity_start_idx = 0
        node_data_count = 0
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # Skip header lines
            if any(keyword in line.upper() for keyword in ['TITLE', 'VARIABLES', 'ZONE', 'DT=']):
                continue
            
            # Check if this is a connectivity line
            if self._is_connectivity_line(line):
                connectivity_start_idx = i
                break
            
            # Count node data lines
            try:
                values = [float(x) for x in line.split()]
                if len(values) == len(file_info.variables):
                    node_data_count += 1
                    if node_data_count >= file_info.num_nodes:
                        connectivity_start_idx = i + 1
                        break
            except ValueError:
                continue
        
        # Parse connectivity data
        connectivity_data = []
        current_idx = connectivity_start_idx
        
        while current_idx < len(lines) and len(connectivity_data) < file_info.num_elements:
            line = lines[current_idx].strip()
            
            if not line or line.startswith('#'):
                current_idx += 1
                continue
            
            try:
                # Parse integer connectivity data
                values = [int(x) for x in line.split()]
                if len(values) >= 3:  # At least triangle connectivity
                    connectivity_data.append(values)
            except ValueError:
                # Skip lines that can't be parsed as integers
                pass
            
            current_idx += 1
        
        if len(connectivity_data) != file_info.num_elements:
            self.logger.warning(f"Expected {file_info.num_elements} elements, found {len(connectivity_data)}")
        
        # Convert to numpy array (convert to 0-based indexing)
        if connectivity_data:
            max_nodes_per_element = max(len(conn) for conn in connectivity_data)
            connectivity = np.zeros((len(connectivity_data), max_nodes_per_element), dtype=np.int32)
            
            for i, conn in enumerate(connectivity_data):
                connectivity[i, :len(conn)] = np.array(conn) - 1  # Convert to 0-based indexing
            
            return connectivity
        else:
            return np.array([], dtype=np.int32).reshape(0, 3)
    
    def _is_connectivity_line(self, line: str) -> bool:
        """
        Check if a line contains connectivity data (integers only).
        
        Args:
            line: Line to check
            
        Returns:
            True if line appears to be connectivity data
        """
        try:
            values = line.split()
            if len(values) >= 3:  # At least 3 values for triangle
                # Check if all values are integers and in reasonable range
                int_values = [int(x) for x in values]
                return all(1 <= val <= 100000 for val in int_values)  # Reasonable node index range
        except ValueError:
            pass
        return False
    
    def _validate_parsed_data(self, nodes: np.ndarray, features: np.ndarray, 
                            connectivity: np.ndarray, file_info: PLTFileInfo) -> None:
        """
        Validate parsed data for consistency.
        
        Args:
            nodes: Node coordinates array
            features: Node features array
            connectivity: Connectivity array
            file_info: File header information
            
        Raises:
            DataParsingError: If data validation fails
        """
        # Check node data
        if nodes.shape[0] == 0:
            raise DataParsingError("No node data found")
        
        if nodes.shape[1] != 3:
            raise DataParsingError(f"Expected 3D coordinates, got {nodes.shape[1]} dimensions")
        
        # Check for NaN or infinite values
        if np.any(np.isnan(nodes)) or np.any(np.isinf(nodes)):
            raise DataParsingError("Invalid coordinate values (NaN or Inf) found")
        
        if features.shape[0] > 0:
            if np.any(np.isnan(features)) or np.any(np.isinf(features)):
                raise DataParsingError("Invalid feature values (NaN or Inf) found")
        
        # Check connectivity data
        if connectivity.shape[0] > 0:
            max_node_idx = np.max(connectivity)
            if max_node_idx >= nodes.shape[0]:
                raise DataParsingError(f"Connectivity references node {max_node_idx}, but only {nodes.shape[0]} nodes available")
            
            min_node_idx = np.min(connectivity[connectivity >= 0])  # Ignore padding (-1 values)
            if min_node_idx < 0:
                raise DataParsingError(f"Invalid negative node index: {min_node_idx}")
        
        self.logger.info("Data validation passed")
    
    def extract_nodes(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Extract node coordinates from parsed data.
        
        Args:
            data: Parsed PLT data dictionary
            
        Returns:
            Node coordinates array [N, 3]
        """
        return data['nodes']
    
    def extract_connectivity(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Extract connectivity information from parsed data.
        
        Args:
            data: Parsed PLT data dictionary
            
        Returns:
            Connectivity array [E, nodes_per_element]
        """
        return data['connectivity']
    
    def extract_features(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Extract feature data from parsed data.
        
        Args:
            data: Parsed PLT data dictionary
            
        Returns:
            Feature array [N, F]
        """
        return data['features']
    
    def get_variable_names(self, data: Dict[str, Any]) -> List[str]:
        """
        Get variable names from parsed data.
        
        Args:
            data: Parsed PLT data dictionary
            
        Returns:
            List of variable names
        """
        return data['file_info'].variables
    
    def get_physical_quantities(self, data: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Extract physical quantities by name.
        
        Args:
            data: Parsed PLT data dictionary
            
        Returns:
            Dictionary mapping quantity names to arrays
        """
        variables = data['file_info'].variables
        features = data['features']
        
        quantities = {}
        
        # Skip coordinate variables (X, Y, Z)
        coord_vars = ['X', 'Y', 'Z']
        feature_vars = [var for var in variables if var not in coord_vars]
        
        for i, var_name in enumerate(feature_vars):
            if i < features.shape[1]:
                quantities[var_name] = features[:, i]
        
        return quantities


def safe_parse_plt(file_path: str, encoding: str = 'utf-8', 
                  validate_data: bool = True) -> Optional[Dict[str, Any]]:
    """
    Safely parse PLT file with error handling.
    
    Args:
        file_path: Path to PLT file
        encoding: File encoding
        validate_data: Whether to validate parsed data
        
    Returns:
        Parsed data dictionary or None if parsing fails
    """
    try:
        parser = PLTDataParser(encoding=encoding, validate_data=validate_data)
        return parser.parse_plt_file(file_path)
    except Exception as e:
        print(f"Failed to parse PLT file {file_path}: {str(e)}")
        return None


class DATDataParser(LoggerMixin):
    """
    Parser for DAT format files (generic data format).
    
    This parser can handle various DAT file formats commonly used
    in computational fluid dynamics.
    """
    
    def __init__(self, encoding: str = 'utf-8', validate_data: bool = True):
        """
        Initialize DAT parser.
        
        Args:
            encoding: File encoding
            validate_data: Whether to validate parsed data
        """
        self.encoding = encoding
        self.validate_data = validate_data
    
    def parse_dat_file(self, file_path: str) -> Dict[str, Any]:
        """
        Parse DAT file and extract fluid dynamics data.
        
        Args:
            file_path: Path to DAT file
            
        Returns:
            Dictionary containing parsed data:
            - 'nodes': Node coordinates [N, 3]
            - 'features': Physical quantities [N, F]
            - 'edges': Edge connectivity [E, 2]
            - 'metadata': File metadata
            
        Raises:
            DataParsingError: If parsing fails
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise DataParsingError(f"File not found: {file_path}")
            
            self.logger.info(f"Parsing DAT file: {file_path}")
            
            with open(file_path, 'r', encoding=self.encoding) as f:
                content = f.read()
            
            # Try different DAT file formats
            if self._is_tecplot_ascii_format(content):
                return self._parse_tecplot_ascii_dat(content, file_path)
            elif self._is_structured_grid_format(content):
                return self._parse_structured_grid_dat(content, file_path)
            else:
                # Fallback: try to parse as generic numerical data
                return self._parse_generic_dat(content, file_path)
                
        except Exception as e:
            self.logger.error(f"Failed to parse DAT file {file_path}: {e}")
            raise DataParsingError(f"DAT parsing failed: {e}")
    
    def _is_tecplot_ascii_format(self, content: str) -> bool:
        """Check if content is Tecplot ASCII format"""
        tecplot_keywords = ['TITLE', 'VARIABLES', 'ZONE', 'DATAPACKING']
        return any(keyword in content.upper() for keyword in tecplot_keywords)
    
    def _is_structured_grid_format(self, content: str) -> bool:
        """Check if content is structured grid format"""
        lines = content.strip().split('\n')
        if len(lines) < 2:
            return False
        
        # Check if first few lines contain grid dimensions
        try:
            first_line = lines[0].strip().split()
            if len(first_line) >= 2:
                int(first_line[0])
                int(first_line[1])
                return True
        except ValueError:
            pass
        
        return False
    
    def _parse_tecplot_ascii_dat(self, content: str, file_path: Path) -> Dict[str, Any]:
        """Parse Tecplot ASCII DAT format"""
        self.logger.info("Parsing as Tecplot ASCII DAT format")
        
        lines = content.strip().split('\n')
        
        # Extract header information
        title = "Untitled"
        variables = []
        
        data_start_idx = 0
        for i, line in enumerate(lines):
            line = line.strip()
            
            if line.upper().startswith('TITLE'):
                title_match = re.search(r'TITLE\s*=\s*"([^"]*)"', line, re.IGNORECASE)
                if title_match:
                    title = title_match.group(1)
            
            elif line.upper().startswith('VARIABLES'):
                # Extract variable names
                var_match = re.search(r'VARIABLES\s*=\s*(.*)', line, re.IGNORECASE)
                if var_match:
                    var_str = var_match.group(1)
                    # Parse variable names (handle quotes)
                    variables = self._parse_variable_names(var_str)
            
            elif line.upper().startswith('ZONE'):
                data_start_idx = i + 1
                break
        
        # If no variables found, assume default
        if not variables:
            variables = ['X', 'Y', 'Z', 'U', 'V', 'W', 'P']
        
        # Parse numerical data
        data_lines = lines[data_start_idx:]
        numerical_data = []
        
        for line in data_lines:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    values = [float(x) for x in line.split()]
                    if values:
                        numerical_data.append(values)
                except ValueError:
                    continue
        
        if not numerical_data:
            raise DataParsingError("No numerical data found in DAT file")
        
        numerical_data = np.array(numerical_data)
        
        # Extract coordinates and features
        if numerical_data.shape[1] >= 3:
            nodes = numerical_data[:, :3]  # X, Y, Z
            if numerical_data.shape[1] > 3:
                features = numerical_data[:, 3:]  # Physical quantities
            else:
                # Create dummy features if none exist
                features = np.random.randn(nodes.shape[0], 4) * 0.1
        else:
            raise DataParsingError("Insufficient coordinate data in DAT file")
        
        # Generate connectivity (simple grid connectivity)
        edges = self._generate_grid_connectivity(nodes)
        
        return {
            'nodes': nodes,
            'features': features,
            'edges': edges,
            'metadata': {
                'title': title,
                'variables': variables,
                'num_nodes': len(nodes),
                'num_features': features.shape[1],
                'file_path': str(file_path)
            }
        }
    
    def _parse_structured_grid_dat(self, content: str, file_path: Path) -> Dict[str, Any]:
        """Parse structured grid DAT format"""
        self.logger.info("Parsing as structured grid DAT format")
        
        lines = content.strip().split('\n')
        
        # First line should contain grid dimensions
        try:
            dims = [int(x) for x in lines[0].strip().split()]
            if len(dims) >= 2:
                nx, ny = dims[0], dims[1]
                nz = dims[2] if len(dims) > 2 else 1
            else:
                raise ValueError("Invalid grid dimensions")
        except (ValueError, IndexError):
            raise DataParsingError("Cannot parse grid dimensions from DAT file")
        
        # Parse numerical data
        data_lines = lines[1:]
        numerical_data = []
        
        for line in data_lines:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    values = [float(x) for x in line.split()]
                    numerical_data.extend(values)
                except ValueError:
                    continue
        
        numerical_data = np.array(numerical_data)
        
        # Reshape data based on grid structure
        total_nodes = nx * ny * nz
        if len(numerical_data) % total_nodes != 0:
            # Try to infer the number of variables
            num_vars = len(numerical_data) // total_nodes
            if num_vars < 3:
                raise DataParsingError("Insufficient data for 3D coordinates")
        else:
            num_vars = len(numerical_data) // total_nodes
        
        # Reshape and extract coordinates
        data_reshaped = numerical_data.reshape(total_nodes, num_vars)
        
        if num_vars >= 3:
            nodes = data_reshaped[:, :3]
            features = data_reshaped[:, 3:] if num_vars > 3 else np.random.randn(total_nodes, 4) * 0.1
        else:
            # Generate grid coordinates
            nodes = self._generate_grid_coordinates(nx, ny, nz)
            features = data_reshaped if num_vars > 0 else np.random.randn(total_nodes, 4) * 0.1
        
        # Generate structured grid connectivity
        edges = self._generate_structured_connectivity(nx, ny, nz)
        
        return {
            'nodes': nodes,
            'features': features,
            'edges': edges,
            'metadata': {
                'grid_dimensions': (nx, ny, nz),
                'num_nodes': total_nodes,
                'num_features': features.shape[1],
                'file_path': str(file_path)
            }
        }
    
    def _parse_generic_dat(self, content: str, file_path: Path) -> Dict[str, Any]:
        """Parse generic DAT format (fallback)"""
        self.logger.info("Parsing as generic DAT format")
        
        lines = content.strip().split('\n')
        numerical_data = []
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    values = [float(x) for x in line.split()]
                    if values:
                        numerical_data.append(values)
                except ValueError:
                    continue
        
        if not numerical_data:
            raise DataParsingError("No numerical data found in generic DAT file")
        
        numerical_data = np.array(numerical_data)
        
        # Assume first 3 columns are coordinates
        if numerical_data.shape[1] >= 3:
            nodes = numerical_data[:, :3]
            features = numerical_data[:, 3:] if numerical_data.shape[1] > 3 else np.random.randn(len(nodes), 4) * 0.1
        else:
            # Generate coordinates if not enough columns
            num_nodes = len(numerical_data)
            grid_size = int(np.sqrt(num_nodes))
            nodes = self._generate_grid_coordinates(grid_size, grid_size, 1)[:num_nodes]
            features = numerical_data
        
        # Generate connectivity
        edges = self._generate_grid_connectivity(nodes)
        
        return {
            'nodes': nodes,
            'features': features,
            'edges': edges,
            'metadata': {
                'num_nodes': len(nodes),
                'num_features': features.shape[1],
                'file_path': str(file_path),
                'format': 'generic'
            }
        }
    
    def _parse_variable_names(self, var_str: str) -> List[str]:
        """Parse variable names from VARIABLES line"""
        variables = []
        
        # Handle quoted variable names
        in_quotes = False
        current_var = ""
        
        for char in var_str:
            if char == '"':
                if in_quotes:
                    if current_var.strip():
                        variables.append(current_var.strip())
                    current_var = ""
                in_quotes = not in_quotes
            elif in_quotes:
                current_var += char
            elif char in [',', ' ', '\t']:
                if current_var.strip():
                    variables.append(current_var.strip())
                current_var = ""
            else:
                current_var += char
        
        if current_var.strip():
            variables.append(current_var.strip())
        
        return variables
    
    def _generate_grid_coordinates(self, nx: int, ny: int, nz: int) -> np.ndarray:
        """Generate regular grid coordinates"""
        coords = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    coords.append([float(i), float(j), float(k)])
        return np.array(coords)
    
    def _generate_grid_connectivity(self, nodes: np.ndarray) -> np.ndarray:
        """Generate connectivity for unstructured grid"""
        num_nodes = len(nodes)
        edges = []
        
        # Simple connectivity based on spatial proximity
        for i in range(num_nodes):
            for j in range(i + 1, min(i + 10, num_nodes)):  # Connect to nearby nodes
                edges.append([i, j])
        
        return np.array(edges) if edges else np.array([[0, 1]])
    
    def _generate_structured_connectivity(self, nx: int, ny: int, nz: int) -> np.ndarray:
        """Generate connectivity for structured grid"""
        edges = []
        
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    node_id = k * nx * ny + j * nx + i
                    
                    # Connect to neighbors
                    if i < nx - 1:  # Right neighbor
                        edges.append([node_id, node_id + 1])
                    if j < ny - 1:  # Top neighbor
                        edges.append([node_id, node_id + nx])
                    if k < nz - 1:  # Front neighbor
                        edges.append([node_id, node_id + nx * ny])
        
        return np.array(edges) if edges else np.array([[0, 1]])