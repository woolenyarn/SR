"""
Input/Output utility functions.
"""

import os
import json
import pickle
import torch
from typing import Any, Dict, Optional
from pathlib import Path
from datetime import datetime

from .logging import LoggerMixin


class IOUtils(LoggerMixin):
    """Utility class for file I/O operations."""
    
    @staticmethod
    def ensure_dir(path: str) -> None:
        """
        Ensure directory exists, create if it doesn't.
        
        Args:
            path: Directory path
        """
        Path(path).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def save_json(obj: Any, filepath: str, indent: int = 2) -> None:
        """
        Save object as JSON file.
        
        Args:
            obj: Object to save (must be JSON serializable)
            filepath: Path to save file
            indent: JSON indentation
        """
        IOUtils.ensure_dir(os.path.dirname(filepath))
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=indent, ensure_ascii=False)
    
    @staticmethod
    def load_json(filepath: str) -> Any:
        """
        Load object from JSON file.
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            Loaded object
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"JSON file not found: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def save_checkpoint(state: Dict[str, Any], filepath: str) -> None:
        """
        Save model checkpoint.
        
        Args:
            state: State dictionary containing model weights and metadata
            filepath: Path to save checkpoint
        """
        IOUtils.ensure_dir(os.path.dirname(filepath))
        torch.save(state, filepath)
    
    @staticmethod
    def load_checkpoint(filepath: str, device: Optional[torch.device] = None) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint file
            device: Device to load checkpoint on
            
        Returns:
            State dictionary
            
        Raises:
            FileNotFoundError: If checkpoint file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")
        
        if device is None:
            device = torch.device('cpu')
        
        return torch.load(filepath, map_location=device)
    
    @staticmethod
    def save_pickle(obj: Any, filepath: str) -> None:
        """
        Save object using pickle.
        
        Args:
            obj: Object to save
            filepath: Path to save file
        """
        IOUtils.ensure_dir(os.path.dirname(filepath))
        with open(filepath, 'wb') as f:
            pickle.dump(obj, f)
    
    @staticmethod
    def load_pickle(filepath: str) -> Any:
        """
        Load object using pickle.
        
        Args:
            filepath: Path to pickle file
            
        Returns:
            Loaded object
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Pickle file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def get_file_size(filepath: str) -> int:
        """
        Get file size in bytes.
        
        Args:
            filepath: Path to file
            
        Returns:
            File size in bytes
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        return os.path.getsize(filepath)
    
    @staticmethod
    def create_experiment_dir(base_dir: str, experiment_name: str) -> str:
        """
        Create experiment directory with timestamp.
        
        Args:
            base_dir: Base directory for experiments
            experiment_name: Name of the experiment
            
        Returns:
            Path to created experiment directory
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
        IOUtils.ensure_dir(exp_dir)
        
        # Create subdirectories
        subdirs = ["checkpoints", "logs", "outputs", "plots"]
        for subdir in subdirs:
            IOUtils.ensure_dir(os.path.join(exp_dir, subdir))
        
        return exp_dir


# Convenience functions
ensure_dir = IOUtils.ensure_dir
save_json = IOUtils.save_json
load_json = IOUtils.load_json
save_checkpoint = IOUtils.save_checkpoint
load_checkpoint = IOUtils.load_checkpoint
save_pickle = IOUtils.save_pickle
load_pickle = IOUtils.load_pickle
get_file_size = IOUtils.get_file_size
create_experiment_dir = IOUtils.create_experiment_dir