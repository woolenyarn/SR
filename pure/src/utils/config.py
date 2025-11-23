"""
Configuration management utilities.
"""

import os
import yaml
from typing import Dict, Any, Optional
from omegaconf import OmegaConf, DictConfig
from pathlib import Path


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> DictConfig:
    """
    Load configuration from YAML file with optional overrides.
    
    Args:
        config_path: Path to configuration file
        overrides: Optional dictionary of configuration overrides
        
    Returns:
        Configuration object
        
    Raises:
        FileNotFoundError: If configuration file doesn't exist
        yaml.YAMLError: If configuration file is invalid
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        # Load base configuration
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert to OmegaConf
        config = OmegaConf.create(config_dict)
        
        # Apply overrides if provided
        if overrides:
            override_config = OmegaConf.create(overrides)
            config = OmegaConf.merge(config, override_config)
        
        return config
        
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing configuration file {config_path}: {e}")


def save_config(config: DictConfig, save_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration object to save
        save_path: Path where to save the configuration
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Convert to dictionary and save
    config_dict = OmegaConf.to_yaml(config)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(config_dict)


def get_default_config() -> DictConfig:
    """
    Get default configuration.
    
    Returns:
        Default configuration object
    """
    # Get path to default config file
    current_dir = Path(__file__).parent.parent.parent
    default_config_path = current_dir / "config" / "default.yaml"
    
    return load_config(str(default_config_path))


def merge_configs(*configs: DictConfig) -> DictConfig:
    """
    Merge multiple configuration objects.
    
    Args:
        *configs: Configuration objects to merge
        
    Returns:
        Merged configuration object
    """
    if not configs:
        return OmegaConf.create({})
    
    merged = configs[0]
    for config in configs[1:]:
        merged = OmegaConf.merge(merged, config)
    
    return merged


def validate_config(config: DictConfig) -> None:
    """
    Validate configuration object.
    
    Args:
        config: Configuration to validate
        
    Raises:
        ValueError: If configuration is invalid
    """
    required_sections = ['data', 'model', 'training', 'evaluation', 'system']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    # Validate data section
    if 'data_dir' not in config.data:
        raise ValueError("Missing required data.data_dir configuration")
    
    # Validate model section
    if 'generator' not in config.model or 'discriminator' not in config.model:
        raise ValueError("Missing required model.generator or model.discriminator configuration")
    
    # Validate training section
    required_training_keys = ['batch_size', 'num_epochs', 'generator_lr', 'discriminator_lr']
    for key in required_training_keys:
        if key not in config.training:
            raise ValueError(f"Missing required training.{key} configuration")
    
    # Validate system section
    if 'device' not in config.system:
        raise ValueError("Missing required system.device configuration")


def create_experiment_config(base_config: DictConfig, experiment_name: str, 
                           experiment_dir: str) -> DictConfig:
    """
    Create experiment-specific configuration.
    
    Args:
        base_config: Base configuration
        experiment_name: Name of the experiment
        experiment_dir: Directory for experiment outputs
        
    Returns:
        Experiment configuration
    """
    # Create experiment config
    exp_config = base_config.copy()
    
    # Update paths
    exp_config.system.experiment_name = experiment_name
    exp_config.data.output_dir = os.path.join(experiment_dir, "outputs")
    exp_config.data.cache_dir = os.path.join(experiment_dir, "cache")
    exp_config.system.log_dir = os.path.join(experiment_dir, "logs")
    
    # Create directories
    os.makedirs(exp_config.data.output_dir, exist_ok=True)
    os.makedirs(exp_config.data.cache_dir, exist_ok=True)
    os.makedirs(exp_config.system.log_dir, exist_ok=True)
    
    return exp_config


from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """训练配置类"""
    
    # 网络参数
    generator_lr: float = 1e-4
    discriminator_lr: float = 1e-4
    hidden_dim: int = 256
    num_layers: int = 6
    
    # 训练参数  
    batch_size: int = 8
    num_epochs: int = 1000
    n_critic: int = 5  # 判别器更新次数
    
    # 损失权重
    lambda_gan: float = 0.01
    lambda_physics: float = 1.0
    lambda_spectral: float = 0.1
    lambda_feature_matching: float = 10.0
    lambda_gradient_penalty: float = 10.0
    
    # GAN设置
    gan_loss_type: str = 'wgan-gp'
    adaptive_weights: bool = True
    
    # 训练稳定性
    gradient_clip_value: float = 1.0
    early_stop_patience: int = 100
    
    # 日志和保存
    log_interval: int = 10
    save_interval: int = 100
    eval_interval: int = 50
    checkpoint_dir: str = "./checkpoints"
    
    # 设备
    device: str = "cuda"
    
    # 数据
    data_dir: str = "./data"
    output_dir: str = "./outputs"


def create_training_config(**kwargs) -> TrainingConfig:
    """
    创建训练配置
    
    Args:
        **kwargs: 配置参数覆盖
        
    Returns:
        训练配置对象
    """
    return TrainingConfig(**kwargs)