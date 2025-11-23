"""
Command-line interface for GNN-GAN fluid super-resolution.
"""

import click
import torch
from pathlib import Path
from typing import Optional

from .utils import (
    load_config, 
    get_default_config, 
    setup_logging, 
    log_system_info,
    create_experiment_dir
)


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), 
              help='Path to configuration file')
@click.option('--log-level', default='INFO', 
              type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR']),
              help='Logging level')
@click.option('--device', default='auto',
              help='Device to use (cuda, cpu, or auto)')
@click.pass_context
def cli(ctx, config: Optional[str], log_level: str, device: str):
    """GNN-GAN Fluid Super-Resolution CLI."""
    
    # Ensure context object exists
    ctx.ensure_object(dict)
    
    # Load configuration
    if config:
        ctx.obj['config'] = load_config(config)
    else:
        ctx.obj['config'] = get_default_config()
    
    # Set device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ctx.obj['config'].system.device = device
    
    # Setup logging
    logger = setup_logging(
        log_level=log_level,
        log_dir=ctx.obj['config'].get('paths', {}).get('log_root', 'logs'),
        console_output=True,
        file_output=True
    )
    
    # Log system information
    log_system_info(logger)
    
    ctx.obj['logger'] = logger


@cli.command()
@click.argument('data_path', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='outputs/parsed_data',
              help='Output directory for parsed data')
@click.pass_context
def parse_data(ctx, data_path: str, output_dir: str):
    """Parse PLT files and create graph datasets."""
    logger = ctx.obj['logger']
    config = ctx.obj['config']
    
    logger.info(f"Parsing data from: {data_path}")
    logger.info(f"Output directory: {output_dir}")
    
    # This will be implemented in task 2
    logger.warning("Data parsing not yet implemented. Will be available after task 2.")


@cli.command()
@click.argument('data_dir', type=click.Path(exists=True))
@click.option('--experiment-name', '-n', default='gnn_gan_experiment',
              help='Name of the experiment')
@click.option('--resume', '-r', type=click.Path(exists=True),
              help='Path to checkpoint to resume from')
@click.pass_context
def train(ctx, data_dir: str, experiment_name: str, resume: Optional[str]):
    """Train the GNN-GAN model."""
    logger = ctx.obj['logger']
    config = ctx.obj['config']
    
    logger.info(f"Starting training experiment: {experiment_name}")
    logger.info(f"Data directory: {data_dir}")
    
    if resume:
        logger.info(f"Resuming from checkpoint: {resume}")
    
    # Create experiment directory
    exp_dir = create_experiment_dir('experiments', experiment_name)
    logger.info(f"Experiment directory: {exp_dir}")
    
    # This will be implemented in task 6
    logger.warning("Training not yet implemented. Will be available after task 6.")


@cli.command()
@click.argument('model_path', type=click.Path(exists=True))
@click.argument('input_data', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='outputs/inference',
              help='Output directory for results')
@click.option('--batch-size', '-b', default=1,
              help='Batch size for inference')
@click.pass_context
def infer(ctx, model_path: str, input_data: str, output_dir: str, batch_size: int):
    """Run inference with trained model."""
    logger = ctx.obj['logger']
    config = ctx.obj['config']
    
    logger.info(f"Running inference with model: {model_path}")
    logger.info(f"Input data: {input_data}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Batch size: {batch_size}")
    
    # This will be implemented in task 7
    logger.warning("Inference not yet implemented. Will be available after task 7.")


@cli.command()
@click.argument('results_dir', type=click.Path(exists=True))
@click.option('--metrics', '-m', multiple=True, 
              default=['rmse', 'mae', 'divergence_l2'],
              help='Metrics to evaluate')
@click.option('--save-plots', is_flag=True, default=True,
              help='Save visualization plots')
@click.pass_context
def evaluate(ctx, results_dir: str, metrics: tuple, save_plots: bool):
    """Evaluate model results."""
    logger = ctx.obj['logger']
    config = ctx.obj['config']
    
    logger.info(f"Evaluating results from: {results_dir}")
    logger.info(f"Metrics: {list(metrics)}")
    logger.info(f"Save plots: {save_plots}")
    
    # This will be implemented in task 7
    logger.warning("Evaluation not yet implemented. Will be available after task 7.")


@cli.command()
@click.pass_context
def info(ctx):
    """Display system and configuration information."""
    logger = ctx.obj['logger']
    config = ctx.obj['config']
    
    logger.info("=== GNN-GAN Fluid Super-Resolution ===")
    logger.info(f"Version: 0.1.0")
    logger.info(f"Device: {config.system.device}")
    logger.info(f"Configuration loaded from: {config.get('_config_path', 'default')}")
    
    # Display key configuration
    logger.info("\n=== Key Configuration ===")
    logger.info(f"Data directory: {config.data.data_dir}")
    logger.info(f"Batch size: {config.training.batch_size}")
    logger.info(f"Generator LR: {config.training.generator_lr}")
    logger.info(f"Discriminator LR: {config.training.discriminator_lr}")


if __name__ == '__main__':
    cli()