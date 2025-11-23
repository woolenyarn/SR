#!/usr/bin/env python3
"""
Main entry point for GNN-GAN Fluid Super-Resolution project.

This script provides both CLI and programmatic interfaces for the project.
Use the CLI interface for interactive usage or the programmatic interface
for integration with other systems.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli import cli


def main():
    """Main entry point - delegates to CLI interface."""
    cli()


if __name__ == "__main__":
    main()