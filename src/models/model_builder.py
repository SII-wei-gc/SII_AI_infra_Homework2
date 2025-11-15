"""
Model builder that constructs models from configuration dictionaries.
"""

from typing import Any, Dict, Optional

import torch.nn as nn

from .resnet9 import ResNet9
from .resnet9_cutlass import ResNet9Cutlass


def build_model(config: Dict[str, Any]) -> nn.Module:
    """
    Build a model from a configuration dictionary.
    
    Args:
        config: Dictionary with keys:
            - type: Model architecture name (e.g., "ResNet9", "ResNet9Cutlass")
            - params: Dictionary of constructor parameters
    
    Returns:
        Instantiated PyTorch model
    
    Raises:
        ValueError: If model type is not recognized
    """
    model_type = config.get("type", "ResNet9")
    params = config.get("params", {})
    
    if model_type == "ResNet9":
        return ResNet9(**params)
    elif model_type == "ResNet9Cutlass":
        return ResNet9Cutlass(**params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


__all__ = ["build_model"]

