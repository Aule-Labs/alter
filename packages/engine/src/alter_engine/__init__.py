"""Alter's local model inspection and experiment engine."""

__version__ = "0.1.0"

from .errors import EngineError
from .experiments import run_experiment, scan_components
from .safetensors import inspect_model, list_tensors, tensor_stats

__all__ = ["EngineError", "__version__", "inspect_model", "list_tensors", "run_experiment", "scan_components", "tensor_stats"]
