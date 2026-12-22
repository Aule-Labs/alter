"""Alter's local model inspection and experiment engine."""

__version__ = "0.1.0"

from .errors import EngineError
from .experiments import run_experiment, scan_components
from .metadata_reader import inspect_model_metadata, inspect_remote_model_metadata
from .runtime_limits import load_runtime_limits
from .safetensors import inspect_model, list_tensors, tensor_stats

__all__ = ["EngineError", "__version__", "inspect_model", "inspect_model_metadata", "inspect_remote_model_metadata", "list_tensors", "load_runtime_limits", "run_experiment", "scan_components", "tensor_stats"]
