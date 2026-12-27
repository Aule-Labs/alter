"""Alter's local model inspection and experiment engine."""

__version__ = "0.1.0"

from .checkpoint_export import export_optimized_checkpoint
from .conflict_radar import radar_checkpoints
from .errors import EngineError
from .experiments import run_autonomous_optimization, run_experiment, scan_components
from .metadata_reader import inspect_model_metadata, inspect_remote_model_metadata
from .runtime_limits import load_runtime_limits
from .safetensors import inspect_model, list_tensors, tensor_stats
from .weight_diff import (
    compare_checkpoints,
    decode_tensor_chunk,
    infer_canonical_component,
)

__all__ = [
    "EngineError",
    "__version__",
    "compare_checkpoints",
    "decode_tensor_chunk",
    "export_optimized_checkpoint",
    "infer_canonical_component",
    "inspect_model",
    "inspect_model_metadata",
    "inspect_remote_model_metadata",
    "list_tensors",
    "load_runtime_limits",
    "radar_checkpoints",
    "run_autonomous_optimization",
    "run_experiment",
    "scan_components",
    "tensor_stats",
]
