"""Explicit architecture capability reporting for the native engine.

The inspection parser can describe any valid Safetensors checkpoint, but the
native execution path is intentionally narrower.  This module keeps that
distinction in one place so manifests and ``doctor`` do not imply that a
generic Hugging Face model is executable or intervention-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AdapterCapabilities:
    """Capabilities that have an explicit implementation and verification path."""

    architecture: str
    inspection: bool
    tensor_statistics: bool
    baseline_inference: bool
    activation_capture: bool
    activation_patching: bool
    interventions: tuple[str, ...]
    metrics: tuple[str, ...]
    tokenizer: str
    precisions: tuple[str, ...]
    evidence: str
    limitations: tuple[str, ...]
    component_scan: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "inspection": self.inspection,
            "tensorStatistics": self.tensor_statistics,
            "baselineInference": self.baseline_inference,
            "activationCapture": self.activation_capture,
            "activationPatching": self.activation_patching,
            "interventions": list(self.interventions),
            "metrics": list(self.metrics),
            "tokenizer": self.tokenizer,
            "precisions": list(self.precisions),
            "evidence": self.evidence,
            "limitations": list(self.limitations),
            "componentScan": self.component_scan,
        }


_GPT2_INTERVENTIONS = (
    "mlp-channel-ablation",
    "attention-head-ablation",
    "layer-contribution-ablation",
    "activation-scaling",
    "weight-masking",
)
_METRICS = (
    "target-token-probability",
    "logit-difference",
    "cross-entropy",
    "perplexity",
)


def normalize_architecture(model_type: object) -> str:
    """Return a stable capability key without broadening support claims."""

    if not isinstance(model_type, str) or not model_type.strip():
        return "unknown"
    value = model_type.strip().casefold().replace("_", "-")
    if value == "gpt2" or value.startswith("gpt2-"):
        return "gpt2"
    if value in {"gpt-neox", "gpt-neox-20b", "pythia", "pythia-deduped"} or value.startswith("pythia-"):
        return "gpt-neox"
    if value == "llama" or value.startswith("llama-"):
        return "llama"
    if value in {"mistral", "mixtral"} or value.startswith(("mistral-", "mixtral-")):
        return "mistral" if value.startswith("mistral") else "mixtral"
    if value in {"qwen2", "qwen2-moe"} or value.startswith(("qwen2-", "qwen2.")):
        return "qwen2-moe" if "moe" in value else "qwen2"
    return value


def capabilities_for_architecture(model_type: object) -> AdapterCapabilities:
    """Describe the tested capability boundary for a model type.

    Inspection and tensor statistics are format-level capabilities and do not
    require a model adapter.  The other fields remain conservative until an
    architecture has an independently tested implementation.
    """

    architecture = normalize_architecture(model_type)
    common_limitations = (
        "Static Safetensors inspection does not establish executable architecture compatibility.",
        "No model-supplied code is executed; local tokenizer files are required for native inference.",
    )
    if architecture == "gpt2":
        return AdapterCapabilities(
            architecture="gpt2",
            inspection=True,
            tensor_statistics=True,
            baseline_inference=True,
            activation_capture=True,
            activation_patching=True,
            interventions=_GPT2_INTERVENTIONS,
            metrics=_METRICS,
            tokenizer="local Hugging Face tokenizer",
            precisions=("float32",),
            evidence="GPT-2-compatible native execution and bounded interventions are implemented; pretrained CPU smoke verification is recorded in docs/execution/e2e-huggingface-gpt2.md.",
            limitations=common_limitations + (
                "Native component hooks target GPT-2's transformer.h blocks and fused q/k/v attention layout.",
                "Activation capture and patching support explicitly selected GPT-2 locations with bounded memory and token alignment.",
                "Native CUDA and MPS execution are disabled by policy; device-wide free GPU memory is not queried.",
                "Browser transformer-intervention execution is not verified by this adapter.",
            ),
            component_scan=True,
        )
    if architecture == "gpt-neox":
        return AdapterCapabilities(
            architecture="gpt-neox",
            inspection=True,
            tensor_statistics=True,
            baseline_inference=False,
            activation_capture=False,
            activation_patching=False,
            interventions=(),
            metrics=(),
            tokenizer="not verified",
            precisions=(),
            evidence="Local loader and canonical hooks pass a deterministic GPT-NeoX fixture; native experiment execution and pretrained-checkpoint parity are unsupported.",
            limitations=common_limitations + (
                "GPT-NeoX/Pythia native experiment metrics and interventions are unsupported.",
            ),
        )
    if architecture == "llama":
        return AdapterCapabilities(
            architecture="llama",
            inspection=True,
            tensor_statistics=True,
            baseline_inference=True,
            activation_capture=False,
            activation_patching=False,
            interventions=(
                "mlp-channel-ablation",
                "layer-contribution-ablation",
                "activation-scaling",
                "weight-masking",
            ),
            metrics=_METRICS,
            tokenizer="local Hugging Face tokenizer",
            precisions=("float32",),
            evidence="A deterministic tiny local Transformers Llama model passes native baseline and intervention tests; pretrained checkpoint parity and quality are not verified.",
            limitations=common_limitations + (
                "The tested native Llama path is CPU-only and supports MLP up-projection channel ablation, attention/MLP output scaling or ablation, and reversible weight masking.",
                "Pretrained Llama checkpoint parity and broad behavior are not verified.",
                "Activation capture, activation patching, attention-head ablation, and component scans are unsupported for this adapter.",
            ),
        )
    if architecture in {"mistral", "qwen2"}:
        family_name = {
            "llama": "Llama",
            "mistral": "Mistral",
            "qwen2": "Qwen2",
        }[architecture]
        return AdapterCapabilities(
            architecture=architecture,
            inspection=True,
            tensor_statistics=True,
            baseline_inference=False,
            activation_capture=False,
            activation_patching=False,
            interventions=(),
            metrics=(),
            tokenizer="not verified",
            precisions=(),
            evidence=f"{family_name} fixture loader and canonical hooks pass a deterministic Transformers comparison; native experiment execution and pretrained-checkpoint parity are unsupported.",
            limitations=common_limitations + (
                f"{family_name} native experiment metrics and interventions are unsupported.",
            ),
        )
    if architecture in {"mixtral", "qwen2-moe"}:
        return AdapterCapabilities(
            architecture=architecture,
            inspection=True,
            tensor_statistics=True,
            baseline_inference=False,
            activation_capture=False,
            activation_patching=False,
            interventions=(),
            metrics=(),
            tokenizer="not verified",
            precisions=(),
            evidence="Inspection-only recognition; no local loader or canonical hook fixture has been verified for this mixture-of-experts layout.",
            limitations=common_limitations + (
                "Mixture-of-experts baseline execution and interventions are unsupported.",
            ),
        )
    return AdapterCapabilities(
        architecture=architecture,
        inspection=True,
        tensor_statistics=True,
        baseline_inference=False,
        activation_capture=False,
        activation_patching=False,
        interventions=(),
        metrics=(),
        tokenizer="not verified",
        precisions=(),
        evidence="Inspection-only Safetensors compatibility; no execution adapter is registered for this architecture.",
        limitations=common_limitations + (
            "Unknown architectures are not accepted by the native execution loader.",
        ),
    )


def capability_report() -> list[dict[str, Any]]:
    """Return the known adapter matrix for CLI/doctor output."""

    return [capabilities_for_architecture(name).as_dict() for name in ("gpt2", "gpt-neox", "llama", "mistral", "mixtral", "qwen2", "qwen2-moe", "unknown")]


def supported_operations(model_type: object) -> list[str]:
    """Return operations advertised by a model manifest.

    ``safetensors-inspection`` and ``tensor-statistics`` are always available
    after format validation. Native experiment operations are exposed only for
    architectures with explicit capabilities; family-specific operations are
    added from that capability entry.
    """

    capabilities = capabilities_for_architecture(model_type)
    operations = ["safetensors-inspection", "tensor-statistics"]
    if capabilities.baseline_inference:
        operations.extend(["next-token-evaluation", *capabilities.interventions])
        if capabilities.component_scan:
            operations.append("component-importance-scan")
        if capabilities.architecture == "gpt2":
            operations.append("autonomous-optimization")
            operations.append("checkpoint-export")
        if capabilities.activation_capture:
            operations.append("activation-capture")
        if capabilities.activation_patching:
            operations.append("activation-patching")
    return operations
