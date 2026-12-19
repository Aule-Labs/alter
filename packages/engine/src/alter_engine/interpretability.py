"""Bounded activation capture and patching primitives for GPT-2 modules.

These helpers deliberately operate below the experiment/CLI contract.  They
provide an explicit, testable hook layer for the native engine without
pretending that different transformer locations are interchangeable.  The
caller owns tokenization and behavioral metrics; this module only captures or
replaces activations for one forward pass at a time.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, Self

from .errors import EngineError

ActivationLocation = Literal["resid_pre", "resid_post", "attn_out", "mlp_out", "mlp_intermediate"]
SUPPORTED_LOCATIONS: tuple[ActivationLocation, ...] = (
    "resid_pre",
    "resid_post",
    "attn_out",
    "mlp_out",
    "mlp_intermediate",
)


def _fail(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


@dataclass(frozen=True)
class ActivationSpec:
    """One explicit GPT-2 activation location.

    ``token_positions`` is intentionally a tuple so callers cannot mutate the
    selection while hooks are active.  ``None`` means all positions in the
    current sequence.  Positions are validated against each actual sequence;
    no truncation or implicit alignment is performed.
    """

    layer: int
    location: ActivationLocation
    token_positions: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ActivationPatchSpec:
    """A source-to-destination positional patch for one activation location."""

    layer: int
    location: ActivationLocation
    source_positions: tuple[int, ...]
    destination_positions: tuple[int, ...]


def _as_positions(value: Any, *, field: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise _fail("INVALID_REQUEST", f"{field} must be an array of non-negative integers or null.")
    positions = tuple(value)
    if not positions or any(type(position) is not int or position < 0 for position in positions):
        raise _fail("INVALID_REQUEST", f"{field} must contain at least one non-negative integer.")
    if len(set(positions)) != len(positions):
        raise _fail("INVALID_REQUEST", f"{field} must not contain duplicate positions.")
    return positions


def coerce_activation_spec(value: Mapping[str, Any] | ActivationSpec) -> ActivationSpec:
    if isinstance(value, ActivationSpec):
        spec = value
    elif isinstance(value, Mapping):
        layer = value.get("layer")
        location = value.get("location")
        positions = _as_positions(value.get("tokenPositions"), field="tokenPositions")
        if type(layer) is not int or layer < 0:
            raise _fail("INVALID_REQUEST", "Activation layer must be a non-negative integer.")
        if location not in SUPPORTED_LOCATIONS:
            raise _fail("OPERATION_UNSUPPORTED", "Unsupported GPT-2 activation location.", location=location)
        spec = ActivationSpec(layer, location, positions)  # type: ignore[arg-type]
    else:
        raise _fail("INVALID_REQUEST", "Activation specification must be an object.")
    if spec.location not in SUPPORTED_LOCATIONS:
        raise _fail("OPERATION_UNSUPPORTED", "Unsupported GPT-2 activation location.", location=spec.location)
    if type(spec.layer) is not int or spec.layer < 0:
        raise _fail("INVALID_REQUEST", "Activation layer must be a non-negative integer.")
    if spec.token_positions is not None:
        _as_positions(spec.token_positions, field="tokenPositions")
    return spec


def coerce_patch_spec(value: Mapping[str, Any] | ActivationPatchSpec) -> ActivationPatchSpec:
    if isinstance(value, ActivationPatchSpec):
        spec = value
    elif isinstance(value, Mapping):
        layer = value.get("layer")
        location = value.get("location")
        source = _as_positions(value.get("sourcePositions"), field="sourcePositions")
        destination = _as_positions(value.get("destinationPositions"), field="destinationPositions")
        if source is None or destination is None:
            raise _fail("INVALID_REQUEST", "Activation patching requires sourcePositions and destinationPositions.")
        spec = ActivationPatchSpec(layer, location, source, destination)  # type: ignore[arg-type]
    else:
        raise _fail("INVALID_REQUEST", "Activation patch specification must be an object.")
    if spec.location not in SUPPORTED_LOCATIONS:
        raise _fail("OPERATION_UNSUPPORTED", "Unsupported GPT-2 activation location.", location=spec.location)
    if type(spec.layer) is not int or spec.layer < 0:
        raise _fail("INVALID_REQUEST", "Activation layer must be a non-negative integer.")
    if len(spec.source_positions) != len(spec.destination_positions) or not spec.source_positions:
        raise _fail("INVALID_REQUEST", "Activation patch source and destination positions must have equal non-zero lengths.")
    _as_positions(spec.source_positions, field="sourcePositions")
    _as_positions(spec.destination_positions, field="destinationPositions")
    return spec


def _blocks(model: Any) -> Any:
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None:
        raise _fail("OPERATION_UNSUPPORTED", "Activation operations require GPT-2 transformer blocks.")
    return blocks


def _module_for(model: Any, spec: ActivationSpec) -> tuple[Any, str]:
    blocks = _blocks(model)
    if spec.layer >= len(blocks):
        raise _fail("INVALID_REQUEST", "Activation layer is outside the GPT-2 model.", layer=spec.layer)
    block = blocks[spec.layer]
    if spec.location == "resid_pre" or spec.location == "resid_post":
        return block, spec.location
    if spec.location == "attn_out":
        module = getattr(block, "attn", None)
    elif spec.location == "mlp_out":
        module = getattr(block, "mlp", None)
    else:
        module = getattr(getattr(block, "mlp", None), "c_fc", None)
    if module is None:
        raise _fail("OPERATION_UNSUPPORTED", "Selected GPT-2 activation module is unavailable.", layer=spec.layer, location=spec.location)
    return module, spec.location


def _first(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        if not value:
            raise _fail("OPERATION_UNSUPPORTED", "Selected activation returned an empty tuple.")
        return value[0]
    return value


def _replace_first(value: Any, replacement: Any) -> Any:
    if isinstance(value, tuple):
        return (replacement, *value[1:])
    if isinstance(value, list):
        return [replacement, *value[1:]]
    return replacement


def _select(
    value: Any,
    positions: tuple[int, ...] | None,
    *,
    field: str,
    torch: Any,
    max_sequence_tokens: int,
    remaining_elements: int,
) -> tuple[Any, int]:
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        raise _fail("OPERATION_UNSUPPORTED", "Selected activation must be a [batch, sequence, hidden] tensor.", location=field)
    batch_size, sequence_length, hidden_size = (int(value.shape[index]) for index in range(3))
    if sequence_length > max_sequence_tokens:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "Activation sequence exceeds max_sequence_tokens.",
            sequenceLength=sequence_length,
            maxSequenceTokens=max_sequence_tokens,
        )
    if positions is not None and any(position >= sequence_length for position in positions):
        raise _fail("INVALID_REQUEST", f"{field} contains a token position outside the input sequence.", sequenceLength=sequence_length)
    element_count = batch_size * (len(positions) if positions is not None else sequence_length) * hidden_size
    if element_count > remaining_elements:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "Activation capture exceeds max_elements before allocation.",
            requestedElements=element_count,
            remainingElements=remaining_elements,
        )
    selected = value if positions is None else value[:, list(positions), :]
    return selected.detach().to(device="cpu").clone(), element_count


def _preflight(model: Any, specs: list[ActivationSpec], *, max_elements: int, max_sequence_tokens: int) -> None:
    if type(max_elements) is not int or max_elements <= 0:
        raise _fail("INVALID_REQUEST", "max_elements must be a positive integer.")
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 0:
        raise _fail("INVALID_REQUEST", "max_sequence_tokens must be a positive integer.")
    hidden = getattr(getattr(model, "config", None), "n_embd", None)
    if type(hidden) is not int or hidden <= 0:
        raise _fail("OPERATION_UNSUPPORTED", "GPT-2 model configuration must expose a positive n_embd.")
    inner = getattr(getattr(model, "config", None), "n_inner", None) or 4 * hidden
    if type(inner) is not int or inner <= 0:
        raise _fail("OPERATION_UNSUPPORTED", "GPT-2 model configuration must expose a positive MLP width.")
    total = 0
    for spec in specs:
        width = inner if spec.location == "mlp_intermediate" else hidden
        if spec.token_positions is not None and max(spec.token_positions) >= max_sequence_tokens:
            raise _fail(
                "INVALID_REQUEST",
                "tokenPositions contains a position outside max_sequence_tokens.",
                maxSequenceTokens=max_sequence_tokens,
            )
        positions = len(spec.token_positions) if spec.token_positions is not None else max_sequence_tokens
        total += positions * width
    if total > max_elements:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Activation capture exceeds max_elements before allocation.", estimatedElements=total, maxElements=max_elements)


class ActivationCaptureSession:
    """Capture detached CPU activations with deterministic hook cleanup."""

    def __init__(
        self,
        model: Any,
        specs: Iterable[Mapping[str, Any] | ActivationSpec],
        torch: Any,
        *,
        max_elements: int = 1_000_000,
        max_sequence_tokens: int = 1_024,
    ) -> None:
        self.model = model
        self.torch = torch
        self.specs = [coerce_activation_spec(spec) for spec in specs]
        if not self.specs:
            raise _fail("INVALID_REQUEST", "At least one activation capture is required.")
        if len(self.specs) > 16:
            raise _fail("INVALID_REQUEST", "At most 16 activation captures may be installed.")
        _preflight(model, self.specs, max_elements=max_elements, max_sequence_tokens=max_sequence_tokens)
        self.max_elements = max_elements
        self.max_sequence_tokens = max_sequence_tokens
        self._captured_elements = 0
        self.values: list[list[Any]] = [[] for _ in self.specs]
        self._handles: list[Any] = []
        self._closed = False

    def _capture(self, value: Any, selected: ActivationSpec) -> Any:
        captured, element_count = _select(
            value,
            selected.token_positions,
            field=selected.location,
            torch=self.torch,
            max_sequence_tokens=self.max_sequence_tokens,
            remaining_elements=self.max_elements - self._captured_elements,
        )
        self._captured_elements += element_count
        return captured

    def install(self) -> ActivationCaptureSession:
        if self._closed:
            raise _fail("INVALID_REQUEST", "Activation capture session is closed.")
        if self._handles:
            return self
        modules = [_module_for(self.model, spec) for spec in self.specs]
        try:
            for index, (spec, (module, location)) in enumerate(zip(self.specs, modules)):
                def capture_pre(_module: Any, inputs: Any, capture_index: int = index, selected: ActivationSpec = spec) -> None:
                    if not inputs:
                        raise _fail("OPERATION_UNSUPPORTED", "Residual stream pre-hook received no input.")
                    self.values[capture_index].append(self._capture(inputs[0], selected))

                def capture_post(_module: Any, _inputs: Any, output: Any, capture_index: int = index, selected: ActivationSpec = spec) -> None:
                    self.values[capture_index].append(self._capture(_first(output), selected))

                if location == "resid_pre":
                    self._handles.append(module.register_forward_pre_hook(capture_pre))
                else:
                    self._handles.append(module.register_forward_hook(capture_post))
        except Exception:
            for handle in reversed(self._handles):
                handle.remove()
            self._handles.clear()
            raise
        return self

    def close(self) -> None:
        if self._closed:
            return
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self._closed = True

    def __enter__(self) -> Self:
        return self.install()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()


class ActivationPatchSession:
    """Temporarily replace comparison activations with explicit reference values."""

    def __init__(
        self,
        model: Any,
        spec: Mapping[str, Any] | ActivationPatchSpec,
        reference: Any,
        torch: Any,
        *,
        max_elements: int = 1_000_000,
    ) -> None:
        self.model = model
        self.spec = coerce_patch_spec(spec)
        self.torch = torch
        self._handles: list[Any] = []
        self._closed = False
        if type(max_elements) is not int or max_elements <= 0:
            raise _fail("INVALID_REQUEST", "max_elements must be a positive integer.")
        if not isinstance(reference, torch.Tensor) or reference.ndim != 3:
            raise _fail("INVALID_REQUEST", "Reference activation must be a [batch, sequence, hidden] tensor.")
        _module_for(model, ActivationSpec(self.spec.layer, self.spec.location))
        if any(position >= reference.shape[1] for position in self.spec.source_positions):
            raise _fail("INVALID_REQUEST", "sourcePositions contains an index outside the reference activation.", referenceSequenceLength=int(reference.shape[1]))
        element_count = int(reference.shape[0]) * len(self.spec.source_positions) * int(reference.shape[2])
        if element_count > max_elements:
            raise _fail(
                "MEMORY_BUDGET_EXCEEDED",
                "Activation patch reference exceeds max_elements before allocation.",
                estimatedElements=element_count,
                maxElements=max_elements,
            )
        self.reference = reference[:, list(self.spec.source_positions), :].detach().to(device="cpu").clone()

    def install(self) -> ActivationPatchSession:
        if self._closed:
            raise _fail("INVALID_REQUEST", "Activation patch session is closed.")
        if self._handles:
            return self
        module, location = _module_for(self.model, ActivationSpec(self.spec.layer, self.spec.location))

        def patch_tensor(value: Any) -> Any:
            if not isinstance(value, self.torch.Tensor) or value.ndim != 3:
                raise _fail("OPERATION_UNSUPPORTED", "Selected activation must be a [batch, sequence, hidden] tensor.", location=location)
            if value.shape[0] != self.reference.shape[0] or value.shape[2] != self.reference.shape[2]:
                raise _fail("INVALID_REQUEST", "Reference and comparison activation dimensions do not match.", referenceShape=list(self.reference.shape), comparisonShape=list(value.shape))
            if any(position >= value.shape[1] for position in self.spec.destination_positions):
                raise _fail("INVALID_REQUEST", "destinationPositions contains an index outside the comparison activation.", comparisonSequenceLength=int(value.shape[1]))
            result = value.clone()
            source = self.reference.to(device=value.device, dtype=value.dtype)
            result[:, list(self.spec.destination_positions), :] = source
            return result

        def patch_pre(_module: Any, inputs: Any) -> Any:
            if not inputs:
                raise _fail("OPERATION_UNSUPPORTED", "Residual stream pre-hook received no input.")
            return (patch_tensor(inputs[0]), *inputs[1:])

        def patch_post(_module: Any, _inputs: Any, output: Any) -> Any:
            return _replace_first(output, patch_tensor(_first(output)))

        if location == "resid_pre":
            self._handles.append(module.register_forward_pre_hook(patch_pre))
        else:
            self._handles.append(module.register_forward_hook(patch_post))
        return self

    def close(self) -> None:
        if self._closed:
            return
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self._closed = True

    def __enter__(self) -> Self:
        return self.install()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "SUPPORTED_LOCATIONS",
    "ActivationCaptureSession",
    "ActivationLocation",
    "ActivationPatchSession",
    "ActivationPatchSpec",
    "ActivationSpec",
    "coerce_activation_spec",
    "coerce_patch_spec",
]
