from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alter_engine.run_receipts import (
    RunReceiptError,
    load_run_receipt_schema,
    validate_run_receipt,
    write_run_receipt,
)

FIXTURE = Path(__file__).parent / "fixtures" / "run-receipt.v1.json"
_MODEL_BYTES = b"synthetic test tensor metadata; not model weights\n"
_CONFIG_BYTES = b'{"model_type":"synthetic-fixture"}\n'
_PROMPT = "Synthetic fixture prompt"


def _write_kwargs(tmp_path: Path, **overrides: object) -> dict[str, object]:
    model_file = tmp_path / "fixture.safetensors"
    config_file = tmp_path / "config.json"
    model_file.write_bytes(_MODEL_BYTES)
    config_file.write_bytes(_CONFIG_BYTES)
    values: dict[str, object] = {
        "alter_commit": "0" * 40,
        "created_utc": "2026-12-22T07:00:00Z",
        "model_source": "synthetic://fixture",
        "model_files": {"fixture.safetensors": model_file},
        "config_file": config_file,
        "family_id": "synthetic-fixture",
        "prompts": [_PROMPT],
        "tokenizer_name": "synthetic-tokenizer",
        "tokenizer_revision": "fixture-v1",
        "token_counts_per_prompt": [3],
        "hooks": [{"name": "resid_pre", "shape": [1, 4], "dtype": "float32"}],
        "interventions": [],
        "seed": 17,
        "sampling_parameters": {"sample_count": 0},
        "runtime_backend": "synthetic",
        "compute_dtype": "float32",
        "library_versions": {"python": "3.12"},
        "device": {
            "adapter": {"value": "software", "source": "reported"},
            "free_memory_bytes": {"value": None, "source": "unknown"},
        },
        "limits_applied": [
            {"name": "max_context_tokens", "value": 32, "unit": "tokens"}
        ],
        "result_values": {"delta": 0.0},
        "notes": "Synthetic receipt fixture; no model data or measured result.",
    }
    values.update(overrides)
    return values


def test_source_schema_declares_required_v1_fields() -> None:
    schema_path = (
        Path(__file__).parents[2]
        / "packages"
        / "engine"
        / "src"
        / "alter_engine"
        / "run-receipt.v1.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert load_run_receipt_schema() == schema
    assert (
        schema["$id"] == "https://alter.aulelabs.dev/schemas/run-receipt.v1.schema.json"
    )
    assert schema["properties"]["schema_version"] == {"const": "1.0"}
    assert "device" in schema["required"]
    assert "results" in schema["required"]
    assert set(schema["properties"]) == set(
        json.loads(FIXTURE.read_text(encoding="utf-8"))
    )


def test_checked_in_fixture_is_writer_output_and_valid() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    validate_run_receipt(fixture)

    # Rebuild with the fixture's declared deterministic inputs and compare all
    # hashes, fields, and serialization semantics to the checked-in example.
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "receipt.json"
        write_run_receipt(target, **_write_kwargs(Path(directory)))
        assert json.loads(target.read_text(encoding="utf-8")) == fixture


def test_writer_computes_model_config_and_prompt_hashes(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))

    assert (
        receipt["model"]["file_sha256"]["fixture.safetensors"]
        == hashlib.sha256(_MODEL_BYTES).hexdigest()
    )
    assert (
        receipt["model"]["config_sha256"] == hashlib.sha256(_CONFIG_BYTES).hexdigest()
    )
    assert (
        receipt["prompts"][0]["sha256"]
        == hashlib.sha256(_PROMPT.encode("utf-8")).hexdigest()
    )
    validate_run_receipt(receipt)


def test_writer_hashes_a_results_file_when_selected(tmp_path: Path) -> None:
    result_file = tmp_path / "result.json"
    result_file.write_text('{"synthetic":true}\n', encoding="utf-8")
    kwargs = _write_kwargs(tmp_path)
    kwargs.pop("result_values")
    kwargs["result_file"] = result_file
    destination = tmp_path / "receipt.json"

    write_run_receipt(destination, **kwargs)
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    assert receipt["results"]["file"]["name"] == "result.json"
    assert (
        receipt["results"]["file"]["sha256"]
        == hashlib.sha256(result_file.read_bytes()).hexdigest()
    )


def test_writer_rejects_result_file_outside_receipt_directory(tmp_path: Path) -> None:
    kwargs = _write_kwargs(tmp_path)
    kwargs.pop("result_values")
    result_file = tmp_path / "result.json"
    result_file.write_text('{"synthetic":true}\n', encoding="utf-8")
    kwargs["result_file"] = result_file
    receipt_directory = tmp_path / "receipts"
    receipt_directory.mkdir()
    destination = receipt_directory / "receipt.json"

    with pytest.raises(RunReceiptError, match="must be co-located with its receipt"):
        write_run_receipt(destination, **kwargs)
    assert not destination.exists()


def test_writer_refuses_unavailable_required_hash_without_creating_receipt(
    tmp_path: Path,
) -> None:
    kwargs = _write_kwargs(tmp_path)
    kwargs["model_files"] = {"missing.safetensors": tmp_path / "missing.safetensors"}
    destination = tmp_path / "receipt.json"

    with pytest.raises(RunReceiptError, match="Required hash could not be computed"):
        write_run_receipt(destination, **kwargs)
    assert not destination.exists()


def test_writer_does_not_overwrite_an_existing_receipt(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    destination.write_text("preserve this file\n", encoding="utf-8")

    with pytest.raises(RunReceiptError, match="could not be created exclusively"):
        write_run_receipt(destination, **_write_kwargs(tmp_path))
    assert destination.read_text(encoding="utf-8") == "preserve this file\n"


def test_validator_rejects_missing_fields_unknown_versions_and_extra_fields(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))

    missing = dict(receipt)
    del missing["runtime"]
    with pytest.raises(RunReceiptError, match="missing required properties"):
        validate_run_receipt(missing)

    unknown = dict(receipt)
    unknown["schema_version"] = "2.0"
    with pytest.raises(RunReceiptError, match="must equal 1.0"):
        validate_run_receipt(unknown)

    extra = dict(receipt)
    extra["not_a_v1_field"] = True
    with pytest.raises(RunReceiptError, match="unsupported properties"):
        validate_run_receipt(extra)


def test_validator_rejects_a_prompt_hash_that_does_not_match_its_text(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["prompts"][0]["sha256"] = "0" * 64

    with pytest.raises(RunReceiptError, match="does not match the prompt text"):
        validate_run_receipt(receipt)


@pytest.mark.parametrize(
    "source",
    [
        ".",
        "..",
        "../private/model",
        "models/model",
        r"C:private\model",
        r"C:\private\model",
    ],
)
def test_validator_rejects_relative_posix_and_windows_model_sources(
    source: str, tmp_path: Path
) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["model"]["source"] = source

    with pytest.raises(RunReceiptError):
        validate_run_receipt(receipt)


def test_validator_rejects_an_absolute_local_model_source(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["model"]["source"] = str(tmp_path / "model")

    with pytest.raises(
        RunReceiptError, match="must not expose a local filesystem path"
    ):
        validate_run_receipt(receipt)


@pytest.mark.parametrize(
    "source", ["alter-model-v1", "hf://org/model@revision", "urn:alter:model-id"]
)
def test_validator_accepts_opaque_and_uri_model_sources(
    source: str, tmp_path: Path
) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["model"]["source"] = source

    validate_run_receipt(receipt)


def test_validator_requires_utc_timestamp_suffix(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["created_utc"] = "2026-12-22T07:00:00+01:00"

    with pytest.raises(RunReceiptError, match=r"must end in Z or \+00:00"):
        validate_run_receipt(receipt)


def test_validator_rejects_token_counts_not_aligned_to_prompts(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["tokenizer"]["token_counts_per_prompt"] = []

    with pytest.raises(RunReceiptError, match="one count per prompt"):
        validate_run_receipt(receipt)


def test_validator_rejects_device_probe_without_a_source_tag(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["device"]["free_memory_bytes"] = {"value": 4096}

    with pytest.raises(RunReceiptError, match="missing required properties"):
        validate_run_receipt(receipt)


def test_validator_rejects_unknown_or_inconsistent_device_source_tags(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "receipt.json"
    write_run_receipt(destination, **_write_kwargs(tmp_path))
    receipt = json.loads(destination.read_text(encoding="utf-8"))
    receipt["device"]["adapter"]["source"] = "estimated"

    with pytest.raises(
        RunReceiptError, match="must be measured, reported, default, or unknown"
    ):
        validate_run_receipt(receipt)

    receipt["device"]["adapter"] = {"value": "guess", "source": "unknown"}
    with pytest.raises(
        RunReceiptError, match="must be null only when source is unknown"
    ):
        validate_run_receipt(receipt)
