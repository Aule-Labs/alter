from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from alter_engine.errors import EngineError
from alter_engine.evaluation import (
    _calibration_summary,
    evaluate_gpt2,
    read_evaluation_request,
)
from test_experiments import create_tiny_gpt2_with_tokenizer


def _sequence_request(target: str = " world tiny") -> dict:
    return {
        "schemaVersion": "1.0",
        "evaluationId": "sequence-fixture",
        "mode": "sequence",
        "examples": [{"inputText": "hello", "targetText": target}],
    }


def _choice_model(model_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    model_path.mkdir()
    torch.manual_seed(43)
    config = GPT2Config(
        vocab_size=6,
        n_positions=16,
        n_ctx=16,
        n_embd=8,
        n_layer=1,
        n_head=2,
        n_inner=16,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    GPT2LMHeadModel(config).save_pretrained(model_path, safe_serialization=True)
    tokenizer_data = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "tiny": 3, "A": 4, "B": 5}, unk_token="[UNK]"))
    tokenizer_data.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer_data, unk_token="[UNK]").save_pretrained(model_path)


def test_sequence_evaluation_measures_multi_token_nll_and_greedy_exact_match(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    create_tiny_gpt2_with_tokenizer(model_path)
    before = (model_path / "model.safetensors").read_bytes()
    request = _sequence_request()
    raw = json.dumps(request, separators=(",", ":")).encode()

    result = evaluate_gpt2(str(model_path), request, request_bytes=raw)

    assert result["operation"] == "gpt2-evaluation"
    assert result["mode"] == "sequence"
    assert result["inputSha256"]
    assert result["metrics"]["exampleCount"] == 1
    assert result["metrics"]["targetTokenCount"] == 2
    assert result["metrics"]["meanSequenceNll"] > 0
    assert result["metrics"]["meanTokenNll"] == pytest.approx(result["metrics"]["meanSequenceNll"] / result["metrics"]["targetTokenCount"])
    assert result["metrics"]["tokenPerplexity"] == pytest.approx(math.exp(result["metrics"]["meanTokenNll"]))
    assert result["metrics"]["exactMatchAccuracy"] in {0.0, 1.0}
    assert result["resourceUsage"]["forwardPasses"] == 3
    assert result["resourceUsage"]["modelLoads"] == 1
    assert (model_path / "model.safetensors").read_bytes() == before


def test_multiple_choice_evaluation_reports_accuracy_ece_and_multiclass_brier(tmp_path: Path) -> None:
    model_path = tmp_path / "choice-model"
    _choice_model(model_path)
    request = {
        "schemaVersion": "1.0",
        "evaluationId": "choice-fixture",
        "mode": "multiple-choice",
        "examples": [
            {
                "inputText": "hello",
                "options": [{"label": "A", "text": "A"}, {"label": "B", "text": "B"}],
                "targetLabel": "A",
            },
            {
                "inputText": "tiny",
                "options": [{"label": "A", "text": "A"}, {"label": "B", "text": "B"}],
                "targetLabel": "B",
            },
        ],
    }

    result = evaluate_gpt2(str(model_path), request)

    metrics = result["metrics"]
    assert result["mode"] == "multiple-choice"
    assert metrics["exampleCount"] == 2
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["expectedCalibrationError"] <= 1.0
    assert 0.0 <= metrics["brierScore"] <= 2.0
    assert metrics["bins"]
    assert result["resourceUsage"]["forwardPasses"] == 2


def test_calibration_metrics_use_fixed_bins_and_multiclass_squared_error() -> None:
    result = _calibration_summary([
        {"confidence": 0.9, "correct": True, "brier": (0.9 - 1) ** 2 + (0.1 - 0) ** 2},
        {"confidence": 0.8, "correct": False, "brier": (0.8 - 0) ** 2 + (0.2 - 1) ** 2},
    ])
    assert result["expectedCalibrationError"] == pytest.approx(0.45)
    assert result["brierScore"] == pytest.approx(0.65)
    assert result["bins"][0]["exampleCount"] == 1
    assert result["bins"][-1]["exampleCount"] == 1


def test_sequence_evaluation_rejects_forward_budget_and_boundary_retokenization(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    create_tiny_gpt2_with_tokenizer(model_path)
    with pytest.raises(EngineError) as budget_error:
        evaluate_gpt2(str(model_path), _sequence_request(" world"), max_forward_passes=1)
    assert budget_error.value.code == "MEMORY_BUDGET_EXCEEDED"

    with pytest.raises(EngineError) as boundary_error:
        evaluate_gpt2(str(model_path), _sequence_request("world"))
    assert boundary_error.value.code == "INVALID_REQUEST"
    assert "tokenization at the input boundary" in boundary_error.value.message


def test_evaluation_json_reader_rejects_duplicate_keys_and_oversized_request(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schemaVersion":"1.0","schemaVersion":"1.0"}', encoding="utf-8")
    with pytest.raises(EngineError) as duplicate_error:
        read_evaluation_request(str(duplicate))
    assert duplicate_error.value.code == "INVALID_REQUEST"

    large = tmp_path / "large.json"
    large.write_bytes(b" " * (4 * 1024 * 1024 + 1))
    with pytest.raises(EngineError) as size_error:
        read_evaluation_request(str(large))
    assert size_error.value.code == "MEMORY_BUDGET_EXCEEDED"


def test_evaluation_rejects_non_string_mode_as_invalid_request() -> None:
    request = _sequence_request()
    request["mode"] = {"unexpected": "object"}
    with pytest.raises(EngineError) as error:
        evaluate_gpt2("unused-model-path", request)
    assert error.value.code == "INVALID_REQUEST"
    assert "mode must be sequence or multiple-choice" in error.value.message
