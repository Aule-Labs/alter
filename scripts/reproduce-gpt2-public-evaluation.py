#!/usr/bin/env python3
"""Run the pinned local GPT-2/WinoGrande/ARC CPU reproduction.

This script never downloads model or dataset files. Supply the public files in
the local paths shown by --help; all generated prompts stay in output-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pyarrow
from pyarrow import parquet
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "engine" / "src"))

from alter_engine.checkpoint_export import export_optimized_checkpoint
from alter_engine.optimizer import _jcs_evaluation_bytes, run_autonomous_optimization
from alter_engine.safetensors import inspect_model

MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_WEIGHT_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
WINOGRANDE_SHA256 = "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_TRAIN_SHA256 = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"
ARC_VALIDATION_SHA256 = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"
ARC_TEST_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
SELECTION_SEED = "alter-public-gpt2-evaluation-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def stable_select(rows: list[dict[str, Any]], *, dataset: str, id_key: str, count: int, exclude_ids: set[str] | None = None) -> list[dict[str, Any]]:
    excluded = exclude_ids or set()
    ranked = sorted(
        (row for row in rows if row[id_key] not in excluded),
        key=lambda row: hashlib.sha256(f"{SELECTION_SEED}\0{dataset}\0{row[id_key]}".encode()).digest(),
    )
    if len(ranked) < count:
        raise ValueError(f"{dataset} has {len(ranked)} rows; {count} are required.")
    return ranked[:count]


def descriptor(dataset_id: str, revision: str, split: str, source: str, evaluation: dict[str, Any]) -> dict[str, str]:
    return {
        "datasetId": dataset_id,
        "revision": revision,
        "split": split,
        "source": source,
        "examplesSha256": hashlib.sha256(_jcs_evaluation_bytes(evaluation)).hexdigest(),
    }


def eval_set(examples: list[dict[str, str]], *, dataset_id: str, revision: str, split: str, source: str) -> dict[str, Any]:
    evaluation = {"metric": "target-token-probability", "examples": examples}
    return {"evaluation": evaluation, "dataset": descriptor(dataset_id, revision, split, source, evaluation)}


def evaluate_multiple_choice(model: Any, tokenizer: Any, evaluation: dict[str, Any]) -> dict[str, Any]:
    import torch

    token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False) for label in "ABCD"}
    if any(len(tokens) != 1 for tokens in token_ids.values()):
        raise ValueError(f"GPT-2 answer markers must each be one token; got {token_ids}.")
    correct = 0
    probability_sum = 0.0
    correct_by_example = []
    for example in evaluation["examples"]:
        options = re.findall(r"(?m)^([A-D]):", example["inputText"])
        target = example["targetText"].strip()
        if len(options) < 2 or target not in options:
            raise ValueError("A multiple-choice evaluation example has malformed answer labels.")
        inputs = tokenizer(example["inputText"], return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            probabilities = torch.softmax(model(**inputs).logits[0, -1, :].float(), dim=-1)
        scores = {label: float(probabilities[token_ids[label][0]]) for label in options}
        prediction = max(options, key=scores.__getitem__)
        is_correct = prediction == target
        correct += is_correct
        correct_by_example.append(is_correct)
        probability_sum += scores[target]
    count = len(evaluation["examples"])
    if count == 0:
        raise ValueError("A multiple-choice evaluation set cannot be empty.")
    return {"exampleCount": count, "correctCount": correct, "accuracy": correct / count, "meanCorrectAnswerMarkerProbability": probability_sum / count, "correctByExample": correct_by_example}


def exact_one_sided_mcnemar_p(improvements: int, regressions: int) -> float:
    discordant = improvements + regressions
    if discordant == 0:
        return 1.0
    return sum(math.comb(discordant, count) for count in range(improvements, discordant + 1)) / (2**discordant)


def winogrande_examples(rows: list[dict[str, Any]], labels: list[str], *, dataset: str, count: int, exclude_ids: set[str] | None = None) -> tuple[list[dict[str, str]], list[str]]:
    if len(rows) != len(labels):
        raise ValueError(f"{dataset}: example and label counts differ.")
    indexed = [{"row": row, "index": index} for index, row in enumerate(rows)]
    selected = sorted(
        (item for item in indexed if item["row"]["qID"] not in (exclude_ids or set())),
        key=lambda item: hashlib.sha256(f"{SELECTION_SEED}\0{dataset}\0{item['row']['qID']}".encode()).digest(),
    )[:count]
    examples: list[dict[str, str]] = []
    ids: list[str] = []
    for item in selected:
        row = item["row"]
        label = labels[item["index"]].strip()
        if label not in {"1", "2"}:
            raise ValueError(f"{dataset}: unsupported WinoGrande label for {row['qID']}.")
        ids.append(row["qID"])
        examples.append({
            "inputText": f"Sentence: {row['sentence']}\nA: {row['option1']}\nB: {row['option2']}\nAnswer:",
            "targetText": " A" if label == "1" else " B",
        })
    return examples, ids


def arc_examples(rows: list[dict[str, Any]], *, dataset: str, count: int, exclude_ids: set[str] | None = None) -> tuple[list[dict[str, str]], list[str]]:
    selected = stable_select(rows, dataset=dataset, id_key="id", count=count, exclude_ids=exclude_ids)
    examples: list[dict[str, str]] = []
    ids: list[str] = []
    for row in selected:
        choices = row["choices"]
        labels = choices["label"]
        texts = choices["text"]
        if len(labels) != len(texts) or row["answerKey"] not in labels or len(labels) < 2 or len(labels) > 4:
            raise ValueError(f"{dataset}: malformed multiple-choice item {row['id']}.")
        lines = [f"{label}: {text}" for label, text in zip(labels, texts, strict=True)]
        examples.append({"inputText": f"Question: {row['question']}\n" + "\n".join(lines) + "\nAnswer:", "targetText": f" {row['answerKey']}"})
        ids.append(row["id"])
    return examples, ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local, already downloaded openai-community/gpt2 snapshot.")
    parser.add_argument("--winogrande-zip", required=True, type=Path, help="Local WinoGrande 1.1 official archive.")
    parser.add_argument("--arc-dir", required=True, type=Path, help="Directory with ARC-Challenge train and validation parquet files.")
    parser.add_argument("--task", choices=("winogrande", "arc-challenge-test"), default="winogrande", help="Choose the untouched official ARC test split for a separately reported objective run.")
    parser.add_argument("--sample-profile", choices=("initial", "powered", "high-power"), default="initial", help="Use the original, 48-row powered, or 80-row high-power WinoGrande profile.")
    parser.add_argument("--minimum-improvement", type=float, default=0.01, help="Predeclare the absolute target-token probability improvement gate (default: 0.01).")
    parser.add_argument("--arc-test-file", type=Path, help="Pinned ARC test parquet; required for arc-challenge-test.")
    parser.add_argument("--exclude-protocol", action="append", type=Path, default=[], help="Prior public protocol JSON whose selected IDs must be excluded from this run.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New or empty directory for request, result, protocol, and export files.")
    args = parser.parse_args()
    if not math.isfinite(args.minimum_improvement) or not 0 <= args.minimum_improvement <= 1:
        raise ValueError("--minimum-improvement must be a finite value from 0 to 1.")

    model_weights = args.model_dir / "model.safetensors"
    if not model_weights.is_file() or sha256_file(model_weights) != MODEL_WEIGHT_SHA256:
        raise ValueError("model.safetensors is missing or does not match the pinned GPT-2 SHA-256.")
    if not args.winogrande_zip.is_file() or sha256_file(args.winogrande_zip) != WINOGRANDE_SHA256:
        raise ValueError("WinoGrande archive is missing or does not match the verified official archive SHA-256.")
    train_path = args.arc_dir / "train-00000-of-00001.parquet"
    validation_path = args.arc_dir / "validation-00000-of-00001.parquet"
    if sha256_file(train_path) != ARC_TRAIN_SHA256:
        raise ValueError("ARC-Challenge train parquet does not match the pinned dataset revision and SHA-256 value.")
    if args.task == "winogrande" and sha256_file(validation_path) != ARC_VALIDATION_SHA256:
        raise ValueError("ARC-Challenge validation parquet does not match the pinned dataset revision and SHA-256 value.")
    if args.task == "arc-challenge-test" and (args.arc_test_file is None or not args.arc_test_file.is_file() or sha256_file(args.arc_test_file) != ARC_TEST_SHA256):
        raise ValueError("arc-challenge-test requires the pinned ARC test parquet and SHA-256 value.")

    excluded = {"wino_train": set(), "wino_dev": set(), "arc_train": set(), "arc_validation": set(), "arc_test": set()}
    for exposure_path in args.exclude_protocol:
        exposure = json.loads(exposure_path.read_text(encoding="utf-8"))
        datasets = exposure.get("datasets", {})
        wino = datasets.get("winogrande", {})
        arc = datasets.get("arcChallenge", {})
        excluded["wino_train"].update(wino.get("train_xlSelectedIds", []))
        excluded["wino_dev"].update(wino.get("devSelectedIds", []))
        excluded["arc_train"].update(arc.get("trainSelectedIds", []))
        excluded["arc_validation"].update(arc.get("validationSelectedIds", []))
        excluded["arc_test"].update(arc.get("testSelectedIds", []))

    import zipfile

    with zipfile.ZipFile(args.winogrande_zip) as archive:
        def read_lines(name: str) -> list[str]:
            member = f"winogrande_1.1/{name}"
            with archive.open(member) as handle:
                return [line.decode("utf-8").rstrip("\r\n") for line in handle]

        winogrande_train = [json.loads(line) for line in read_lines("train_xl.jsonl")]
        winogrande_train_labels = read_lines("train_xl-labels.lst")
        winogrande_dev = [json.loads(line) for line in read_lines("dev.jsonl")]
        winogrande_dev_labels = read_lines("dev-labels.lst")

    arc_train = parquet.read_table(train_path).to_pylist()
    arc_validation = parquet.read_table(validation_path).to_pylist() if args.task == "winogrande" else []
    arc_test = parquet.read_table(args.arc_test_file).to_pylist() if args.task == "arc-challenge-test" and args.arc_test_file else []

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    answer_tokens = {label: tokenizer.encode(f" {label}", add_special_tokens=False) for label in ("A", "B", "C", "D")}
    if any(len(tokens) != 1 for tokens in answer_tokens.values()):
        raise ValueError(f"GPT-2 answer markers must each be one token; got {answer_tokens}.")

    if args.task == "winogrande":
        powered = args.sample_profile == "powered"
        high_power = args.sample_profile == "high-power"
        if high_power:
            wino_train_count, wino_dev_count, arc_train_count, arc_validation_count = 5, 80, 5, 18
        elif powered:
            wino_train_count, wino_dev_count, arc_train_count, arc_validation_count = 9, 48, 9, 24
        else:
            wino_train_count, wino_dev_count, arc_train_count, arc_validation_count = 6, 30, 6, 10
        wino_train_examples, wino_train_ids = winogrande_examples(winogrande_train, winogrande_train_labels, dataset="winogrande-train_xl", count=wino_train_count, exclude_ids=excluded["wino_train"])
        wino_dev_examples, wino_dev_ids = winogrande_examples(winogrande_dev, winogrande_dev_labels, dataset="winogrande-dev", count=wino_dev_count, exclude_ids=excluded["wino_dev"])
        arc_train_examples, arc_train_ids = arc_examples(arc_train, dataset="arc-challenge-train", count=arc_train_count, exclude_ids=excluded["arc_train"])
        arc_validation_examples, arc_validation_ids = arc_examples(arc_validation, dataset="arc-challenge-validation", count=arc_validation_count, exclude_ids=excluded["arc_validation"])
        objective_dev = eval_set(wino_train_examples, dataset_id="winogrande", revision="1.1", split="train_xl-development", source="https://github.com/allenai/winogrande")
        objective_heldout = eval_set(wino_dev_examples, dataset_id="winogrande", revision="1.1", split="dev-held-out-objective", source="https://github.com/allenai/winogrande")
        regression_dev = eval_set(arc_train_examples, dataset_id="ai2_arc/ARC-Challenge", revision=ARC_REVISION, split="train-development-regression", source="https://huggingface.co/datasets/allenai/ai2_arc")
        regression_heldout = eval_set(arc_validation_examples, dataset_id="ai2_arc/ARC-Challenge", revision=ARC_REVISION, split="validation-held-out-regression", source="https://huggingface.co/datasets/allenai/ai2_arc")
        task_row_ids = {"winograndeTrain": wino_train_ids, "winograndeDev": wino_dev_ids, "arcTrain": arc_train_ids, "arcValidation": arc_validation_ids}
        exclusion_sets = [wino_train_examples, wino_dev_examples, arc_train_examples, arc_validation_examples]
    else:
        arc_train_examples, arc_train_ids = arc_examples(arc_train, dataset="arc-challenge-train", count=6, exclude_ids=excluded["arc_train"])
        arc_test_examples, arc_test_ids = arc_examples(arc_test, dataset="arc-challenge-test", count=30, exclude_ids=excluded["arc_test"])
        wino_train_examples, wino_train_ids = winogrande_examples(winogrande_train, winogrande_train_labels, dataset="winogrande-train_xl-regression-dev", count=6, exclude_ids=excluded["wino_train"])
        wino_dev_examples, wino_dev_ids = winogrande_examples(winogrande_dev, winogrande_dev_labels, dataset="winogrande-dev-regression-held-out", count=10, exclude_ids=excluded["wino_dev"])
        objective_dev = eval_set(arc_train_examples, dataset_id="ai2_arc/ARC-Challenge", revision=ARC_REVISION, split="train-development-objective", source="https://huggingface.co/datasets/allenai/ai2_arc")
        objective_heldout = eval_set(arc_test_examples, dataset_id="ai2_arc/ARC-Challenge", revision=ARC_REVISION, split="test-held-out-objective", source="https://huggingface.co/datasets/allenai/ai2_arc")
        regression_dev = eval_set(wino_train_examples, dataset_id="winogrande", revision="1.1", split="train_xl-development-regression", source="https://github.com/allenai/winogrande")
        regression_heldout = eval_set(wino_dev_examples, dataset_id="winogrande", revision="1.1", split="dev-held-out-regression", source="https://github.com/allenai/winogrande")
        task_row_ids = {"arcTrain": arc_train_ids, "arcTest": arc_test_ids, "winograndeTrain": wino_train_ids, "winograndeDev": wino_dev_ids}
        exclusion_sets = [arc_train_examples, arc_test_examples, wino_train_examples, wino_dev_examples]

    all_examples = [example for row_set in exclusion_sets for example in row_set]
    example_inputs = [example["inputText"] for example in all_examples]
    if len(set(example_inputs)) != len(example_inputs):
        raise ValueError("Selected examples overlap across partitions after prompt construction.")

    model_manifest = inspect_model(str(args.model_dir))
    if model_manifest["architecture"] != "gpt2":
        raise ValueError("The supplied checkpoint is not the pinned GPT-2 model family.")
    powered = args.task == "winogrande" and args.sample_profile in {"powered", "high-power"}
    max_candidates = 2 if powered else 4
    evaluation_example_count = sum(
        len(item["evaluation"]["examples"])
        for item in [objective_dev, objective_heldout, regression_dev, regression_heldout]
    )
    profile_name = f"{args.task}-{args.sample_profile}"
    request = {
        "schemaVersion": "1.0",
        "optimizationId": f"gpt2-public-evaluation-{profile_name}-2026-12-26",
        "modelId": model_manifest["modelId"],
        "objective": {"metric": "target-token-probability", "direction": "maximize", "minimumHeldOutImprovement": args.minimum_improvement},
        "development": objective_dev,
        "developmentRegressionSets": [{"name": "unrelated development regression", "evaluation": regression_dev, "direction": "maximize", "maxWorsening": 0.02}],
        "heldOut": objective_heldout,
        "heldOutRegressionSets": [{"name": "unrelated held-out regression", "evaluation": regression_heldout, "direction": "maximize", "maxWorsening": 0.02}],
        "searchSpace": {"interventionKinds": ["mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling"], "layers": [0, 11], "maxCandidates": max_candidates, "activationScales": [1.5]},
        "maxIterations": 2,
        "statisticalTest": {"alpha": 0.05, "seed": 17, "resamples": 4096},
        "resourceBudget": {
            "maxModelBytes": 10 * 1024**3,
            "maxCpuBytes": 32 * 1024**3,
            "maxGpuBytes": 0,
            "maxContextTokens": 1024,
            "maxBatchSize": 1,
            "maxCandidateComponents": max_candidates,
            "maxEvaluationExamples": evaluation_example_count,
            "maxForwardPasses": 256,
            "maxOperationMs": 30 * 60 * 1000,
            "maxConcurrentExperiments": 1,
        },
    }

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")

    import torch

    protocol = {
        "task": args.task,
        "sampleProfile": args.sample_profile,
        "model": {"repo": "openai-community/gpt2", "revision": MODEL_REVISION, "weightsFile": "model.safetensors", "weightsSha256": MODEL_WEIGHT_SHA256},
        "datasets": {
            "winogrande": {"version": "1.1", "archiveSha256": WINOGRANDE_SHA256, "license": "CC-BY", "train_xlSelectedIds": task_row_ids["winograndeTrain"], "devSelectedIds": task_row_ids["winograndeDev"]},
            "arcChallenge": {"repo": "allenai/ai2_arc", "revision": ARC_REVISION, "license": "CC-BY-SA-4.0", "trainParquetSha256": ARC_TRAIN_SHA256, "validationParquetSha256": ARC_VALIDATION_SHA256 if args.task == "winogrande" else None, "testParquetSha256": ARC_TEST_SHA256 if args.task == "arc-challenge-test" else None, "trainSelectedIds": task_row_ids["arcTrain"], "validationSelectedIds": task_row_ids.get("arcValidation", []), "testSelectedIds": task_row_ids.get("arcTest", [])},
        },
        "selection": {"algorithm": "sort by SHA-256 of seed, dataset partition, and public row ID; take the first n", "seed": SELECTION_SEED},
        "promptTemplate": "WinoGrande: Sentence: {sentence}\nA: {option1}\nB: {option2}\nAnswer: ; ARC: Question: {question}\n{labeled choices}\nAnswer:",
        "metric": "Mean next-token probability assigned to the correct answer marker; this is not multiple-choice accuracy.",
        "answerMarkerTokenIds": answer_tokens,
        "predeclaredGate": {"objectiveAbsoluteProbabilityLift": args.minimum_improvement, "arcRegressionMaximumWorsening": 0.02, "alpha": 0.05, "seed": 17, "resamples": 4096, "candidateKinds": ["mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling"], "candidateActivationScale": 1.5, "candidateLayers": [0, 11]},
        "resources": {"backend": "CPU", "gpuBytes": 0, "forwardPassCap": 256, "maxIterations": 2, "maxCandidates": max_candidates, "evaluationExamples": evaluation_example_count},
        "excludedPriorExposureIds": {key: sorted(value) for key, value in excluded.items()},
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__, "pyarrow": pyarrow.__version__},
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    result = run_autonomous_optimization(request, model_path=str(args.model_dir), device_name="cpu")
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    export_summary: dict[str, Any] = {"attempted": result["status"] == "accepted"}
    behavioral_check: dict[str, Any] = {"attempted": result["status"] == "accepted"}
    if result["status"] == "accepted":
        destination = args.output_dir / "optimized-gpt2"
        export_summary = export_optimized_checkpoint(
            str(args.model_dir),
            result,
            str(destination),
            optimization_request=request,
            request_bytes=(args.output_dir / "request.json").read_bytes(),
            result_bytes=(args.output_dir / "result.json").read_bytes(),
        )
        exported_tokenizer = AutoTokenizer.from_pretrained(str(destination), local_files_only=True, trust_remote_code=False)
        exported_model = AutoModelForCausalLM.from_pretrained(str(destination), local_files_only=True, trust_remote_code=False).to("cpu").eval()
        inputs = exported_tokenizer(objective_heldout["evaluation"]["examples"][0]["inputText"], return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            next_token_logits = exported_model(**inputs).logits[:, -1, :]
        if not torch.isfinite(next_token_logits).all().item():
            raise RuntimeError("Exported GPT-2 checkpoint failed independent CPU execution.")
        export_summary["independentExecution"] = {"passed": True, "device": "cpu", "finiteLogits": True}
        export_summary["tokenizerFilesReloaded"] = bool(exported_tokenizer.get_vocab())
        source_tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
        source_model = AutoModelForCausalLM.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False).to("cpu").eval()
        behavioral_sets = [
            ("winogrande-heldout", objective_heldout["evaluation"]),
            ("arc-heldout-regression", regression_heldout["evaluation"]),
        ]
        behavioral_rows = {}
        for name, evaluation in behavioral_sets:
            source_scores = evaluate_multiple_choice(source_model, source_tokenizer, evaluation)
            exported_scores = evaluate_multiple_choice(exported_model, exported_tokenizer, evaluation)
            source_correct = source_scores.pop("correctByExample")
            exported_correct = exported_scores.pop("correctByExample")
            improvements = sum(not before and after for before, after in zip(source_correct, exported_correct, strict=True))
            regressions = sum(before and not after for before, after in zip(source_correct, exported_correct, strict=True))
            behavioral_rows[name] = {
                "source": source_scores,
                "optimized": exported_scores,
                "accuracyDifference": exported_scores["accuracy"] - source_scores["accuracy"],
                "pairedImprovements": improvements,
                "pairedRegressions": regressions,
                "mcnemarExactOneSidedP": exact_one_sided_mcnemar_p(improvements, regressions),
            }
        behavioral_check.update({
            "method": "argmax over answer labels present in each prompt; correct-token probabilities are descriptive",
            "datasets": behavioral_rows,
            "resources": {"backend": "CPU", "forwardPasses": 2 * sum(len(item[1]["examples"]) for item in behavioral_sets), "modelLoads": 2},
            "interpretation": "This is a secondary held-out answer-accuracy check, not part of the optimizer acceptance gate.",
        })
    (args.output_dir / "export.json").write_text(json.dumps(export_summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "behavioral-check.json").write_text(json.dumps(behavioral_check, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "statisticalSupport": result["statisticalSupport"], "resourceUsage": result["resourceUsage"], "outputDir": str(args.output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
