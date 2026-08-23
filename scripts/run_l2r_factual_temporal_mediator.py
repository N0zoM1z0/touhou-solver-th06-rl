#!/usr/bin/env python3
"""Run the preregistered factual temporal-mediator development gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY / "src") not in sys.path:
    sys.path.insert(0, str(REPOSITORY / "src"))

from th06_rl.action_intention_objects import (  # noqa: E402
    load_object_history_action_intention_dataset,
)
from th06_rl.temporal_mediator_hazard import (  # noqa: E402
    EVALUATION_SCHEMA,
    FIT_SCHEMA,
    evaluate_temporal_mediator_models,
    fit_temporal_mediator_models,
)


PREREG_SCHEMA = "th06-rl-l2r-factual-temporal-mediator-prereg-v1"
PLAN_SCHEMA = "th06-rl-l2r-factual-temporal-mediator-plan-v1"
RESULT_SCHEMA = "th06-rl-l2r-factual-temporal-mediator-result-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _repository_path(value: object) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("repository path must be a non-empty relative string")
    path = (REPOSITORY / value).resolve()
    if path != REPOSITORY and REPOSITORY not in path.parents:
        raise ValueError("repository path escapes checkout")
    return path


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPOSITORY).as_posix()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _repository_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _require_clean_worktree() -> None:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        raise ValueError("commit the preregistration and implementation before fitting")


def load_prereg(path: Path) -> dict[str, Any]:
    prereg = _object(path.resolve())
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ValueError("L2r preregistration schema mismatch")
    for key in ("data", "fit", "evaluation", "gate", "paths", "sha256_bindings"):
        if not isinstance(prereg.get(key), dict):
            raise ValueError(f"L2r preregistration lacks {key}")
    if prereg["data"] != {
        "source_experiment_id": "l2m-stage4-intention-hazard-v1",
        "reuse_without_mutation": True,
        "reuses_previously_evaluated_validation_as_development": True,
        "independent_confirmation": False,
        "split_unit": "complete-physical-episode",
        "train_episode_count": 12,
        "development_episode_count": 6,
    }:
        raise ValueError("L2r data scope changed")
    expected_fit = {
        "horizon_decision_roots": 12,
        "history_length_decision_roots": 16,
        "history_hidden_width": 16,
        "object_hidden_width": 16,
        "object_token_cap": 72,
        "latent_width": 32,
        "offset_width": 8,
        "models": [
            "factorized_centered",
            "marginal_primary",
            "factorized_state_only",
        ],
        "primary_loss": "right-censored-physical-hit-discrete-hazard-log-score",
        "auxiliary_action_end_weight": 0.25,
        "auxiliary_control_dead_end_weight": 0.25,
        "epochs": 40,
        "batch_size": 2048,
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 5.0,
        "seed": 20260890,
        "threads": 32,
        "torch_version": "2.8.0+cpu",
        "dataset_workers": 8,
        "max_rows_per_split": 100000,
        "maximum_parameter_count": 20000,
        "require_zero_token_truncation": True,
        "shared_initialization": True,
        "shared_minibatch_order": True,
        "validation_early_stopping": False,
    }
    expected_evaluation = {
        "bootstrap_samples": 5000,
        "bootstrap_seed": 20260900,
        "assignment_randomization_samples": 2000,
        "assignment_randomization_seed": 20260901,
        "calibration_bins": 10,
        "use": "reused-unblinded-development-only",
    }
    expected_gate = {
        "minimum_development_episodes_favoring": 4,
        "maximum_development_assignment_randomization_p": 0.1,
        "maximum_calibration_in_the_large_absolute": 0.005,
        "maximum_expected_calibration_error": 0.01,
        "maximum_saturated_fraction": 0.001,
        "auxiliary_accuracy_alone_can_pass": False,
        "fresh_complete_episode_confirmation_required": True,
        "online_wine_admitted": False,
        "value_learning_admitted": False,
    }
    if (
        prereg["fit"] != expected_fit
        or prereg["evaluation"] != expected_evaluation
        or prereg["gate"] != expected_gate
    ):
        raise ValueError("L2r fit, evaluation, or gate changed")
    if (
        prereg.get("online_wine") is not False
        or prereg.get("fits_model") is not True
        or prereg.get("runs_learned_policy") is not False
    ):
        raise ValueError("L2r is offline development only")
    bound = (
        "source_l2m_result",
        "source_l2q_result",
        "source_l2m_collection_ledger",
        "source_l2l_collection_ledger",
        "history_dataset_module",
        "primitive_dataset_module",
        "object_intention_dataset_module",
        "temporal_mediator_module",
        "experiment_runner",
    )
    for key in (
        "artifact_root",
        "experiment_plan",
        "experiment_result",
        *bound,
    ):
        if key not in prereg["paths"]:
            raise ValueError(f"L2r path missing: {key}")
        _repository_path(prereg["paths"][key])
    for key in bound:
        source = _repository_path(prereg["paths"][key])
        if not source.is_file() or _sha256(source) != prereg["sha256_bindings"].get(key):
            raise ValueError(f"preregistered L2r input differs: {key}")
    source_result = _object(_repository_path(prereg["paths"]["source_l2m_result"]))
    admission_result = _object(_repository_path(prereg["paths"]["source_l2q_result"]))
    if source_result.get("complete") is not True or source_result.get(
        "collection_admitted"
    ) is not True:
        raise ValueError("L2r source corpus was not admitted")
    if (
        admission_result.get("complete") is not True
        or admission_result.get("decision")
        != "history-object-centered-family-failed-no-value-learning"
    ):
        raise ValueError("L2r was not admitted by the L2q stopping boundary")
    return prereg


def _evidence_by_episode(prereg: dict[str, Any]) -> dict[str, dict[str, object]]:
    evidence = {}
    for key in ("source_l2l_collection_ledger", "source_l2m_collection_ledger"):
        ledger = _object(_repository_path(prereg["paths"][key]))
        if ledger.get("complete") is not True:
            raise ValueError("L2r collection ledger is incomplete")
        for row in ledger["episodes"]:
            episode_id = str(row["run_id"])
            if episode_id in evidence:
                raise ValueError("L2r source ledgers duplicate an episode")
            evidence[episode_id] = row
    return evidence


def _run_dirs(
    inventory: list[dict[str, object]], evidence: dict[str, dict[str, object]]
) -> list[Path]:
    paths = []
    for expected in inventory:
        episode_id = str(expected["episode_id"])
        row = evidence.get(episode_id)
        if row is None or any(
            row.get(key) != expected.get(key)
            for key in ("run_sha256", "manifest_sha256")
        ):
            raise ValueError(f"L2r source episode differs: {episode_id}")
        paths.append(_repository_path(row["run_dir"]))
    return paths


def _check_inventory(
    observed: tuple[dict[str, object], ...], expected: list[dict[str, object]]
) -> None:
    keys = ("episode_id", "run_sha256", "manifest_sha256", "accepted_rows", "positives")
    projected = [{key: row.get(key) for key in keys} for row in observed]
    reference = [{key: row.get(key) for key in keys} for row in expected]
    if projected != reference:
        raise ValueError("L2r source inventory differs from frozen L2m")


def run(prereg_path: Path) -> dict[str, object]:
    _require_clean_worktree()
    prereg_path = prereg_path.resolve()
    prereg = load_prereg(prereg_path)
    paths = prereg["paths"]
    plan_path = _repository_path(paths["experiment_plan"])
    result_path = _repository_path(paths["experiment_result"])
    fit_path = _repository_path(paths["artifact_root"]) / "fixed-fit.json"
    prereg_hash = _sha256(prereg_path)
    if result_path.is_file():
        result = _object(result_path)
        if (
            result.get("schema") != RESULT_SCHEMA
            or result.get("preregistration_sha256") != prereg_hash
        ):
            raise ValueError("completed L2r result differs")
        return result
    commit = _repository_commit()
    if plan_path.is_file():
        plan = _object(plan_path)
        if plan.get("repository_commit") != commit:
            raise ValueError("L2r immutable plan commit differs")
    else:
        plan = {
            "schema": PLAN_SCHEMA,
            "experiment_id": prereg["experiment_id"],
            "started_at": datetime.now(timezone.utc).isoformat(),
            "repository_commit": commit,
            "preregistration_path": _relative(prereg_path),
            "preregistration_sha256": prereg_hash,
            "online_wine": False,
            "independent_confirmation": False,
        }
        _atomic_json(plan_path, plan)

    source = _object(_repository_path(paths["source_l2m_result"]))
    evidence = _evidence_by_episode(prereg)
    settings = prereg["fit"]
    train = load_object_history_action_intention_dataset(
        _run_dirs(source["train_inventory"], evidence),
        exposure_roots=int(settings["horizon_decision_roots"]),
        history_length=int(settings["history_length_decision_roots"]),
        token_cap=int(settings["object_token_cap"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=int(settings["dataset_workers"]),
    )
    development = load_object_history_action_intention_dataset(
        _run_dirs(source["validation_inventory"], evidence),
        exposure_roots=int(settings["horizon_decision_roots"]),
        history_length=int(settings["history_length_decision_roots"]),
        token_cap=int(settings["object_token_cap"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=min(int(settings["dataset_workers"]), 6),
    )
    _check_inventory(train.source.source.inventory, source["train_inventory"])
    _check_inventory(development.source.source.inventory, source["validation_inventory"])
    if set(train.episode_ids) & set(development.episode_ids):
        raise ValueError("L2r train/development episode leakage")
    if bool(settings["require_zero_token_truncation"]) and (
        int(np.sum(train.truncated_token_counts))
        or int(np.sum(development.truncated_token_counts))
    ):
        raise ValueError("L2r observed-object facts were truncated")

    if fit_path.is_file():
        fit_artifact = _object(fit_path)
        if (
            fit_artifact.get("repository_commit") != commit
            or fit_artifact.get("preregistration_sha256") != prereg_hash
        ):
            raise ValueError("L2r fit checkpoint identity differs")
        fit = fit_artifact["fit"]
    else:
        fit = fit_temporal_mediator_models(
            train,
            history_hidden_width=int(settings["history_hidden_width"]),
            object_hidden_width=int(settings["object_hidden_width"]),
            latent_width=int(settings["latent_width"]),
            offset_width=int(settings["offset_width"]),
            epochs=int(settings["epochs"]),
            batch_size=int(settings["batch_size"]),
            learning_rate=float(settings["learning_rate"]),
            weight_decay=float(settings["weight_decay"]),
            gradient_clip_norm=float(settings["gradient_clip_norm"]),
            auxiliary_action_end_weight=float(settings["auxiliary_action_end_weight"]),
            auxiliary_control_dead_end_weight=float(
                settings["auxiliary_control_dead_end_weight"]
            ),
            seed=int(settings["seed"]),
            threads=int(settings["threads"]),
            expected_torch_version=str(settings["torch_version"]),
        )
        if fit["architecture"]["parameter_count_per_model"] > int(
            settings["maximum_parameter_count"]
        ):
            raise ValueError("L2r fixed model exceeds its parameter bound")
        fit_artifact = {
            "schema": "th06-rl-l2r-factual-temporal-mediator-fit-artifact-v1",
            "experiment_id": prereg["experiment_id"],
            "repository_commit": commit,
            "preregistration_sha256": prereg_hash,
            "fit_schema": FIT_SCHEMA,
            "fit": fit,
        }
        _atomic_json(fit_path, fit_artifact)

    evaluation = prereg["evaluation"]
    gate = prereg["gate"]
    result_evaluation = evaluate_temporal_mediator_models(
        fit,
        development,
        batch_size=int(settings["batch_size"]),
        bootstrap_samples=int(evaluation["bootstrap_samples"]),
        bootstrap_seed=int(evaluation["bootstrap_seed"]),
        randomization_samples=int(evaluation["assignment_randomization_samples"]),
        randomization_seed=int(evaluation["assignment_randomization_seed"]),
        calibration_bins=int(evaluation["calibration_bins"]),
        minimum_favorable_episodes=int(gate["minimum_development_episodes_favoring"]),
        maximum_randomization_p=float(
            gate["maximum_development_assignment_randomization_p"]
        ),
        maximum_calibration_in_the_large_absolute=float(
            gate["maximum_calibration_in_the_large_absolute"]
        ),
        maximum_expected_calibration_error=float(
            gate["maximum_expected_calibration_error"]
        ),
        maximum_saturated_fraction=float(gate["maximum_saturated_fraction"]),
    )
    passed = bool(result_evaluation["summary"]["development_gate_passed"])
    decision = (
        "freeze-temporal-mediator-spec-for-fresh-confirmation"
        if passed
        else "temporal-mediator-development-gate-failed-stop-h12-action-ranking"
    )
    result = {
        "schema": RESULT_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(prereg_path),
        "preregistration_sha256": prereg_hash,
        "plan_path": _relative(plan_path),
        "plan_sha256": _sha256(plan_path),
        "fit_path": _relative(fit_path),
        "fit_sha256": _sha256(fit_path),
        "train_inventory": list(train.inventory),
        "development_inventory": list(development.inventory),
        "evaluation": result_evaluation,
        "decision": decision,
        "fresh_confirmation_required": True,
        "online_wine": None,
        "runs_learned_policy": False,
        "value_learning_admitted": False,
        "complete": True,
    }
    _atomic_json(result_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=REPOSITORY / "experiments/l2r-factual-temporal-mediator-v1.json",
    )
    return parser.parse_args()


def main() -> int:
    result = run(parse_args().preregistration)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
