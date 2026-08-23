#!/usr/bin/env python3
"""Run the frozen read-only L2n intention-boundary diagnosis once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
if str(REPOSITORY / "src") not in sys.path:
    sys.path.insert(0, str(REPOSITORY / "src"))

from scripts.gate_parallel_wine import (  # noqa: E402
    _atomic_json,
    _object,
    _repository_commit,
    _sha256,
)
from scripts.run_l1_stage4 import (  # noqa: E402
    _relative,
    _repository_path,
    _require_clean_worktree,
    _work_event,
)
from th06_rl.action_intention_diagnostics import (  # noqa: E402
    DIAGNOSIS_SCHEMA,
    diagnose_action_intention_split,
    load_action_intention_diagnostic_dataset,
)


PREREG_SCHEMA = "th06-rl-l2n-intention-boundary-prereg-v1"
PLAN_SCHEMA = "th06-rl-l2n-intention-boundary-plan-v1"
RESULT_SCHEMA = "th06-rl-l2n-intention-boundary-result-v1"


def load_prereg(path: Path) -> dict[str, Any]:
    prereg = _object(path.resolve())
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ValueError("L2n preregistration schema mismatch")
    for key in ("data", "diagnosis", "gate", "paths", "sha256_bindings"):
        if not isinstance(prereg.get(key), dict):
            raise ValueError(f"L2n preregistration lacks {key}")
    data = prereg["data"]
    diagnosis = prereg["diagnosis"]
    gate = prereg["gate"]
    if data != {
        "source_experiment_id": "l2m-stage4-intention-hazard-v1",
        "reuse_without_mutation": True,
        "reuses_previously_evaluated_validation": True,
        "independent_confirmation": False,
        "split_unit": "complete-physical-episode",
        "train_episode_count": 12,
        "validation_episode_count": 6,
    }:
        raise ValueError("L2n data scope changed")
    if diagnosis != {
        "exposure_roots": 12,
        "dataset_workers": 4,
        "max_rows_per_split": 100000,
        "bootstrap_samples": 5000,
        "train_bootstrap_seed": 20260827,
        "validation_bootstrap_seed": 20260828,
        "assignment_randomization_samples": 5000,
        "assignment_randomization_seed": 20260829,
        "source_reproduction_tolerance": 1e-12,
        "moving_parts": [
            "conditional-admissible-set-support",
            "lifecycle-and-frozen-loss-decomposition",
            "heldout-uniform-assignment-randomization",
        ],
    }:
        raise ValueError("L2n diagnosis settings changed")
    if gate != {
        "descriptive_only": True,
        "source_l2m_reproduction_required": True,
        "fresh_confirmation_required_for_promotion": True,
        "new_fit_admitted": False,
        "online_wine_admitted": False,
        "history_admitted": False,
        "value_learning_admitted": False,
    }:
        raise ValueError("L2n gate changed")
    if prereg.get("online_wine") is not False or prereg.get("fits_model") is not False:
        raise ValueError("L2n may not run Wine or fit a model")
    paths = prereg["paths"]
    bindings = prereg["sha256_bindings"]
    bound_inputs = (
        "source_l2m_preregistration",
        "source_l2m_result",
        "source_l2m_fit",
        "source_l2m_collection_ledger",
        "source_l2l_result",
        "source_l2l_collection_ledger",
        "diagnosis_module",
        "diagnosis_runner",
    )
    for key in (
        "artifact_root",
        "experiment_plan",
        "experiment_result",
        "work_log_root",
        *bound_inputs,
    ):
        _repository_path(paths[key])
    for key in bound_inputs:
        source = _repository_path(paths[key])
        if not source.is_file() or _sha256(source) != bindings.get(key):
            raise ValueError(f"preregistered L2n input differs: {key}")
    source = _object(_repository_path(paths["source_l2m_result"]))
    if (
        source.get("complete") is not True
        or source.get("decision") != "reject-h12-action-intention-hazard"
        or source.get("collection_admitted") is not True
        or source.get("runs_learned_policy") is not False
    ):
        raise ValueError("L2n source is not the frozen completed L2m result")
    return prereg


def _evidence_by_episode(prereg: dict[str, Any]) -> dict[str, dict[str, object]]:
    paths = prereg["paths"]
    ledgers = (
        _object(_repository_path(paths["source_l2l_collection_ledger"])),
        _object(_repository_path(paths["source_l2m_collection_ledger"])),
    )
    evidence: dict[str, dict[str, object]] = {}
    for ledger in ledgers:
        if ledger.get("complete") is not True:
            raise ValueError("L2n source collection ledger is incomplete")
        for row in ledger["episodes"]:
            episode_id = str(row["run_id"])
            if episode_id in evidence:
                raise ValueError("L2n source ledgers duplicate an episode")
            evidence[episode_id] = row
    return evidence


def _run_dirs(
    inventory: list[dict[str, object]],
    evidence: dict[str, dict[str, object]],
) -> list[Path]:
    paths = []
    for expected in inventory:
        episode_id = str(expected["episode_id"])
        row = evidence.get(episode_id)
        if row is None:
            raise ValueError(f"L2n source episode is absent: {episode_id}")
        if (
            row.get("run_sha256") != expected.get("run_sha256")
            or row.get("manifest_sha256") != expected.get("manifest_sha256")
        ):
            raise ValueError(f"L2n source episode identity differs: {episode_id}")
        paths.append(_repository_path(row["run_dir"]))
    return paths


def _check_inventory(
    observed: tuple[dict[str, object], ...],
    expected: list[dict[str, object]],
) -> None:
    keys = ("episode_id", "run_sha256", "manifest_sha256", "accepted_rows", "positives")
    projected_observed = [
        {key: row.get(key) for key in keys}
        for row in observed
    ]
    projected_expected = [
        {key: row.get(key) for key in keys}
        for row in expected
    ]
    if projected_observed != projected_expected:
        raise ValueError("L2n diagnostic inventory differs from frozen L2m")


def _source_reproduction(
    diagnosis: dict[str, object],
    source: dict[str, object],
    fit: dict[str, object],
) -> dict[str, object]:
    evaluation = source["evaluation"]
    validation = diagnosis["validation"]
    expected_metrics = evaluation["metrics"]
    errors = {
        "full_validation_brier": abs(
            float(validation["metrics"]["full_group_start_action"]["brier"])
            - float(expected_metrics["full_group_start_action"]["brier"])
        ),
        "state_validation_brier": abs(
            float(validation["metrics"]["state_only"]["brier"])
            - float(expected_metrics["state_only"]["brier"])
        ),
        "validation_action_delta": abs(
            float(validation["overall"]["full_minus_state_only_brier"])
            - float(evaluation["bootstrap"]["full_minus_state_only_brier"]["point"])
        ),
        "train_full_brier": abs(
            float(diagnosis["train"]["metrics"]["full_group_start_action"]["brier"])
            - float(fit["train"]["metrics"]["full_group_start_action"]["brier"])
        ),
        "train_state_brier": abs(
            float(diagnosis["train"]["metrics"]["state_only"]["brier"])
            - float(fit["train"]["metrics"]["state_only"]["brier"])
        ),
    }
    return {
        "absolute_errors": errors,
        "maximum_absolute_error": max(float(value) for value in errors.values()),
    }


def run(prereg_path: Path) -> dict[str, object]:
    _require_clean_worktree()
    prereg_path = prereg_path.resolve()
    prereg = load_prereg(prereg_path)
    paths = prereg["paths"]
    artifact_root = _repository_path(paths["artifact_root"])
    plan_path = _repository_path(paths["experiment_plan"])
    result_path = _repository_path(paths["experiment_result"])
    if result_path.is_file():
        result = _object(result_path)
        if (
            result.get("schema") != RESULT_SCHEMA
            or result.get("preregistration_sha256") != _sha256(prereg_path)
        ):
            raise ValueError("completed L2n result differs")
        return result

    commit = _repository_commit()
    if plan_path.is_file():
        plan = _object(plan_path)
        work_log = _repository_path(plan.get("work_log_path"))
    else:
        if artifact_root.exists() and any(artifact_root.iterdir()):
            raise ValueError("L2n artifact root lacks its immutable plan")
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        work_log = _repository_path(paths["work_log_root"]) / (
            f"{started}-{prereg['experiment_id']}"
        )
        if work_log.exists():
            raise ValueError(f"work log already exists: {work_log}")
        _atomic_json(work_log / "session.json", {
            "schema": "th06-rl-work-log-session-v1",
            "experiment_id": prereg["experiment_id"],
            "repository_commit": commit,
            "preregistration_path": _relative(prereg_path),
            "preregistration_sha256": _sha256(prereg_path),
        })
        plan = {
            "schema": PLAN_SCHEMA,
            "experiment_id": prereg["experiment_id"],
            "repository_commit": commit,
            "preregistration_path": _relative(prereg_path),
            "preregistration_sha256": _sha256(prereg_path),
            "source_l2m_result_sha256": prereg["sha256_bindings"]["source_l2m_result"],
            "work_log_path": _relative(work_log),
            "online_wine": False,
            "fits_model": False,
            "independent_confirmation": False,
        }
        _atomic_json(plan_path, plan)
    expected_plan = {
        "schema": PLAN_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(prereg_path),
        "preregistration_sha256": _sha256(prereg_path),
        "source_l2m_result_sha256": prereg["sha256_bindings"]["source_l2m_result"],
        "work_log_path": _relative(work_log),
        "online_wine": False,
        "fits_model": False,
        "independent_confirmation": False,
    }
    if plan != expected_plan:
        raise ValueError("L2n immutable plan differs")

    source = _object(_repository_path(paths["source_l2m_result"]))
    fit_artifact = _object(_repository_path(paths["source_l2m_fit"]))
    fit = fit_artifact["fit"]
    evidence = _evidence_by_episode(prereg)
    settings = prereg["diagnosis"]
    workers = int(settings["dataset_workers"])
    _work_event(work_log, "read-only-intention-boundary-load-started")
    train = load_action_intention_diagnostic_dataset(
        _run_dirs(source["train_inventory"], evidence),
        exposure_roots=int(settings["exposure_roots"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=workers,
        include_alternative_features=False,
    )
    validation = load_action_intention_diagnostic_dataset(
        _run_dirs(source["validation_inventory"], evidence),
        exposure_roots=int(settings["exposure_roots"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=workers,
        include_alternative_features=True,
    )
    _check_inventory(train.inventory, source["train_inventory"])
    _check_inventory(validation.inventory, source["validation_inventory"])
    diagnosis = {
        "schema": DIAGNOSIS_SCHEMA,
        "train": diagnose_action_intention_split(
            fit,
            train,
            bootstrap_samples=int(settings["bootstrap_samples"]),
            bootstrap_seed=int(settings["train_bootstrap_seed"]),
        ),
        "validation": diagnose_action_intention_split(
            fit,
            validation,
            bootstrap_samples=int(settings["bootstrap_samples"]),
            bootstrap_seed=int(settings["validation_bootstrap_seed"]),
            randomization_samples=int(settings["assignment_randomization_samples"]),
            randomization_seed=int(settings["assignment_randomization_seed"]),
        ),
    }
    reproduction = _source_reproduction(diagnosis, source, fit)
    tolerance = float(settings["source_reproduction_tolerance"])
    reproduced = float(reproduction["maximum_absolute_error"]) <= tolerance
    decision = (
        "descriptive-l2n-complete-no-promotion"
        if reproduced
        else "stop-source-l2m-reproduction-failed"
    )
    result = {
        "schema": RESULT_SCHEMA,
        "diagnosis_schema": DIAGNOSIS_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(prereg_path),
        "preregistration_sha256": _sha256(prereg_path),
        "plan_path": _relative(plan_path),
        "plan_sha256": _sha256(plan_path),
        "source_l2m_result_sha256": prereg["sha256_bindings"]["source_l2m_result"],
        "source_l2m_fit_sha256": prereg["sha256_bindings"]["source_l2m_fit"],
        "source_reproduction": reproduction,
        "diagnosis": diagnosis,
        "decision": decision,
        "online_wine": None,
        "fits_model": False,
        "independent_confirmation": False,
        "complete": True,
    }
    _atomic_json(result_path, result)
    _work_event(
        work_log,
        "intention-boundary-diagnosis-completed",
        result_path=_relative(result_path),
        result_sha256=_sha256(result_path),
        decision=decision,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=REPOSITORY / "experiments/l2n-intention-boundary-diagnosis-v1.json",
    )
    return parser.parse_args()


def main() -> int:
    result = run(parse_args().preregistration)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
