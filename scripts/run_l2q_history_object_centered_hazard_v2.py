#!/usr/bin/env python3
"""Run the finite L2q history/object centered hazard development family."""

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
from th06_rl.action_centered_object_hazard import (  # noqa: E402
    EVALUATION_SCHEMA,
    FIT_SCHEMA,
    evaluate_history_object_hazard_models,
    fit_history_object_hazard_models,
)
from th06_rl.action_intention_objects import (  # noqa: E402
    load_object_history_action_intention_dataset,
)


PREREG_SCHEMA = "th06-rl-l2q-history-object-centered-prereg-v2"
PLAN_SCHEMA = "th06-rl-l2q-history-object-centered-plan-v2"
CANDIDATE_SCHEMA = "th06-rl-l2q-history-object-centered-candidate-v2"
RESULT_SCHEMA = "th06-rl-l2q-history-object-centered-result-v2"


def load_prereg(path: Path) -> dict[str, Any]:
    prereg = _object(path.resolve())
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ValueError("L2q preregistration schema mismatch")
    for key in (
        "data", "candidate_family", "fit", "evaluation", "gate", "paths",
        "sha256_bindings",
    ):
        if not isinstance(prereg.get(key), dict):
            raise ValueError(f"L2q preregistration lacks {key}")
    if prereg["data"] != {
        "source_experiment_id": "l2m-stage4-intention-hazard-v1",
        "admission_experiment_id": "l2p-fixed-history-centered-hazard-v1",
        "reuse_without_mutation": True,
        "reuses_previously_evaluated_validation_as_development": True,
        "independent_confirmation": False,
        "split_unit": "complete-physical-episode",
        "train_episode_count": 12,
        "development_episode_count": 6,
    }:
        raise ValueError("L2q data scope changed")
    expected_fit = {
        "target": "physical-hit-during-randomized-h12-intention-before-next-assignment",
        "history_length_decision_roots": 16,
        "history_encoder": "gru",
        "history_hidden_width": 16,
        "object_token_contract": "observed-hazard-kinematics-v1",
        "object_projection_horizon": 4,
        "object_token_cap": 72,
        "object_pooling": "shared-relu-mlp-mean-max-log-count",
        "head_hidden_width": 32,
        "models": [
            "history_object_centered", "history_scalar_centered",
            "history_object_state_only", "current_object_centered",
            "history_object_uncentered",
        ],
        "training_proper_score": "mean-unweighted-bernoulli-log-score-with-logits",
        "output_link": "sigmoid",
        "epochs": 40,
        "batch_size": 2048,
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 5.0,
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
        "bootstrap_seed": 20260880,
        "assignment_randomization_samples": 2000,
        "assignment_randomization_seed": 20260881,
        "calibration_bins": 10,
        "use": "reused-unblinded-development-only",
    }
    expected_gate = {
        "minimum_development_episodes_favoring_object_or_action": 4,
        "maximum_development_assignment_randomization_p": 0.1,
        "maximum_calibration_in_the_large_absolute": 0.005,
        "maximum_expected_calibration_error": 0.01,
        "maximum_saturated_fraction": 0.001,
        "fresh_complete_episode_confirmation_required": True,
        "online_wine_admitted": False,
        "value_learning_admitted": False,
    }
    if (
        prereg["fit"] != expected_fit
        or prereg["evaluation"] != expected_evaluation
        or prereg["gate"] != expected_gate
    ):
        raise ValueError("L2q fit, evaluation, or gate changed")
    family = prereg["candidate_family"]
    candidates = family.get("candidates")
    expected_candidates = [
        ("object16-s70", 16, 20260870),
        ("object32-s70", 32, 20260870),
        ("object32-s71", 32, 20260871),
    ]
    if (
        family.get("finite_before_development") is not True
        or family.get("selection_metric")
        != "lowest-development-history-object-centered-brier-among-joint-gate-passes"
        or not isinstance(candidates, list)
        or [(
            row.get("id"), row.get("object_hidden_width"), row.get("seed")
        ) for row in candidates] != expected_candidates
    ):
        raise ValueError("L2q finite candidate family changed")
    if prereg.get("online_wine") is not False or prereg.get("fits_model") is not True:
        raise ValueError("L2q may fit offline but may not run Wine")
    paths = prereg["paths"]
    bindings = prereg["sha256_bindings"]
    bound = (
        "source_l2m_result", "source_l2m_collection_ledger",
        "source_l2l_collection_ledger", "source_l2p_result",
        "history_dataset_module", "primitive_dataset_module",
        "object_intention_dataset_module", "object_hazard_module",
        "experiment_runner",
    )
    for key in (
        "artifact_root", "experiment_plan", "experiment_result", "work_log_root",
        *bound,
    ):
        _repository_path(paths[key])
    for key in bound:
        source = _repository_path(paths[key])
        if not source.is_file() or _sha256(source) != bindings.get(key):
            raise ValueError(f"preregistered L2q input differs: {key}")
    l2m = _object(_repository_path(paths["source_l2m_result"]))
    l2p = _object(_repository_path(paths["source_l2p_result"]))
    if (
        l2m.get("complete") is not True
        or l2m.get("collection_admitted") is not True
        or l2p.get("complete") is not True
        or l2p.get("decision")
        != "fixed-history-centered-family-failed-no-value-learning"
    ):
        raise ValueError("L2q source evidence does not admit object representation")
    return prereg


def _evidence_by_episode(prereg: dict[str, Any]) -> dict[str, dict[str, object]]:
    evidence = {}
    for key in ("source_l2l_collection_ledger", "source_l2m_collection_ledger"):
        ledger = _object(_repository_path(prereg["paths"][key]))
        if ledger.get("complete") is not True:
            raise ValueError("L2q source collection ledger is incomplete")
        for row in ledger["episodes"]:
            episode_id = str(row["run_id"])
            if episode_id in evidence:
                raise ValueError("L2q source ledgers duplicate an episode")
            evidence[episode_id] = row
    return evidence


def _run_dirs(inventory, evidence) -> list[Path]:
    resolved = []
    for expected in inventory:
        episode_id = str(expected["episode_id"])
        row = evidence.get(episode_id)
        if row is None or any(
            row.get(key) != expected.get(key)
            for key in ("run_sha256", "manifest_sha256")
        ):
            raise ValueError(f"L2q source episode differs: {episode_id}")
        resolved.append(_repository_path(row["run_dir"]))
    return resolved


def _check_inventory(observed, expected) -> None:
    keys = ("episode_id", "run_sha256", "manifest_sha256", "accepted_rows", "positives")
    projected = [{key: row.get(key) for key in keys} for row in observed]
    reference = [{key: row.get(key) for key in keys} for row in expected]
    if projected != reference:
        raise ValueError("L2q source inventory differs from frozen L2m")


def _candidate_summary(candidate: dict[str, object]) -> dict[str, object]:
    evaluation = candidate["evaluation"]
    metrics = evaluation["metrics"]
    return {
        "candidate": candidate["candidate"],
        "artifact_path": candidate["artifact_path"],
        "artifact_sha256": candidate["artifact_sha256"],
        "history_object_centered_brier": metrics["history_object_centered"]["brier"],
        "history_scalar_centered_brier": metrics["history_scalar_centered"]["brier"],
        "history_object_state_only_brier": metrics["history_object_state_only"]["brier"],
        "current_object_centered_brier": metrics["current_object_centered"]["brier"],
        "history_object_uncentered_brier": metrics["history_object_uncentered"]["brier"],
        "bootstrap": evaluation["bootstrap"],
        "object_episodes_favoring": evaluation["comparisons"]["object_gain"][
            "episodes_favoring_full"
        ],
        "action_episodes_favoring": evaluation["comparisons"][
            "history_action_gain"
        ]["episodes_favoring_full"],
        "temporal_episodes_favoring": evaluation["comparisons"]["temporal_gain"][
            "episodes_favoring_full"
        ],
        "assignment_randomization": evaluation["assignment_randomization"]["all_rows"],
        "calibration": evaluation["calibration"]["history_object_centered"],
        "probability_surface": evaluation["probability_surfaces"][
            "history_object_centered"
        ],
        "object_inventory": evaluation["object_inventory"],
        "lifecycle": evaluation["lifecycle"],
        "gates": evaluation["gates"],
        "development_selected": evaluation["summary"]["development_selected"],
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
            raise ValueError("completed L2q result differs")
        return result
    commit = _repository_commit()
    if plan_path.is_file():
        plan = _object(plan_path)
        work_log = _repository_path(plan.get("work_log_path"))
    else:
        if artifact_root.exists() and any(artifact_root.iterdir()):
            raise ValueError("L2q artifact root lacks immutable plan")
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        work_log = _repository_path(paths["work_log_root"]) / (
            f"{started}-{prereg['experiment_id']}"
        )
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
            "source_l2p_result_sha256": prereg["sha256_bindings"]["source_l2p_result"],
            "work_log_path": _relative(work_log),
            "online_wine": False,
            "fits_model": True,
            "independent_confirmation": False,
        }
        _atomic_json(plan_path, plan)
    if plan.get("repository_commit") != commit:
        raise ValueError("L2q immutable plan commit differs")

    source = _object(_repository_path(paths["source_l2m_result"]))
    evidence = _evidence_by_episode(prereg)
    settings = prereg["fit"]
    _work_event(work_log, "history-object-centered-dataset-load-started")
    train = load_object_history_action_intention_dataset(
        _run_dirs(source["train_inventory"], evidence),
        exposure_roots=12,
        history_length=int(settings["history_length_decision_roots"]),
        token_cap=int(settings["object_token_cap"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=int(settings["dataset_workers"]),
    )
    development = load_object_history_action_intention_dataset(
        _run_dirs(source["validation_inventory"], evidence),
        exposure_roots=12,
        history_length=int(settings["history_length_decision_roots"]),
        token_cap=int(settings["object_token_cap"]),
        max_rows=int(settings["max_rows_per_split"]),
        workers=min(int(settings["dataset_workers"]), 6),
    )
    _check_inventory(train.source.source.inventory, source["train_inventory"])
    _check_inventory(development.source.source.inventory, source["validation_inventory"])
    if set(train.episode_ids) & set(development.episode_ids):
        raise ValueError("L2q train/development episode leakage")
    if bool(settings["require_zero_token_truncation"]) and (
        int(train.truncated_token_counts.sum())
        or int(development.truncated_token_counts.sum())
    ):
        raise ValueError("L2q observed-object token cap truncated source facts")
    _work_event(
        work_log,
        "history-object-centered-dataset-loaded",
        train_source_rows=train.source_all_rows,
        train_rows=train.rows,
        train_positives=int(train.source.source.labels.sum()),
        train_maximum_observed_tokens=int(train.token_counts.max()),
        development_source_rows=development.source_all_rows,
        development_rows=development.rows,
        development_positives=int(development.source.source.labels.sum()),
        development_maximum_observed_tokens=int(development.token_counts.max()),
    )

    evaluation = prereg["evaluation"]
    gate = prereg["gate"]
    candidates = []
    for specification in prereg["candidate_family"]["candidates"]:
        candidate_path = artifact_root / f"candidate-{specification['id']}.json"
        if candidate_path.is_file():
            candidate = _object(candidate_path)
            if (
                candidate.get("schema") != CANDIDATE_SCHEMA
                or candidate.get("repository_commit") != commit
                or candidate.get("preregistration_sha256") != _sha256(prereg_path)
                or candidate.get("candidate") != specification
            ):
                raise ValueError("L2q candidate checkpoint identity differs")
        else:
            _work_event(
                work_log,
                "history-object-centered-fit-started",
                candidate=specification["id"],
            )
            fit = fit_history_object_hazard_models(
                train,
                history_hidden_width=int(settings["history_hidden_width"]),
                object_hidden_width=int(specification["object_hidden_width"]),
                head_hidden_width=int(settings["head_hidden_width"]),
                epochs=int(settings["epochs"]),
                batch_size=int(settings["batch_size"]),
                learning_rate=float(settings["learning_rate"]),
                weight_decay=float(settings["weight_decay"]),
                gradient_clip_norm=float(settings["gradient_clip_norm"]),
                seed=int(specification["seed"]),
                threads=int(settings["threads"]),
                expected_torch_version=str(settings["torch_version"]),
            )
            if int(fit["architecture"]["parameter_count_per_model"]) > int(
                settings["maximum_parameter_count"]
            ):
                raise ValueError("L2q candidate exceeds bounded parameter count")
            result = evaluate_history_object_hazard_models(
                fit,
                development,
                batch_size=int(settings["batch_size"]),
                bootstrap_samples=int(evaluation["bootstrap_samples"]),
                bootstrap_seed=int(evaluation["bootstrap_seed"]),
                randomization_samples=int(evaluation["assignment_randomization_samples"]),
                randomization_seed=int(evaluation["assignment_randomization_seed"]),
                calibration_bins=int(evaluation["calibration_bins"]),
                minimum_favorable_episodes=int(
                    gate["minimum_development_episodes_favoring_object_or_action"]
                ),
                maximum_randomization_p=float(
                    gate["maximum_development_assignment_randomization_p"]
                ),
                maximum_calibration_in_the_large_absolute=float(
                    gate["maximum_calibration_in_the_large_absolute"]
                ),
                maximum_expected_calibration_error=float(
                    gate["maximum_expected_calibration_error"]
                ),
                maximum_saturated_fraction=float(
                    gate["maximum_saturated_fraction"]
                ),
            )
            candidate = {
                "schema": CANDIDATE_SCHEMA,
                "experiment_id": prereg["experiment_id"],
                "repository_commit": commit,
                "preregistration_sha256": _sha256(prereg_path),
                "candidate": specification,
                "fit_schema": FIT_SCHEMA,
                "evaluation_schema": EVALUATION_SCHEMA,
                "fit": fit,
                "evaluation": result,
            }
            _atomic_json(candidate_path, candidate)
            _work_event(
                work_log,
                "history-object-centered-fit-completed",
                candidate=specification["id"],
                artifact_path=_relative(candidate_path),
                artifact_sha256=_sha256(candidate_path),
                development_selected=result["summary"]["development_selected"],
            )
        candidate["artifact_path"] = _relative(candidate_path)
        candidate["artifact_sha256"] = _sha256(candidate_path)
        candidates.append(candidate)

    summaries = [_candidate_summary(candidate) for candidate in candidates]
    joint = [row for row in summaries if row["development_selected"]]
    selected = min(
        joint, key=lambda row: row["history_object_centered_brier"]
    ) if joint else None
    decision = (
        "freeze-history-object-centered-candidate-for-fresh-confirmation"
        if selected is not None
        else "history-object-centered-family-failed-no-value-learning"
    )
    result = {
        "schema": RESULT_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(prereg_path),
        "preregistration_sha256": _sha256(prereg_path),
        "plan_path": _relative(plan_path),
        "plan_sha256": _sha256(plan_path),
        "source_l2m_result_sha256": prereg["sha256_bindings"]["source_l2m_result"],
        "source_l2p_result_sha256": prereg["sha256_bindings"]["source_l2p_result"],
        "train_inventory": list(train.inventory),
        "development_inventory": list(development.inventory),
        "candidate_summaries": summaries,
        "joint_gate_pass_count": len(joint),
        "selected_candidate": selected,
        "decision": decision,
        "fresh_confirmation_required": True,
        "online_wine": None,
        "runs_learned_policy": False,
        "value_learning_admitted": False,
        "complete": True,
    }
    _atomic_json(result_path, result)
    _work_event(
        work_log,
        "history-object-centered-development-completed",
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
        default=REPOSITORY / "experiments/l2q-history-object-centered-hazard-v2.json",
    )
    return parser.parse_args()


def main() -> int:
    result = run(parse_args().preregistration)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
