#!/usr/bin/env python3
"""Run the finite L2o bounded action-centered development family."""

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
from th06_rl.action_centered_hazard import (  # noqa: E402
    EVALUATION_SCHEMA,
    FIT_SCHEMA,
    evaluate_bounded_action_hazard_models,
    fit_bounded_action_hazard_models,
)
from th06_rl.action_intention_diagnostics import (  # noqa: E402
    load_action_intention_diagnostic_dataset,
)


PREREG_SCHEMA = "th06-rl-l2o-bounded-action-centered-prereg-v1"
PLAN_SCHEMA = "th06-rl-l2o-bounded-action-centered-plan-v1"
CANDIDATE_SCHEMA = "th06-rl-l2o-bounded-action-centered-candidate-v1"
RESULT_SCHEMA = "th06-rl-l2o-bounded-action-centered-result-v1"


def load_prereg(path: Path) -> dict[str, Any]:
    prereg = _object(path.resolve())
    if prereg.get("schema") != PREREG_SCHEMA:
        raise ValueError("L2o preregistration schema mismatch")
    for key in (
        "data",
        "candidate_family",
        "fit",
        "evaluation",
        "gate",
        "paths",
        "sha256_bindings",
    ):
        if not isinstance(prereg.get(key), dict):
            raise ValueError(f"L2o preregistration lacks {key}")
    if prereg["data"] != {
        "source_experiment_id": "l2m-stage4-intention-hazard-v1",
        "source_diagnosis_id": "l2n-intention-boundary-diagnosis-v1",
        "reuse_without_mutation": True,
        "reuses_previously_evaluated_validation_as_development": True,
        "independent_confirmation": False,
        "split_unit": "complete-physical-episode",
        "train_episode_count": 12,
        "development_episode_count": 6,
    }:
        raise ValueError("L2o data scope changed")
    expected_fit = {
        "target": "physical-hit-during-randomized-h12-intention-before-next-assignment",
        "models": ["centered", "uncentered", "state_only"],
        "centered_logit": "v(s)+u(s,a)-mean-over-current-admissible-u(s,a')",
        "uncentered_logit": "v(s)+u(s,a)",
        "state_only_logit": "v(s)",
        "output_link": "sigmoid",
        "epochs": 40,
        "batch_size": 4096,
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip_norm": 5.0,
        "threads": 32,
        "torch_version": "2.8.0+cpu",
        "dataset_workers": 8,
        "max_rows_per_split": 100000,
        "shared_initialization": True,
        "shared_minibatch_order": True,
        "validation_early_stopping": False,
    }
    expected_evaluation = {
        "bootstrap_samples": 5000,
        "bootstrap_seed": 20260840,
        "assignment_randomization_samples": 2000,
        "assignment_randomization_seed": 20260841,
        "calibration_bins": 10,
        "use": "reused-unblinded-development-only",
    }
    expected_gate = {
        "minimum_development_episodes_favoring_centered": 4,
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
        raise ValueError("L2o fit, evaluation, or gate changed")
    family = prereg["candidate_family"]
    candidates = family.get("candidates")
    if (
        family.get("finite_before_development") is not True
        or family.get("selection_metric") != "lowest-development-centered-brier-among-joint-gate-passes"
        or not isinstance(candidates, list)
        or len(candidates) != 8
        or len({row.get("id") for row in candidates if isinstance(row, dict)}) != 8
    ):
        raise ValueError("L2o finite candidate family changed")
    expected_candidates = [
        ("linear-log-s30", 0, "bernoulli-log", 20260830),
        ("relu16-log-s30", 16, "bernoulli-log", 20260830),
        ("relu16-log-s31", 16, "bernoulli-log", 20260831),
        ("relu32-log-s30", 32, "bernoulli-log", 20260830),
        ("relu32-log-s31", 32, "bernoulli-log", 20260831),
        ("relu16-brier-s30", 16, "brier", 20260830),
        ("relu32-brier-s30", 32, "brier", 20260830),
        ("relu32-brier-s31", 32, "brier", 20260831),
    ]
    observed_candidates = [
        (
            row.get("id"),
            row.get("hidden_width"),
            row.get("loss_name"),
            row.get("seed"),
        )
        for row in candidates
    ]
    if observed_candidates != expected_candidates:
        raise ValueError("L2o candidate identities changed")
    if prereg.get("online_wine") is not False or prereg.get("fits_model") is not True:
        raise ValueError("L2o may fit offline but may not run Wine")
    paths = prereg["paths"]
    bindings = prereg["sha256_bindings"]
    bound = (
        "source_l2m_preregistration",
        "source_l2m_result",
        "source_l2m_collection_ledger",
        "source_l2l_collection_ledger",
        "source_l2n_result",
        "learner_module",
        "experiment_runner",
    )
    for key in ("artifact_root", "experiment_plan", "experiment_result", "work_log_root", *bound):
        _repository_path(paths[key])
    for key in bound:
        source = _repository_path(paths[key])
        if not source.is_file() or _sha256(source) != bindings.get(key):
            raise ValueError(f"preregistered L2o input differs: {key}")
    l2m = _object(_repository_path(paths["source_l2m_result"]))
    l2n = _object(_repository_path(paths["source_l2n_result"]))
    if (
        l2m.get("complete") is not True
        or l2m.get("collection_admitted") is not True
        or l2m.get("runs_learned_policy") is not False
        or l2n.get("complete") is not True
        or l2n.get("decision") != "descriptive-l2n-complete-no-promotion"
    ):
        raise ValueError("L2o source evidence is incomplete")
    return prereg


def _evidence_by_episode(prereg: dict[str, Any]) -> dict[str, dict[str, object]]:
    paths = prereg["paths"]
    evidence: dict[str, dict[str, object]] = {}
    for key in ("source_l2l_collection_ledger", "source_l2m_collection_ledger"):
        ledger = _object(_repository_path(paths[key]))
        if ledger.get("complete") is not True:
            raise ValueError("L2o source collection ledger is incomplete")
        for row in ledger["episodes"]:
            episode_id = str(row["run_id"])
            if episode_id in evidence:
                raise ValueError("L2o source ledgers duplicate an episode")
            evidence[episode_id] = row
    return evidence


def _run_dirs(
    inventory: list[dict[str, object]],
    evidence: dict[str, dict[str, object]],
) -> list[Path]:
    resolved = []
    for expected in inventory:
        episode_id = str(expected["episode_id"])
        row = evidence.get(episode_id)
        if row is None:
            raise ValueError(f"L2o source episode is absent: {episode_id}")
        if (
            row.get("run_sha256") != expected.get("run_sha256")
            or row.get("manifest_sha256") != expected.get("manifest_sha256")
        ):
            raise ValueError(f"L2o source episode identity differs: {episode_id}")
        resolved.append(_repository_path(row["run_dir"]))
    return resolved


def _check_inventory(
    observed: tuple[dict[str, object], ...],
    expected: list[dict[str, object]],
) -> None:
    keys = ("episode_id", "run_sha256", "manifest_sha256", "accepted_rows", "positives")
    if [
        {key: row.get(key) for key in keys} for row in observed
    ] != [
        {key: row.get(key) for key in keys} for row in expected
    ]:
        raise ValueError("L2o dataset inventory differs from frozen L2m")


def _candidate_summary(candidate: dict[str, object]) -> dict[str, object]:
    evaluation = candidate["evaluation"]
    centered = evaluation["metrics"]["centered"]
    state = evaluation["metrics"]["state_only"]
    uncentered = evaluation["metrics"]["uncentered"]
    return {
        "candidate": candidate["candidate"],
        "artifact_path": candidate["artifact_path"],
        "artifact_sha256": candidate["artifact_sha256"],
        "centered_brier": centered["brier"],
        "state_only_brier": state["brier"],
        "uncentered_brier": uncentered["brier"],
        "centered_minus_state_brier": evaluation["bootstrap"][
            "centered_minus_state_only_brier"
        ],
        "centered_minus_uncentered_brier": evaluation["bootstrap"][
            "centered_minus_uncentered_brier"
        ],
        "episodes_favoring_centered": evaluation[
            "overall_centered_ablation"
        ]["episodes_favoring_full"],
        "assignment_randomization": evaluation["assignment_randomization"][
            "centered"
        ]["all_rows"],
        "calibration": evaluation["calibration"]["centered"],
        "probability_surface": evaluation["probability_surfaces"]["centered"],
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
            raise ValueError("completed L2o result differs")
        return result

    commit = _repository_commit()
    if plan_path.is_file():
        plan = _object(plan_path)
        work_log = _repository_path(plan.get("work_log_path"))
    else:
        if artifact_root.exists() and any(artifact_root.iterdir()):
            raise ValueError("L2o artifact root lacks its immutable plan")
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
            "source_l2n_result_sha256": prereg["sha256_bindings"]["source_l2n_result"],
            "work_log_path": _relative(work_log),
            "online_wine": False,
            "fits_model": True,
            "independent_confirmation": False,
        }
        _atomic_json(plan_path, plan)
    if plan.get("repository_commit") != commit:
        raise ValueError("L2o immutable plan commit differs")

    source = _object(_repository_path(paths["source_l2m_result"]))
    evidence = _evidence_by_episode(prereg)
    fit_settings = prereg["fit"]
    _work_event(work_log, "bounded-action-centered-dataset-load-started")
    train = load_action_intention_diagnostic_dataset(
        _run_dirs(source["train_inventory"], evidence),
        exposure_roots=12,
        max_rows=int(fit_settings["max_rows_per_split"]),
        workers=int(fit_settings["dataset_workers"]),
        include_alternative_features=True,
    )
    development = load_action_intention_diagnostic_dataset(
        _run_dirs(source["validation_inventory"], evidence),
        exposure_roots=12,
        max_rows=int(fit_settings["max_rows_per_split"]),
        workers=min(int(fit_settings["dataset_workers"]), 6),
        include_alternative_features=True,
    )
    _check_inventory(train.inventory, source["train_inventory"])
    _check_inventory(development.inventory, source["validation_inventory"])
    if set(train.episode_ids) & set(development.episode_ids):
        raise ValueError("L2o train/development episode leakage")
    _work_event(
        work_log,
        "bounded-action-centered-dataset-loaded",
        train_rows=train.rows,
        train_positives=int(train.labels.sum()),
        development_rows=development.rows,
        development_positives=int(development.labels.sum()),
    )

    evaluation_settings = prereg["evaluation"]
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
                raise ValueError("L2o candidate checkpoint identity differs")
        else:
            _work_event(
                work_log,
                "bounded-action-centered-fit-started",
                candidate=specification["id"],
            )
            fit = fit_bounded_action_hazard_models(
                train,
                hidden_width=int(specification["hidden_width"]),
                loss_name=str(specification["loss_name"]),
                epochs=int(fit_settings["epochs"]),
                batch_size=int(fit_settings["batch_size"]),
                learning_rate=float(fit_settings["learning_rate"]),
                weight_decay=float(fit_settings["weight_decay"]),
                gradient_clip_norm=float(fit_settings["gradient_clip_norm"]),
                seed=int(specification["seed"]),
                threads=int(fit_settings["threads"]),
                expected_torch_version=str(fit_settings["torch_version"]),
            )
            evaluation = evaluate_bounded_action_hazard_models(
                fit,
                development,
                batch_size=int(fit_settings["batch_size"]),
                bootstrap_samples=int(evaluation_settings["bootstrap_samples"]),
                bootstrap_seed=int(evaluation_settings["bootstrap_seed"]),
                randomization_samples=int(
                    evaluation_settings["assignment_randomization_samples"]
                ),
                randomization_seed=int(
                    evaluation_settings["assignment_randomization_seed"]
                ),
                calibration_bins=int(evaluation_settings["calibration_bins"]),
                minimum_favorable_episodes=int(
                    gate["minimum_development_episodes_favoring_centered"]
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
                "evaluation": evaluation,
            }
            _atomic_json(candidate_path, candidate)
            _work_event(
                work_log,
                "bounded-action-centered-fit-completed",
                candidate=specification["id"],
                artifact_path=_relative(candidate_path),
                artifact_sha256=_sha256(candidate_path),
                development_selected=evaluation["summary"]["development_selected"],
            )
        candidate["artifact_path"] = _relative(candidate_path)
        candidate["artifact_sha256"] = _sha256(candidate_path)
        candidates.append(candidate)

    summaries = [_candidate_summary(candidate) for candidate in candidates]
    joint = [row for row in summaries if row["development_selected"]]
    action_evidence = [
        row for row in summaries
        if all(row["gates"][key] for key in (
            "centered_point_improves_state_only",
            "centered_episode_directions",
            "centered_assignment_alignment",
        ))
    ]
    selected = min(joint, key=lambda row: row["centered_brier"]) if joint else None
    if selected is not None:
        decision = "freeze-centered-candidate-for-fresh-complete-episode-confirmation"
        history_admitted = False
    elif action_evidence:
        decision = "retain-current-observation-action-signal-refine-bounded-probability-fit"
        history_admitted = False
    else:
        decision = "current-observation-centered-family-failed-admit-fixed-history-development"
        history_admitted = True
    result = {
        "schema": RESULT_SCHEMA,
        "experiment_id": prereg["experiment_id"],
        "repository_commit": commit,
        "preregistration_path": _relative(prereg_path),
        "preregistration_sha256": _sha256(prereg_path),
        "plan_path": _relative(plan_path),
        "plan_sha256": _sha256(plan_path),
        "source_l2m_result_sha256": prereg["sha256_bindings"]["source_l2m_result"],
        "source_l2n_result_sha256": prereg["sha256_bindings"]["source_l2n_result"],
        "train_inventory": list(train.inventory),
        "development_inventory": list(development.inventory),
        "candidate_summaries": summaries,
        "joint_gate_pass_count": len(joint),
        "action_evidence_candidate_count": len(action_evidence),
        "selected_candidate": selected,
        "decision": decision,
        "history_development_admitted": history_admitted,
        "fresh_confirmation_required": True,
        "online_wine": None,
        "runs_learned_policy": False,
        "value_learning_admitted": False,
        "complete": True,
    }
    _atomic_json(result_path, result)
    _work_event(
        work_log,
        "bounded-action-centered-development-completed",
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
        default=REPOSITORY / "experiments/l2o-bounded-action-centered-hazard-v1.json",
    )
    return parser.parse_args()


def main() -> int:
    result = run(parse_args().preregistration)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
