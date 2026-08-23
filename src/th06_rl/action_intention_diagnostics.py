"""Read-only support, lifecycle, and loss diagnosis for frozen L2m.

Alternative actions are projected only through the portable current-root
feature function.  No successor, outcome, reward, or online policy is created.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import multiprocessing
from pathlib import Path
from typing import Iterable

import numpy as np

from .actions import ACTION_NAMES
from .action_intention_dataset import (
    DATASET_SCHEMA,
    action_exposure_target_rows,
)
from .action_intention_hazard import (
    FIT_SCHEMA,
    intention_hazard_predictions,
)
from .episode_dataset import iter_episode_transitions
from .factual_hazard_model import _raw_predictions
from .factual_probe_diagnostics import (
    STATE_ONLY_FEATURE_INDICES,
    STATE_ONLY_FEATURE_NAMES,
)
from .factual_probes import (
    PROBE_FEATURE_NAMES,
    _binary_metrics,
    _episode_bootstrap_brier_delta,
    action_conditioned_probe_features,
)


DIAGNOSTIC_DATASET_SCHEMA = "th06-rl-h12-intention-boundary-dataset-v1"
DIAGNOSIS_SCHEMA = "th06-rl-l2n-intention-boundary-diagnosis-v1"
_ACTION_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}


@dataclass(frozen=True)
class ActionIntentionDiagnosticDataset:
    schema: str
    source_dataset_schema: str
    exposure_roots: int
    episode_ids: tuple[str, ...]
    inventory: tuple[dict[str, object], ...]
    episode_indices: np.ndarray
    group_ids: np.ndarray
    start_sequences: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    intended_actions: tuple[str, ...]
    assignment_probabilities: np.ndarray
    admissible_masks: np.ndarray
    alternative_features: np.ndarray | None
    any_overrides: np.ndarray
    control_dead_ends: np.ndarray
    hit_offsets: np.ndarray
    first_override_offsets: np.ndarray
    first_control_dead_end_offsets: np.ndarray
    first_nonintended_execution_offsets: np.ndarray
    observed_lengths: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.features.shape[0])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_offset(values: list[bool]) -> int:
    return next((index for index, value in enumerate(values) if value), -1)


def _load_episode(
    task: tuple[Path, int, int, bool],
) -> tuple[str, dict[str, object], list[tuple[object, ...]]]:
    run_dir, episode_index, exposure_roots, include_alternatives = task
    targets = action_exposure_target_rows(run_dir, exposure_roots=exposure_roots)
    accepted = [row for row in targets if row.label is not None]
    if not accepted:
        raise ValueError("diagnostic episode contains no accepted intention rows")
    episode_id = accepted[0].episode_id
    if any(row.episode_id != episode_id for row in accepted):
        raise ValueError("diagnostic run contains multiple episode identities")

    needed = {
        row.start_sequence + offset
        for row in accepted
        for offset in range(exposure_roots)
    }
    transitions: dict[int, tuple[str | None, bool, str | None]] = {}
    for transition in iter_episode_transitions(run_dir):
        if transition.sequence not in needed:
            continue
        exposure = transition.action_exposure
        transitions[transition.sequence] = (
            transition.executed_action,
            bool(transition.outcome.get("control_dead_end")),
            None if exposure is None else exposure.override_reason,
        )

    rows: list[tuple[object, ...]] = []
    for row in accepted:
        admissible = tuple(
            action for action in ACTION_NAMES
            if action in row.observation.locally_admissible_actions
        )
        if (
            not admissible
            or row.intended_action not in admissible
            or not math.isclose(
                row.assignment_probability,
                1.0 / len(admissible),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("diagnostic assignment support differs from L2m")
        admissible_mask = np.asarray(
            [action in admissible for action in ACTION_NAMES], dtype=np.bool_
        )
        alternatives = None
        if include_alternatives:
            alternatives = np.full(
                (len(ACTION_NAMES), len(PROBE_FEATURE_NAMES)),
                np.nan,
                dtype=np.float64,
            )
            for action in admissible:
                alternatives[_ACTION_INDEX[action]] = action_conditioned_probe_features(
                    row.observation,
                    action,
                )
        features = np.asarray(
            action_conditioned_probe_features(
                row.observation,
                row.intended_action,
            ),
            dtype=np.float64,
        )
        if alternatives is not None and not np.array_equal(
            alternatives[_ACTION_INDEX[row.intended_action]], features
        ):
            raise ValueError("assigned diagnostic features differ")

        observed_length = (
            exposure_roots if row.hit_offset is None else row.hit_offset + 1
        )
        window = [
            transitions.get(row.start_sequence + offset)
            for offset in range(observed_length)
        ]
        if any(item is None for item in window):
            raise ValueError("accepted diagnostic row lacks a factual transition")
        complete = [item for item in window if item is not None]
        dead_ends = [bool(item[1]) for item in complete]
        overrides = [item[2] is not None for item in complete]
        nonintended = [item[0] != row.intended_action for item in complete]
        first_dead_end = _first_offset(dead_ends)
        first_override = _first_offset(overrides)
        first_nonintended = _first_offset(nonintended)
        if (
            (first_dead_end >= 0) != row.control_dead_end_before_outcome
            or (first_override >= 0) != row.any_override
            or first_nonintended == 0
        ):
            raise ValueError("diagnostic lifecycle differs from accepted L2m row")
        rows.append((
            episode_index,
            row.group_id,
            row.start_sequence,
            features,
            bool(row.label),
            row.intended_action,
            row.assignment_probability,
            admissible_mask,
            alternatives,
            row.any_override,
            row.control_dead_end_before_outcome,
            -1 if row.hit_offset is None else row.hit_offset,
            first_override,
            first_dead_end,
            first_nonintended,
            observed_length,
        ))
    positives = sum(bool(row[4]) for row in rows)
    return (
        episode_id,
        {
            "episode_id": episode_id,
            "run_sha256": _sha256(run_dir / "run.json"),
            "manifest_sha256": _sha256(run_dir / "manifest.json"),
            "group_starts": len(targets),
            "accepted_rows": len(rows),
            "positives": positives,
            "negatives": len(rows) - positives,
        },
        rows,
    )


def load_action_intention_diagnostic_dataset(
    run_dirs: Iterable[Path],
    *,
    exposure_roots: int,
    max_rows: int,
    workers: int,
    include_alternative_features: bool,
) -> ActionIntentionDiagnosticDataset:
    """Load immutable accepted rows plus diagnostic-only boundary metadata."""
    paths = tuple(Path(path).resolve() for path in run_dirs)
    if (
        not paths
        or exposure_roots != 12
        or max_rows <= 0
        or workers <= 0
        or workers > len(paths)
    ):
        raise ValueError("intention diagnostic dataset settings are invalid")
    tasks = tuple(
        (path, episode_index, exposure_roots, include_alternative_features)
        for episode_index, path in enumerate(paths)
    )
    if workers == 1:
        episodes = [_load_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            episodes = list(executor.map(_load_episode, tasks))
    episode_ids = tuple(episode[0] for episode in episodes)
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("duplicate intention diagnostic episode identity")
    rows = [row for episode in episodes for row in episode[2]]
    if len(rows) > max_rows:
        raise ValueError("intention diagnostic dataset exceeds row limit")
    features = np.asarray([row[3] for row in rows], dtype=np.float64)
    alternatives = None
    if include_alternative_features:
        alternatives = np.asarray([row[8] for row in rows], dtype=np.float64)
    admissible_masks = np.asarray([row[7] for row in rows], dtype=np.bool_)
    if (
        features.shape != (len(rows), len(PROBE_FEATURE_NAMES))
        or admissible_masks.shape != (len(rows), len(ACTION_NAMES))
        or not np.all(np.isfinite(features))
        or (alternatives is not None and alternatives.shape != (
            len(rows), len(ACTION_NAMES), len(PROBE_FEATURE_NAMES)
        ))
    ):
        raise ValueError("intention diagnostic matrix is malformed")
    if alternatives is not None:
        finite = np.all(np.isfinite(alternatives), axis=2)
        if not np.array_equal(finite, admissible_masks):
            raise ValueError("alternative features differ from admissible masks")
    labels = np.asarray([row[4] for row in rows], dtype=np.bool_)
    if not np.any(labels) or np.all(labels):
        raise ValueError("intention diagnostic target is single-class")
    return ActionIntentionDiagnosticDataset(
        DIAGNOSTIC_DATASET_SCHEMA,
        DATASET_SCHEMA,
        exposure_roots,
        episode_ids,
        tuple(episode[1] for episode in episodes),
        np.asarray([row[0] for row in rows], dtype=np.int64),
        np.asarray([row[1] for row in rows], dtype=np.int64),
        np.asarray([row[2] for row in rows], dtype=np.int64),
        features,
        labels,
        tuple(str(row[5]) for row in rows),
        np.asarray([row[6] for row in rows], dtype=np.float64),
        admissible_masks,
        alternatives,
        np.asarray([row[9] for row in rows], dtype=np.bool_),
        np.asarray([row[10] for row in rows], dtype=np.bool_),
        np.asarray([row[11] for row in rows], dtype=np.int16),
        np.asarray([row[12] for row in rows], dtype=np.int16),
        np.asarray([row[13] for row in rows], dtype=np.int16),
        np.asarray([row[14] for row in rows], dtype=np.int16),
        np.asarray([row[15] for row in rows], dtype=np.int16),
    )


def _prediction_surfaces(
    fit: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    full, _bounds = intention_hazard_predictions(
        fit, dataset.features, model_name="full_group_start_action"
    )
    state, _bounds = intention_hazard_predictions(
        fit, dataset.features, model_name="state_only"
    )
    full_raw = _raw_predictions(
        fit["models"]["full_group_start_action"],
        dataset.features,
        expected_feature_names=PROBE_FEATURE_NAMES,
    )
    state_raw = _raw_predictions(
        fit["models"]["state_only"],
        dataset.features[:, STATE_ONLY_FEATURE_INDICES],
        expected_feature_names=STATE_ONLY_FEATURE_NAMES,
    )
    return full, state, full_raw, state_raw


def _stratum(
    mask: np.ndarray,
    *,
    dataset: ActionIntentionDiagnosticDataset,
    full: np.ndarray,
    state: np.ndarray,
    full_raw: np.ndarray,
    state_raw: np.ndarray,
) -> dict[str, object]:
    rows = int(np.sum(mask))
    if rows == 0:
        return {"rows": 0, "positives": 0, "episode_count": 0}
    labels = dataset.labels[mask].astype(np.float64)
    full_loss = (full[mask] - labels) ** 2
    state_loss = (state[mask] - labels) ** 2
    full_raw_loss = (full_raw[mask] - labels) ** 2
    state_raw_loss = (state_raw[mask] - labels) ** 2
    return {
        "rows": rows,
        "positives": int(np.sum(dataset.labels[mask])),
        "episode_count": len(set(int(value) for value in dataset.episode_indices[mask])),
        "full_brier": float(np.mean(full_loss)),
        "state_only_brier": float(np.mean(state_loss)),
        "full_minus_state_only_brier": float(np.mean(full_loss - state_loss)),
        "raw_full_minus_state_only_brier": float(
            np.mean(full_raw_loss - state_raw_loss)
        ),
        "clipping_shift_in_full_minus_state_only_brier": float(
            np.mean(full_loss - state_loss) - np.mean(full_raw_loss - state_raw_loss)
        ),
        "mean_full_prediction": float(np.mean(full[mask])),
        "mean_state_only_prediction": float(np.mean(state[mask])),
        "full_clipped_rows": int(np.sum(full[mask] != full_raw[mask])),
        "state_only_clipped_rows": int(np.sum(state[mask] != state_raw[mask])),
    }


def _grouped_strata(
    values: Iterable[object],
    *,
    dataset: ActionIntentionDiagnosticDataset,
    full: np.ndarray,
    state: np.ndarray,
    full_raw: np.ndarray,
    state_raw: np.ndarray,
) -> dict[str, object]:
    materialized = np.asarray(list(values), dtype=object)
    return {
        str(value): _stratum(
            materialized == value,
            dataset=dataset,
            full=full,
            state=state,
            full_raw=full_raw,
            state_raw=state_raw,
        )
        for value in sorted(set(materialized.tolist()), key=str)
    }


def _exact_support(dataset: ActionIntentionDiagnosticDataset) -> list[dict[str, object]]:
    actions = np.asarray(dataset.intended_actions, dtype=object)
    keys = tuple(
        "|".join(
            action for action, admitted in zip(ACTION_NAMES, mask, strict=True)
            if admitted
        )
        for mask in dataset.admissible_masks
    )
    rows = []
    for key in sorted(set(keys)):
        mask = np.asarray([value == key for value in keys], dtype=np.bool_)
        rows.append({
            "admissible_actions": key.split("|"),
            "set_size": len(key.split("|")),
            "assignment_probability": 1.0 / len(key.split("|")),
            "rows": int(np.sum(mask)),
            "positives": int(np.sum(dataset.labels[mask])),
            "episode_count": len(set(
                int(value) for value in dataset.episode_indices[mask]
            )),
            "assignment_counts": dict(sorted(Counter(actions[mask]).items())),
            "positive_actions": dict(sorted(Counter(actions[mask & dataset.labels]).items())),
        })
    return rows


def _summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def _assignment_randomization(
    fit: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    if dataset.alternative_features is None or samples <= 0:
        raise ValueError("assignment randomization requires alternative features")
    valid = dataset.admissible_masks
    flat = dataset.alternative_features[valid]
    raw = _raw_predictions(
        fit["models"]["full_group_start_action"],
        flat,
        expected_feature_names=PROBE_FEATURE_NAMES,
    )
    probabilities = np.full(valid.shape, np.nan, dtype=np.float64)
    probabilities[valid] = np.clip(raw, 0.0, 1.0)
    assigned = np.asarray(
        [_ACTION_INDEX[action] for action in dataset.intended_actions],
        dtype=np.int64,
    )
    row_index = np.arange(dataset.rows)
    actual = probabilities[row_index, assigned]
    frozen_full, frozen_state, _full_raw, _state_raw = _prediction_surfaces(
        fit, dataset
    )
    reproduction_error = float(np.max(np.abs(actual - frozen_full)))
    if reproduction_error > 1e-12:
        raise ValueError("alternative-action surface does not reproduce L2m")

    counts = np.sum(valid, axis=1).astype(np.int64)
    options = np.full(valid.shape, -1, dtype=np.int16)
    for index, mask in enumerate(valid):
        selected = np.flatnonzero(mask)
        options[index, : selected.size] = selected
    labels = dataset.labels.astype(np.float64)
    state_loss = (frozen_state - labels) ** 2
    actual_row_delta = (actual - labels) ** 2 - state_loss
    multi = counts > 1
    random = np.random.default_rng(seed)
    null_all = np.empty(samples, dtype=np.float64)
    null_multi = np.empty(samples, dtype=np.float64)
    episode_count = len(dataset.episode_ids)
    null_episode = np.empty((samples, episode_count), dtype=np.float64)
    for sample in range(samples):
        positions = np.floor(random.random(dataset.rows) * counts).astype(np.int64)
        choices = options[row_index, positions]
        candidate = probabilities[row_index, choices]
        delta = (candidate - labels) ** 2 - state_loss
        null_all[sample] = float(np.mean(delta))
        null_multi[sample] = float(np.mean(delta[multi]))
        for episode in range(episode_count):
            members = dataset.episode_indices == episode
            null_episode[sample, episode] = float(np.mean(delta[members]))

    def result(observed: float, null: np.ndarray) -> dict[str, object]:
        return {
            "observed_full_minus_state_only_brier": observed,
            "null_mean": float(np.mean(null)),
            "null_lower_95": float(np.quantile(null, 0.025)),
            "null_median": float(np.quantile(null, 0.5)),
            "null_upper_95": float(np.quantile(null, 0.975)),
            "lower_tail_randomization_p": float(
                (1 + np.sum(null <= observed)) / (samples + 1)
            ),
        }

    masked = np.where(valid, probabilities, np.nan)
    ranges = np.nanmax(masked, axis=1) - np.nanmin(masked, axis=1)
    means = np.nanmean(masked, axis=1)
    chosen_minus_mean = actual - means
    per_episode = []
    for episode, episode_id in enumerate(dataset.episode_ids):
        members = dataset.episode_indices == episode
        per_episode.append({
            "episode_id": episode_id,
            **result(float(np.mean(actual_row_delta[members])), null_episode[:, episode]),
        })
    return {
        "samples": samples,
        "seed": seed,
        "assignment": "uniform-over-recorded-current-root-admissible-set",
        "current_root_features_only": True,
        "counterfactual_successors": False,
        "assigned_surface_reproduction_error": reproduction_error,
        "all_rows": result(float(np.mean(actual_row_delta)), null_all),
        "multi_action_rows": result(
            float(np.mean(actual_row_delta[multi])), null_multi
        ),
        "per_episode": per_episode,
        "admissible_action_prediction_range": {
            "all_rows": _summary(ranges),
            "positives": _summary(ranges[dataset.labels]),
            "negatives": _summary(ranges[~dataset.labels]),
        },
        "chosen_minus_admissible_mean_prediction": {
            "all_rows": _summary(chosen_minus_mean),
            "positives": _summary(chosen_minus_mean[dataset.labels]),
            "negatives": _summary(chosen_minus_mean[~dataset.labels]),
        },
    }


def diagnose_action_intention_split(
    fit: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    randomization_samples: int = 0,
    randomization_seed: int = 0,
) -> dict[str, object]:
    """Decompose one immutable complete-episode split without fitting."""
    if (
        fit.get("schema") != FIT_SCHEMA
        or dataset.schema != DIAGNOSTIC_DATASET_SCHEMA
        or dataset.source_dataset_schema != DATASET_SCHEMA
        or dataset.exposure_roots != 12
    ):
        raise ValueError("intention boundary diagnosis identity changed")
    full, state, full_raw, state_raw = _prediction_surfaces(fit, dataset)
    all_rows = np.ones(dataset.rows, dtype=np.bool_)
    set_sizes = np.sum(dataset.admissible_masks, axis=1).astype(np.int64)
    multi = set_sizes > 1
    labels = dataset.labels.astype(np.float64)
    bootstrap = {
        "all_rows": _episode_bootstrap_brier_delta(
            full,
            state,
            dataset.labels,
            dataset.episode_indices,
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
    }
    if all(np.any(multi & (dataset.episode_indices == episode)) for episode in range(
        len(dataset.episode_ids)
    )):
        bootstrap["multi_action_rows"] = _episode_bootstrap_brier_delta(
            full[multi],
            state[multi],
            dataset.labels[multi],
            dataset.episode_indices[multi],
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed + 1,
        )
    hit_lag = np.where(
        dataset.hit_offsets >= 0,
        dataset.hit_offsets - dataset.first_control_dead_end_offsets,
        -1,
    )
    action_end_before_outcome = (
        (dataset.first_nonintended_execution_offsets >= 0)
        & (dataset.first_nonintended_execution_offsets < dataset.observed_lengths)
    )
    clipping = {
        "full_under_zero": int(np.sum(full_raw < 0.0)),
        "full_over_one": int(np.sum(full_raw > 1.0)),
        "state_only_under_zero": int(np.sum(state_raw < 0.0)),
        "state_only_over_one": int(np.sum(state_raw > 1.0)),
        "full_under_zero_positive_rows": int(np.sum((full_raw < 0.0) & dataset.labels)),
        "full_under_zero_negative_rows": int(np.sum((full_raw < 0.0) & ~dataset.labels)),
    }
    result: dict[str, object] = {
        "schema": DIAGNOSIS_SCHEMA,
        "rows": dataset.rows,
        "episodes": len(dataset.episode_ids),
        "positives": int(np.sum(dataset.labels)),
        "overall": _stratum(
            all_rows,
            dataset=dataset,
            full=full,
            state=state,
            full_raw=full_raw,
            state_raw=state_raw,
        ),
        "metrics": {
            "full_group_start_action": _binary_metrics(full, dataset.labels),
            "state_only": _binary_metrics(state, dataset.labels),
        },
        "whole_episode_bootstrap": bootstrap,
        "support": {
            "singleton": _stratum(
                ~multi,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "multi_action": _stratum(
                multi,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_set_size": _grouped_strata(
                set_sizes,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "exact_admissible_sets": _exact_support(dataset),
        },
        "lifecycle": {
            "action_ended_before_outcome": _stratum(
                action_end_before_outcome,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "action_retained_through_outcome": _stratum(
                ~action_end_before_outcome,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_hit_offset": _grouped_strata(
                dataset.hit_offsets,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_first_control_dead_end_offset": _grouped_strata(
                dataset.first_control_dead_end_offsets,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_first_override_offset": _grouped_strata(
                dataset.first_override_offsets,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_first_nonintended_execution_offset": _grouped_strata(
                dataset.first_nonintended_execution_offsets,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_dead_end_to_hit_lag": _grouped_strata(
                hit_lag,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
        },
        "loss": {
            "by_episode": _grouped_strata(
                dataset.episode_indices,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_label": _grouped_strata(
                dataset.labels,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "by_action": _grouped_strata(
                dataset.intended_actions,
                dataset=dataset,
                full=full,
                state=state,
                full_raw=full_raw,
                state_raw=state_raw,
            ),
            "clipping": clipping,
            "clipped_full_minus_state_only_brier": float(np.mean(
                (full - labels) ** 2 - (state - labels) ** 2
            )),
            "raw_full_minus_state_only_brier": float(np.mean(
                (full_raw - labels) ** 2 - (state_raw - labels) ** 2
            )),
        },
    }
    result["assignment_randomization"] = (
        None
        if randomization_samples == 0
        else _assignment_randomization(
            fit,
            dataset,
            samples=randomization_samples,
            seed=randomization_seed,
        )
    )
    return result
