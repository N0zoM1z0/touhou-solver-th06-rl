"""Fixed causal portable-root histories for randomized h12 intentions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
from typing import Iterable

import numpy as np

from .action_intention_diagnostics import (
    ActionIntentionDiagnosticDataset,
    load_action_intention_diagnostic_dataset,
)
from .episode_dataset import EpisodeDatasetError, iter_decision_epochs
from .factual_probes import PROBE_FEATURE_NAMES, action_conditioned_probe_features


HISTORY_DATASET_SCHEMA = "th06-rl-h12-intention-portable-history-dataset-v1"


def intention_history_feature_names(history_length: int) -> tuple[str, ...]:
    if history_length <= 0:
        raise ValueError("intention history length must be positive")
    return tuple(
        f"history_minus_{lag}:{name}"
        for lag in range(history_length, 0, -1)
        for name in PROBE_FEATURE_NAMES
    )


@dataclass(frozen=True)
class HistoryActionIntentionDataset:
    schema: str
    history_length: int
    source_all_rows: int
    source_row_indices: np.ndarray
    source: ActionIntentionDiagnosticDataset
    history_features: np.ndarray
    history_elapsed_game_frames: np.ndarray
    inventory: tuple[dict[str, object], ...]

    @property
    def rows(self) -> int:
        return self.source.rows

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return self.source.episode_ids


def _history_prefix(epochs: tuple[object, ...], position: int, length: int):
    if position < length:
        return None
    prefix = epochs[position - length:position]
    current = epochs[position]
    if any(
        not bool(getattr(epoch, "learning_eligible"))
        or getattr(epoch, "published_action") is None
        or int(getattr(epoch, "elapsed_game_frames")) != 1
        or int(getattr(epoch, "hit_cost")) != 0
        or len(getattr(epoch, "transition_sequences")) != 1
        or tuple(getattr(epoch, "executed_actions"))
        != (getattr(epoch, "published_action"),)
        for epoch in prefix
    ):
        return None
    chain = prefix + (current,)
    if any(
        int(getattr(left, "next_sequence"))
        != int(getattr(right, "start_sequence"))
        for left, right in zip(chain, chain[1:])
    ):
        raise EpisodeDatasetError("intention history roots are not consecutive")
    return prefix


def _history_episode(
    task: tuple[Path, int],
) -> tuple[str, dict[int, tuple[tuple[float, ...], ...]]]:
    run_dir, history_length = task
    epochs = tuple(iter_decision_epochs(run_dir))
    if not epochs:
        raise EpisodeDatasetError("intention history episode is empty")
    episode_id = epochs[0].episode_id
    if any(epoch.episode_id != episode_id for epoch in epochs):
        raise EpisodeDatasetError("intention history episode identity changed")
    histories = {}
    for position, epoch in enumerate(epochs):
        prefix = _history_prefix(epochs, position, history_length)
        if prefix is None:
            continue
        histories[int(epoch.start_sequence)] = tuple(
            tuple(action_conditioned_probe_features(
                prior.observation, prior.published_action
            ))
            for prior in prefix
        )
    return episode_id, histories


def _subset_source(
    source: ActionIntentionDiagnosticDataset,
    indices: np.ndarray,
) -> ActionIntentionDiagnosticDataset:
    take = lambda value: value[indices]
    choose = lambda value: tuple(value[int(index)] for index in indices)
    alternatives = (
        None if source.alternative_features is None
        else take(source.alternative_features)
    )
    return ActionIntentionDiagnosticDataset(
        source.schema,
        source.source_dataset_schema,
        source.exposure_roots,
        source.episode_ids,
        source.inventory,
        take(source.episode_indices),
        take(source.group_ids),
        take(source.start_sequences),
        take(source.features),
        take(source.labels),
        choose(source.intended_actions),
        take(source.assignment_probabilities),
        take(source.admissible_masks),
        alternatives,
        take(source.any_overrides),
        take(source.control_dead_ends),
        take(source.hit_offsets),
        take(source.first_override_offsets),
        take(source.first_control_dead_end_offsets),
        take(source.first_nonintended_execution_offsets),
        take(source.observed_lengths),
    )


def load_history_action_intention_dataset(
    run_dirs: Iterable[Path],
    *,
    exposure_roots: int,
    history_length: int,
    max_rows: int,
    workers: int,
) -> HistoryActionIntentionDataset:
    """Attach one full unpadded pre-assignment history to accepted h12 rows."""
    paths = tuple(Path(path).resolve() for path in run_dirs)
    if (
        not paths
        or exposure_roots != 12
        or history_length <= 0
        or max_rows <= 0
        or workers <= 0
        or workers > len(paths)
    ):
        raise ValueError("intention history dataset settings are invalid")
    source = load_action_intention_diagnostic_dataset(
        paths,
        exposure_roots=exposure_roots,
        max_rows=max_rows,
        workers=workers,
        include_alternative_features=True,
    )
    tasks = tuple((path, history_length) for path in paths)
    if workers == 1:
        episode_histories = [_history_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            episode_histories = list(executor.map(_history_episode, tasks))
    if tuple(row[0] for row in episode_histories) != source.episode_ids:
        raise ValueError("intention history episode order differs from source")
    histories = []
    selected = []
    by_episode = []
    for episode_index, (episode_id, mapping) in enumerate(episode_histories):
        members = np.flatnonzero(source.episode_indices == episode_index)
        ready = 0
        positives = 0
        for index in members:
            history = mapping.get(int(source.start_sequences[index]))
            if history is None:
                continue
            if len(history) != history_length:
                raise ValueError("intention history prefix length changed")
            selected.append(int(index))
            histories.append(history)
            ready += 1
            positives += int(source.labels[index])
        by_episode.append({
            **source.inventory[episode_index],
            "source_accepted_rows": int(len(members)),
            "history_ready_rows": ready,
            "history_ready_positives": positives,
            "history_ready_negatives": ready - positives,
        })
        if not ready:
            raise ValueError(f"episode {episode_id} has no history-ready intention")
    indices = np.asarray(selected, dtype=np.int64)
    history_array = np.asarray(histories, dtype=np.float64)
    subset = _subset_source(source, indices)
    if (
        history_array.shape != (
            subset.rows, history_length, len(PROBE_FEATURE_NAMES)
        )
        or subset.rows > max_rows
        or not np.all(np.isfinite(history_array))
        or set(int(value) for value in subset.episode_indices)
        != set(range(len(subset.episode_ids)))
        or not np.any(subset.labels)
        or np.all(subset.labels)
    ):
        raise ValueError("intention history tensor is malformed")
    return HistoryActionIntentionDataset(
        HISTORY_DATASET_SCHEMA,
        history_length,
        source.rows,
        indices,
        subset,
        history_array,
        np.full(subset.rows, history_length, dtype=np.int16),
        tuple(by_episode),
    )
