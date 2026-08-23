"""Bounded observed-primitive sets aligned to history-ready h12 intentions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
from typing import Iterable

import numpy as np

from .action_intention_history import (
    HistoryActionIntentionDataset,
    load_history_action_intention_dataset,
)
from .episode_dataset import EpisodeDatasetError, iter_episode_frames
from .factual_primitive_dataset import (
    TOKEN_FEATURE_NAMES,
    primitive_tokens_from_frame,
)


OBJECT_HISTORY_DATASET_SCHEMA = (
    "th06-rl-h12-intention-history-observed-primitive-dataset-v1"
)


@dataclass(frozen=True)
class ObjectHistoryActionIntentionDataset:
    schema: str
    token_cap: int
    source: HistoryActionIntentionDataset
    primitive_tokens: np.ndarray
    primitive_masks: np.ndarray
    token_counts: np.ndarray
    truncated_token_counts: np.ndarray
    inventory: tuple[dict[str, object], ...]

    @property
    def rows(self) -> int:
        return self.source.rows

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return self.source.episode_ids

    @property
    def history_length(self) -> int:
        return self.source.history_length

    @property
    def source_all_rows(self) -> int:
        return self.source.source_all_rows


def _primitive_episode(
    task: tuple[Path, str, tuple[int, ...], int],
) -> tuple[str, dict[int, tuple[np.ndarray, np.ndarray, int, int]]]:
    run_dir, episode_id, wanted_sequences, token_cap = task
    wanted = set(wanted_sequences)
    if not wanted:
        raise ValueError("object intention episode has no requested roots")
    projected = {}
    for frame in iter_episode_frames(run_dir):
        if frame.sequence not in wanted:
            continue
        if frame.sequence in projected:
            raise EpisodeDatasetError("duplicate object intention root")
        projected[frame.sequence] = primitive_tokens_from_frame(
            frame, token_cap=token_cap
        )
    if set(projected) != wanted:
        raise EpisodeDatasetError("object intention roots do not match requested history")
    return episode_id, projected


def load_object_history_action_intention_dataset(
    run_dirs: Iterable[Path],
    *,
    exposure_roots: int,
    history_length: int,
    token_cap: int,
    max_rows: int,
    workers: int,
) -> ObjectHistoryActionIntentionDataset:
    """Attach exact current-root observed primitives to causal history rows."""
    paths = tuple(Path(path).resolve() for path in run_dirs)
    if not paths or token_cap <= 0 or not 1 <= workers <= len(paths):
        raise ValueError("object intention dataset settings are invalid")
    source = load_history_action_intention_dataset(
        paths,
        exposure_roots=exposure_roots,
        history_length=history_length,
        max_rows=max_rows,
        workers=workers,
    )
    tasks = []
    for episode_index, path in enumerate(paths):
        members = source.source.episode_indices == episode_index
        tasks.append((
            path,
            source.episode_ids[episode_index],
            tuple(int(value) for value in source.source.start_sequences[members]),
            token_cap,
        ))
    if workers == 1:
        projected = [_primitive_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            projected = list(executor.map(_primitive_episode, tasks))
    if tuple(row[0] for row in projected) != source.episode_ids:
        raise ValueError("object intention episode order differs from history")
    tokens = []
    masks = []
    counts = []
    truncated = []
    inventory = []
    for episode_index, (_episode_id, mapping) in enumerate(projected):
        members = np.flatnonzero(source.source.episode_indices == episode_index)
        episode_truncated = 0
        maximum_tokens = 0
        for index in members:
            row = mapping[int(source.source.start_sequences[index])]
            tokens.append(row[0])
            masks.append(row[1])
            counts.append(row[2])
            truncated.append(row[3])
            episode_truncated += int(row[3])
            maximum_tokens = max(maximum_tokens, int(row[2]))
        inventory.append({
            **source.inventory[episode_index],
            "object_rows": int(len(members)),
            "maximum_observed_tokens": maximum_tokens,
            "truncated_tokens": episode_truncated,
        })
    token_array = np.asarray(tokens, dtype=np.float32)
    mask_array = np.asarray(masks, dtype=np.bool_)
    counts_array = np.asarray(counts, dtype=np.int16)
    truncated_array = np.asarray(truncated, dtype=np.int16)
    if (
        token_array.shape != (source.rows, token_cap, len(TOKEN_FEATURE_NAMES))
        or mask_array.shape != token_array.shape[:2]
        or counts_array.shape != (source.rows,)
        or truncated_array.shape != (source.rows,)
        or not np.all(np.isfinite(token_array))
        or np.any(token_array[~mask_array] != 0.0)
        or not np.array_equal(
            np.sum(mask_array, axis=1), np.minimum(counts_array, token_cap)
        )
    ):
        raise ValueError("object intention primitive tensor is malformed")
    return ObjectHistoryActionIntentionDataset(
        OBJECT_HISTORY_DATASET_SCHEMA,
        token_cap,
        source,
        token_array,
        mask_array,
        counts_array,
        truncated_array,
        tuple(inventory),
    )
