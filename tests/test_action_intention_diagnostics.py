from __future__ import annotations

import numpy as np
import xgboost as xgb

from th06_rl.actions import ACTION_NAMES
from th06_rl.action_intention_dataset import ActionIntentionDataset, DATASET_SCHEMA
from th06_rl.action_intention_diagnostics import (
    DIAGNOSTIC_DATASET_SCHEMA,
    DIAGNOSIS_SCHEMA,
    ActionIntentionDiagnosticDataset,
    diagnose_action_intention_split,
)
from th06_rl.action_intention_hazard import fit_action_intention_hazard_models
from th06_rl.factual_probes import PROBE_FEATURE_NAMES


def _datasets() -> tuple[ActionIntentionDataset, ActionIntentionDiagnosticDataset]:
    rows = 36
    episodes = 3
    first, second = ACTION_NAMES[:2]
    assigned = np.arange(rows) % 2
    labels = (np.arange(rows) % 6 == 0)
    alternative = np.full(
        (rows, len(ACTION_NAMES), len(PROBE_FEATURE_NAMES)),
        np.nan,
        dtype=np.float64,
    )
    for row in range(rows):
        state = np.asarray([
            float(row % 9),
            float((row * 3) % 11),
            4.0,
            2.0,
            0.0,
            2.0,
        ])
        for action_index in (0, 1):
            action = np.asarray([
                0.0,
                float(action_index),
                float(row % 5 + action_index),
                float(row % 7 - action_index),
                5.0,
                float(action_index == row % 3),
                float(action_index),
                float(1 - action_index),
                0.0,
            ])
            alternative[row, action_index] = np.concatenate((state, action))
    features = alternative[np.arange(rows), assigned]
    episode_indices = np.repeat(np.arange(episodes), rows // episodes)
    intended = tuple(first if value == 0 else second for value in assigned)
    inventory = tuple({
        "episode_id": f"episode-{index}",
        "run_sha256": str(index) * 64,
        "manifest_sha256": str(index + 1) * 64,
        "accepted_rows": rows // episodes,
        "positives": int(np.sum(labels[episode_indices == index])),
    } for index in range(episodes))
    base = ActionIntentionDataset(
        DATASET_SCHEMA,
        12,
        tuple(f"episode-{index}" for index in range(episodes)),
        inventory,
        episode_indices,
        features,
        labels,
        intended,
        np.full(rows, 0.5),
        labels.copy(),
        labels.copy(),
        tuple(5 if value else None for value in labels),
    )
    masks = np.zeros((rows, len(ACTION_NAMES)), dtype=np.bool_)
    masks[:, :2] = True
    diagnostic = ActionIntentionDiagnosticDataset(
        DIAGNOSTIC_DATASET_SCHEMA,
        DATASET_SCHEMA,
        12,
        base.episode_ids,
        inventory,
        episode_indices,
        np.arange(rows),
        np.arange(rows) * 12,
        features,
        labels,
        intended,
        np.full(rows, 0.5),
        masks,
        alternative,
        labels.copy(),
        labels.copy(),
        np.where(labels, 5, -1).astype(np.int16),
        np.where(labels, 3, -1).astype(np.int16),
        np.where(labels, 3, -1).astype(np.int16),
        np.where(labels, 4, -1).astype(np.int16),
        np.where(labels, 6, 12).astype(np.int16),
    )
    return base, diagnostic


def test_intention_boundary_diagnosis_is_read_only_and_reproduces_assignment() -> None:
    train, diagnostic = _datasets()
    fit = fit_action_intention_hazard_models(
        train,
        boosted_rounds=8,
        maximum_depth=2,
        learning_rate=0.1,
        minimum_child_weight=1.0,
        l2_leaf_regularization=1.0,
        maximum_histogram_bins=32,
        seed=7,
        expected_xgboost_version=xgb.__version__,
    )
    result = diagnose_action_intention_split(
        fit,
        diagnostic,
        bootstrap_samples=50,
        bootstrap_seed=11,
        randomization_samples=100,
        randomization_seed=13,
    )

    assert result["schema"] == DIAGNOSIS_SCHEMA
    assert result["rows"] == diagnostic.rows
    assert result["support"]["singleton"]["rows"] == 0
    assert result["support"]["multi_action"]["rows"] == diagnostic.rows
    assert result["lifecycle"]["by_hit_offset"]["5"]["positives"] == 6
    randomization = result["assignment_randomization"]
    assert randomization["samples"] == 100
    assert randomization["counterfactual_successors"] is False
    assert randomization["assigned_surface_reproduction_error"] == 0.0
    assert 0.0 < randomization["all_rows"]["lower_tail_randomization_p"] <= 1.0
