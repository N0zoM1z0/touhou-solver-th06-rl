from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from th06_rl.action_centered_history_hazard import (
    evaluate_temporal_action_hazard_models,
    fit_temporal_action_hazard_models,
    temporal_action_hazard_predictions,
)
from th06_rl.action_intention_history import (
    HISTORY_DATASET_SCHEMA,
    HistoryActionIntentionDataset,
)
from th06_rl.core.model import movement_actions
from th06_rl.factual_probes import PROBE_FEATURE_NAMES

from tests.test_action_centered_hazard import _dataset as _current_dataset


_MOVEMENTS = {action.name: action for action in movement_actions()}


def _dataset(name: str) -> HistoryActionIntentionDataset:
    source = _current_dataset(name)
    features = source.features.copy()
    alternatives = source.alternative_features.copy()
    features[:, :6] = np.asarray((192.0, 400.0, 64.0, 4.0, 0.0, 18.0))
    alternatives[:, :, :6] = features[:, None, :6]
    phases = np.where((source.group_ids // 100) % 2 == 0, -1.0, 1.0)
    labels = np.asarray([
        phases[index] * _MOVEMENTS[action].dx > 0.0
        for index, action in enumerate(source.intended_actions)
    ], dtype=np.bool_)
    source = replace(
        source,
        features=features,
        alternative_features=alternatives,
        labels=labels,
    )
    history = np.zeros((source.rows, 4, len(PROBE_FEATURE_NAMES)), dtype=np.float64)
    history[:, -1, 0] = phases
    return HistoryActionIntentionDataset(
        HISTORY_DATASET_SCHEMA,
        4,
        source.rows + 4,
        np.arange(source.rows, dtype=np.int64) + 4,
        source,
        history,
        np.full(source.rows, 4, dtype=np.int16),
        source.inventory,
    )


def test_fixed_history_recovers_action_interaction_missing_from_current_root() -> None:
    train = _dataset("train")
    validation = _dataset("validation")
    state = fit_temporal_action_hazard_models(
        train,
        encoder_kind="flat",
        hidden_width=32,
        epochs=80,
        batch_size=512,
        learning_rate=0.003,
        weight_decay=0.0,
        gradient_clip_norm=5.0,
        seed=20260850,
        threads=2,
        expected_torch_version=torch.__version__,
    )
    result = evaluate_temporal_action_hazard_models(
        state,
        validation,
        batch_size=512,
        bootstrap_samples=200,
        bootstrap_seed=20260851,
        randomization_samples=200,
        randomization_seed=20260852,
        calibration_bins=10,
        minimum_favorable_episodes=6,
        maximum_randomization_p=0.05,
        maximum_calibration_in_the_large_absolute=1.0,
        maximum_expected_calibration_error=1.0,
        maximum_saturated_fraction=1.0,
    )

    centered, _ = temporal_action_hazard_predictions(
        state, validation, model_name="history_centered", batch_size=512
    )
    uncentered, _ = temporal_action_hazard_predictions(
        state, validation, model_name="history_uncentered", batch_size=512
    )

    assert not np.array_equal(centered, uncentered)
    assert result["gates"]["history_improves_same_rows_current_centered"] is True
    assert result["gates"]["history_centered_improves_history_state_only"] is True
    assert result["gates"]["history_assignment_alignment"] is True
    assert result["maximum_admissible_mean_action_deviation"] <= 1e-5
    assert result["summary"]["past_factual_roots_only"] is True
    assert result["summary"]["counterfactual_successors"] is False
    assert result["summary"]["online_policy_admitted"] is False
