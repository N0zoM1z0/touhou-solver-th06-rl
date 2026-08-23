from __future__ import annotations

import numpy as np
import torch

from th06_rl.actions import ACTION_NAMES
from th06_rl.action_centered_hazard import (
    bounded_action_hazard_predictions,
    evaluate_bounded_action_hazard_models,
    fit_bounded_action_hazard_models,
)
from th06_rl.action_intention_dataset import DATASET_SCHEMA
from th06_rl.action_intention_diagnostics import (
    DIAGNOSTIC_DATASET_SCHEMA,
    ActionIntentionDiagnosticDataset,
)
from th06_rl.core.model import movement_actions
from th06_rl.factual_probes import PROBE_FEATURE_NAMES


_MOVEMENTS = {action.name: action for action in movement_actions()}


def _dataset(name: str, *, episodes: int = 6) -> ActionIntentionDiagnosticDataset:
    episode_indices = []
    group_ids = []
    sequences = []
    features = []
    alternatives = []
    labels = []
    intended_actions = []
    for episode in range(episodes):
        for repeat in range(3):
            state = np.asarray(
                (192.0 + repeat, 400.0 + episode, 64.0, 4.0, 0.0, 18.0),
                dtype=np.float64,
            )
            surface = np.zeros(
                (len(ACTION_NAMES), len(PROBE_FEATURE_NAMES)), dtype=np.float64
            )
            for action_index, action_name in enumerate(ACTION_NAMES):
                action = _MOVEMENTS[action_name]
                surface[action_index, :6] = state
                surface[action_index, 7] = 20.0 + repeat
                surface[action_index, 8] = state[0] + action.dx
                surface[action_index, 9] = state[1] + action.dy
                surface[action_index, 10] = 20.0
                surface[action_index, 12] = action.dx
                surface[action_index, 13] = action.dy
                surface[action_index, 14] = float(action.focused)
            for action_index, action_name in enumerate(ACTION_NAMES):
                episode_indices.append(episode)
                group_ids.append(episode * 1000 + repeat * 100 + action_index)
                sequences.append(len(sequences) * 12)
                features.append(surface[action_index].copy())
                alternatives.append(surface.copy())
                labels.append(_MOVEMENTS[action_name].dx > 0)
                intended_actions.append(action_name)
    labels_array = np.asarray(labels, dtype=np.bool_)
    episode_array = np.asarray(episode_indices, dtype=np.int64)
    inventory = tuple(
        {
            "episode_id": f"{name}-{episode}",
            "run_sha256": str(episode),
            "manifest_sha256": str(episode),
            "accepted_rows": int(np.sum(episode_array == episode)),
            "positives": int(np.sum(labels_array[episode_array == episode])),
        }
        for episode in range(episodes)
    )
    rows = len(labels)
    return ActionIntentionDiagnosticDataset(
        DIAGNOSTIC_DATASET_SCHEMA,
        DATASET_SCHEMA,
        12,
        tuple(row["episode_id"] for row in inventory),
        inventory,
        episode_array,
        np.asarray(group_ids, dtype=np.int64),
        np.asarray(sequences, dtype=np.int64),
        np.asarray(features, dtype=np.float64),
        labels_array,
        tuple(intended_actions),
        np.full(rows, 1.0 / len(ACTION_NAMES), dtype=np.float64),
        np.ones((rows, len(ACTION_NAMES)), dtype=np.bool_),
        np.asarray(alternatives, dtype=np.float64),
        np.zeros(rows, dtype=np.bool_),
        np.zeros(rows, dtype=np.bool_),
        np.where(labels_array, 5, -1).astype(np.int16),
        np.full(rows, -1, dtype=np.int16),
        np.full(rows, -1, dtype=np.int16),
        np.full(rows, 12, dtype=np.int16),
        np.full(rows, 12, dtype=np.int16),
    )


def _fit(dataset: ActionIntentionDiagnosticDataset) -> dict[str, object]:
    return fit_bounded_action_hazard_models(
        dataset,
        hidden_width=0,
        loss_name="bernoulli-log",
        epochs=60,
        batch_size=512,
        learning_rate=0.01,
        weight_decay=0.0,
        gradient_clip_norm=5.0,
        seed=20260830,
        threads=2,
        expected_torch_version=torch.__version__,
    )


def test_centered_hazard_is_deterministic_bounded_and_recovers_action_signal() -> None:
    train = _dataset("train")
    validation = _dataset("validation")
    first = _fit(train)
    second = _fit(train)
    assert first == second

    centered, surface = bounded_action_hazard_predictions(
        first, validation, model_name="centered", batch_size=512
    )
    state_only, _surface = bounded_action_hazard_predictions(
        first, validation, model_name="state_only", batch_size=512
    )
    assert np.all((0.0 <= centered) & (centered <= 1.0))
    assert surface["intrinsically_bounded"] is True
    assert np.mean((centered - validation.labels) ** 2) < np.mean(
        (state_only - validation.labels) ** 2
    )

    result = evaluate_bounded_action_hazard_models(
        first,
        validation,
        batch_size=512,
        bootstrap_samples=200,
        bootstrap_seed=20260840,
        randomization_samples=200,
        randomization_seed=20260841,
        calibration_bins=10,
        minimum_favorable_episodes=6,
        maximum_randomization_p=0.05,
        maximum_calibration_in_the_large_absolute=1.0,
        maximum_expected_calibration_error=1.0,
        maximum_saturated_fraction=1.0,
    )
    assert result["gates"]["centered_point_improves_state_only"] is True
    assert result["gates"]["centered_episode_directions"] is True
    assert result["gates"]["centered_assignment_alignment"] is True
    assert result["maximum_admissible_mean_action_deviation"]["centered"] <= 1e-5
    assert result["summary"]["counterfactual_successors"] is False
    assert result["summary"]["online_policy_admitted"] is False
