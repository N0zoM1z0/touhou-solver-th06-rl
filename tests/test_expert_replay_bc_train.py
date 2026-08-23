from __future__ import annotations

from pathlib import Path

import numpy as np

from th06_rl.actions import ACTION_NAMES
from th06_rl.expert_replay_bc import FEATURE_NAMES
from th06_rl.expert_replay_bc_train import (
    ACTION_COUNT,
    FeatureEpisode,
    evaluate_gate,
    fitted_controls,
    probability_metrics,
    sequence_blocks,
    validate_split,
)
from th06_rl.expert_replay_bc_prereg import (
    load_preregistration,
    validate_preregistration,
)


def _episode(
    source: str,
    player: str,
    current: list[int],
    target: list[int],
    segments: list[int],
) -> FeatureEpisode:
    rows = len(target)
    return FeatureEpisode(
        path=Path(source),
        source_id=source,
        source_sha256=source * 64,
        run_id=f"run-{source}",
        player=player,
        shot_type="reimu-b",
        features=np.zeros((rows, len(FEATURE_NAMES)), dtype=np.float32),
        current_actions=np.asarray(current, dtype=np.uint8),
        target_actions=np.asarray(target, dtype=np.uint8),
        segments=np.asarray(segments, dtype=np.int32),
    )


def test_blocks_controls_and_metrics_preserve_rows() -> None:
    stay = ACTION_NAMES.index("stay")
    right = ACTION_NAMES.index("right")
    episode = _episode(
        "a", "player-a",
        [stay, stay, stay, right, right],
        [stay, stay, right, right, stay],
        [0, 0, 0, 1, 1],
    )
    blocks = sequence_blocks((episode,), history=2, loss_chunk=2)
    assert [(row.input_start, row.loss_start, row.stop) for row in blocks] == [
        (0, 0, 2),
        (0, 2, 3),
        (3, 3, 5),
    ]
    frequency, markov = fitted_controls((episode,), alpha=1.0)
    assert np.isclose(frequency.sum(), 1.0)
    assert np.allclose(markov.sum(axis=1), 1.0)
    metrics = probability_metrics(markov[episode.current_actions], episode)
    assert metrics["rows"] == 5
    assert metrics["action_changes"] == 2
    assert np.isfinite(metrics["nll"])
    assert 0.0 <= metrics["change_f1"] <= 1.0


def test_evidence_split_rejects_player_overlap() -> None:
    train = (_episode("a", "same", [0], [0], [0]),)
    validation = (
        _episode("b", "same", [0], [0], [0]),
        _episode("c", "other", [0], [0], [0]),
    )
    with np.testing.assert_raises(ValueError):
        validate_split(train, validation, development_smoke=False)
    validate_split(train, validation, development_smoke=True)


def test_action_vocabulary_has_factorable_direction_and_focus() -> None:
    assert ACTION_COUNT == 18
    assert ACTION_NAMES[9:] == tuple(f"{name}_fast" for name in ACTION_NAMES[:9])


def test_gate_requires_every_episode_and_both_nlls() -> None:
    episodes = (
        _episode("a", "one", [0], [0], [0]),
        _episode("b", "two", [0], [0], [0]),
    )
    fixed = {
        episode.source_id: {"nll": 2.0, "change_nll": 3.0}
        for episode in episodes
    }
    seeded_control = {
        "17": {
            episode.source_id: {"nll": 1.5, "change_nll": 2.5}
            for episode in episodes
        }
    }
    candidate = {
        "17": {
            episode.source_id: {"nll": 1.0, "change_nll": 2.0}
            for episode in episodes
        }
    }
    results = {
        "frequency": fixed,
        "action_markov": fixed,
        "action_gru": seeded_control,
        "physical_mlp": seeded_control,
        "physical_gru": candidate,
    }
    passed = evaluate_gate(results, episodes, evidence_eligible=True)
    assert passed["passed"] is True
    results["physical_gru"]["17"]["b"]["change_nll"] = 4.0
    failed = evaluate_gate(results, episodes, evidence_eligible=True)
    assert failed["passed"] is False
    assert failed["episodes"]["b"]["passed"] is False


def test_frozen_preregistration_accepts_only_exact_split_and_configuration() -> None:
    root = Path(__file__).resolve().parents[1]
    preregistration = load_preregistration(
        root / "config/expert_replay_bc_gate_v1.json"
    )
    split = preregistration["split"]
    training = preregistration["training"]
    train = tuple(
        _episode(source, "SOC", [0], [0], [0])
        for source in split["train_source_ids"]
    )
    validation = tuple(
        _episode(source, f"held-{index}", [0], [0], [0])
        for index, source in enumerate(split["development_validation_source_ids"])
    )
    configuration = {
        name: training[name]
        for name in (
            "seeds",
            "history",
            "loss_chunk",
            "hidden_size",
            "epochs",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "control_alpha",
            "torch_threads",
            "maximum_train_blocks",
        )
    }
    validate_preregistration(
        preregistration,
        train,
        validation,
        configuration,
        root / "config/th06_expert_replays.json",
    )
    configuration["epochs"] = 7
    with np.testing.assert_raises(ValueError):
        validate_preregistration(
            preregistration,
            train,
            validation,
            configuration,
            root / "config/th06_expert_replays.json",
        )
