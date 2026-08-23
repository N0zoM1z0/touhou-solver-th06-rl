from __future__ import annotations

from dataclasses import replace
import json

import pytest

from th06_rl.corpus import CorpusRecorder, FrameEvidence, RunMetadata
from th06_rl.episode_dataset import (
    EpisodeDatasetError,
    iter_decision_epochs,
    validate_decision_epochs,
)
from th06_rl.policy_api import ACTION_EXPOSURE_SCHEMA, ActionExposure
from th06_rl.th06.control_capture import ControlSnapshot


def _snapshot(
    frame: int,
    *,
    player_state: int = 0,
    lives: int = 2,
    x: float = 192.0,
    in_menu: bool = False,
    input_mask: int = 0x05,
) -> ControlSnapshot:
    return ControlSnapshot(
        capture_tier="control-v2",
        frame=frame,
        stage=4,
        player_state=player_state,
        x=x,
        y=400.0,
        half_width=1.5,
        half_height=1.5,
        normal_speed=4.0,
        focus_speed=2.0,
        normal_diagonal_speed=2.8,
        focus_diagonal_speed=1.4,
        frame_multiplier=1.0,
        input_mask=input_mask,
        bullets=(),
        live_bullet_count=10,
        raw_bullet_tails=b"",
        bullet_sprite_dimensions=(),
        bullets_are_reachable_subset=True,
        laser_count=0,
        in_menu=in_menu,
        time_stopped=False,
        replay_or_demo=False,
        lasers=(),
        enemies=(),
        difficulty=3,
        character=0,
        shot_type=0,
        bomb_active=False,
        spell_active=False,
        rank=10,
        subrank=0,
        max_rank=32,
        min_rank=0,
        rng_seed=123,
        rng_generation=frame,
        current_power=64,
        lives_remaining=lives,
        source_context="forbidden-test-source-context",
        boss_life=None,
        timeline_time=frame,
        timeline_time_float=float(frame),
        capture_attempts=1,
        bullet_read_retries=0,
    )


def _decision(
    reason: str,
    *,
    current: str = "stay",
    published: str | None = None,
    legal: tuple[str, ...] = (),
    exposure: ActionExposure | None = None,
) -> FrameEvidence:
    evaluations = tuple(
        (action, 10.0 + index, 190.0 + index, 399.0 + index)
        for index, action in enumerate(legal)
    )
    probabilities = (
        tuple((action, float(action == published)) for action in legal)
        if published is not None
        else ()
    )
    return FrameEvidence(
        phase_id="stage:4",
        current_action=current,
        shield_actions=evaluations,
        baseline_action=legal[0] if legal else None,
        locally_admissible_actions=legal,
        proposed_action=published,
        published_action=published,
        behavior_probability=1.0,
        behavior_probabilities=probabilities,
        policy_id="fixture-policy-v1",
        policy_generation=1,
        policy_sha256="fixture",
        action_exposure=exposure,
        capture_ms=1.0,
        solve_ms=0.1,
        reason=reason,
        shield_collision_margin=0.35,
    )


def _exposure(step: int) -> ActionExposure:
    return ActionExposure(
        ACTION_EXPOSURE_SCHEMA,
        0,
        step,
        4,
        "left",
        0.5,
        (("left", 0.5), ("right", 0.5)),
    )


def _episode(tmp_path):
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata("test", "exe", "native", "test", 3, 0, 0, 4, {}),
    )
    rows = (
        (_snapshot(0), _decision("ok", published="left", legal=("left", "right"))),
        (
            _snapshot(1, x=190.0, input_mask=0x45),
            _decision(
                "input-lease",
                current="left",
                published="left",
                legal=("left",),
            ),
        ),
        (
            _snapshot(2, x=188.0, input_mask=0x45),
            _decision(
                "ok",
                current="left",
                published="right",
                legal=("left", "right"),
            ),
        ),
        (
            _snapshot(3, player_state=2, lives=1, x=190.0, input_mask=0x85),
            _decision("physical-hit", current="right"),
        ),
        (
            _snapshot(4, player_state=2, lives=1, x=190.0),
            _decision("player-not-active"),
        ),
        (
            _snapshot(5, lives=1),
            _decision("ok", published="stay", legal=("stay", "left")),
        ),
        (_snapshot(6, lives=1), _decision("passive")),
    )
    for snapshot, decision in rows:
        recorder.record(snapshot, decision)
    return recorder.close(
        {
            "termination_reason": "practice-stage-complete",
            "stage_completed": True,
            "controller_exit_code": 0,
            "physical_hits": 1,
        }
    )


def test_decision_epochs_collapse_input_leases_and_conserve_hits(tmp_path) -> None:
    epochs = list(iter_decision_epochs(_episode(tmp_path)))

    assert [epoch.transition_sequences for epoch in epochs] == [
        (0, 1),
        (2, 3, 4),
        (5,),
    ]
    assert [epoch.published_action for epoch in epochs] == ["left", "right", "stay"]
    assert [epoch.hit_cost for epoch in epochs] == [0, 1, 0]
    assert [epoch.elapsed_game_frames for epoch in epochs] == [2, 3, 1]
    assert [epoch.terminal for epoch in epochs] == [False, False, True]
    assert all(epoch.learning_eligible for epoch in epochs)
    assert "forbidden-test-source-context" not in repr(epochs)
    assert validate_decision_epochs(_episode(tmp_path / "validation")) == {
        "decision_epochs": 3,
        "learning_eligible_decision_epochs": 3,
        "excluded_decision_epochs": 0,
        "physical_hits": 1,
        "learning_eligible_physical_hits": 1,
        "excluded_physical_hits": 0,
    }


def test_action_exposure_metadata_round_trips_across_input_lease(tmp_path) -> None:
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata("test", "exe", "native", "test", 3, 0, 0, 4, {}),
    )
    exposure = _exposure(0)
    recorder.record(
        _snapshot(0),
        _decision("ok", published="left", legal=("left", "right"), exposure=exposure),
    )
    recorder.record(
        _snapshot(1, x=190.0, input_mask=0x45),
        _decision(
            "input-lease",
            current="left",
            published="left",
            legal=("left",),
            exposure=exposure,
        ),
    )
    recorder.record(
        _snapshot(2, x=188.0, input_mask=0x45),
        _decision("passive", current="left"),
    )
    run_dir = recorder.close(
        {
            "termination_reason": "practice-stage-complete",
            "stage_completed": True,
            "physical_hits": 0,
        }
    )

    epoch = next(iter_decision_epochs(run_dir))

    assert epoch.action_exposure == exposure
    assert epoch.learning_eligible is True


def test_unexecuted_publication_has_no_action_conditioned_successor(tmp_path) -> None:
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata("test", "exe", "native", "test", 3, 0, 0, 4, {}),
    )
    recorder.record(
        _snapshot(0),
        _decision("ok", current="stay", published="left", legal=("left", "stay")),
    )
    recorder.record(_snapshot(1), _decision("passive", current="stay"))
    run_dir = recorder.close(
        {
            "termination_reason": "practice-stage-complete",
            "stage_completed": True,
            "physical_hits": 0,
        }
    )

    epoch = next(iter_decision_epochs(run_dir))

    assert epoch.learning_eligible is False
    assert "published-action-not-executed" in epoch.exclusion_reasons
    assert epoch.executed_actions == ("stay",)


def test_decision_view_rejects_declared_hit_mismatch(tmp_path) -> None:
    run_dir = _episode(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_outcome"]["physical_hits"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(EpisodeDatasetError, match="conserve"):
        list(iter_decision_epochs(run_dir))


def test_passive_replay_rejects_pre_input_phase_witness_schema(tmp_path) -> None:
    run_dir = _episode(tmp_path)
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["metadata"]["input_backend"] = "original-replay-manager-passive-v1"
    run["schemas"]["frame"] = "th06-rl-authoritative-frame-v15"
    run["schemas"]["transition"] = "th06-rl-transition-v15"
    run_path.write_text(json.dumps(run), encoding="utf-8")

    with pytest.raises(EpisodeDatasetError, match="complete factual trajectory"):
        list(iter_decision_epochs(run_dir))


def test_observation_gap_is_retained_but_not_trainable(tmp_path) -> None:
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata("test", "exe", "native", "test", 3, 0, 0, 4, {}),
    )
    recorder.record(
        _snapshot(10),
        _decision("ok", published="stay", legal=("stay",)),
    )
    recorder.record(
        _snapshot(12),
        replace(_decision("passive", current="stay"), observation_gap=2),
    )
    run_dir = recorder.close(
        {
            "termination_reason": "practice-stage-complete",
            "stage_completed": True,
            "physical_hits": 0,
        }
    )

    epoch = next(iter_decision_epochs(run_dir))

    assert epoch.elapsed_game_frames == 2
    assert epoch.learning_eligible is False
    assert "invalid-factual-link" in epoch.exclusion_reasons
