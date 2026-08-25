from __future__ import annotations

from dataclasses import replace

from th06_rl.action_intention_dataset import action_exposure_target_rows
from th06_rl.action_intention_temporal_targets import (
    H12_EXPOSURE_ROOTS,
    project_action_intention_temporal_targets,
)
from th06_rl.corpus import CorpusRecorder, FrameEvidence, RunMetadata
from th06_rl.policy_api import ACTION_EXPOSURE_SCHEMA, ActionExposure
from th06_rl.th06.control_capture import ControlSnapshot


ASSIGNMENTS = (("left", 0.5), ("right", 0.5))
POLICY_ID = "fixed-shield-action-exposure-v1"


def _snapshot(
    frame: int,
    *,
    player_state: int = 0,
    lives: int = 2,
) -> ControlSnapshot:
    return ControlSnapshot(
        capture_tier="control-v2",
        frame=frame,
        stage=4,
        player_state=player_state,
        x=192.0,
        y=400.0,
        half_width=1.5,
        half_height=1.5,
        normal_speed=4.0,
        focus_speed=2.0,
        normal_diagonal_speed=2.8,
        focus_diagonal_speed=1.4,
        frame_multiplier=1.0,
        input_mask=1,
        bullets=(),
        live_bullet_count=10,
        raw_bullet_tails=b"",
        bullet_sprite_dimensions=(),
        bullets_are_reachable_subset=True,
        laser_count=0,
        in_menu=False,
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


def _exposure(
    step: int,
    *,
    group_id: int = 0,
    intended: str = "left",
    override_reason: str | None = None,
) -> ActionExposure:
    return ActionExposure(
        ACTION_EXPOSURE_SCHEMA,
        group_id,
        step,
        H12_EXPOSURE_ROOTS,
        intended,
        0.5,
        ASSIGNMENTS,
        override_reason,
    )


def _decision(
    reason: str,
    *,
    current: str,
    published: str | None = None,
    exposure: ActionExposure | None = None,
    observation_gap: int = 1,
) -> FrameEvidence:
    legal = ("left", "right") if published is not None else ()
    step_zero = exposure is not None and exposure.step == 0
    probabilities = (
        ASSIGNMENTS
        if step_zero
        else tuple((action, float(action == published)) for action in legal)
    )
    return FrameEvidence(
        phase_id="stage:4",
        current_action=current,
        shield_actions=tuple(
            (action, 10.0 + index, 190.0 + index, 399.0 + index)
            for index, action in enumerate(legal)
        ),
        baseline_action=legal[0] if legal else None,
        locally_admissible_actions=legal,
        proposed_action=published,
        published_action=published,
        behavior_probability=0.5 if step_zero else 1.0,
        behavior_probabilities=probabilities,
        policy_id=POLICY_ID if exposure is not None else "fixture-policy-v1",
        policy_generation=1,
        policy_sha256="fixture",
        action_exposure=exposure,
        capture_ms=1.0,
        solve_ms=0.1,
        reason=reason,
        observation_gap=observation_gap,
        shield_collision_margin=0.35,
    )


def _policy_decision(
    step: int,
    *,
    group_id: int = 0,
    intended: str = "left",
    current: str | None = None,
    published: str | None = None,
    override_reason: str | None = None,
) -> FrameEvidence:
    exposure = _exposure(
        step,
        group_id=group_id,
        intended=intended,
        override_reason=override_reason,
    )
    return _decision(
        "ok",
        current=current or ("stay" if step == 0 else intended),
        published=published or intended,
        exposure=exposure,
    )


def _write_episode(tmp_path, rows, *, physical_hits: int):
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata("test", "exe", "native", "test", 3, 0, 0, 4, {}),
    )
    for snapshot, decision in rows:
        recorder.record(snapshot, decision)
    return recorder.close({
        "termination_reason": "practice-stage-complete",
        "stage_completed": True,
        "physical_hits": physical_hits,
    })


def _assert_frozen_reconstruction(run_dir) -> None:
    frozen = {
        (row.group_id, row.start_sequence): row
        for row in action_exposure_target_rows(
            run_dir, exposure_roots=H12_EXPOSURE_ROOTS
        )
    }
    temporal = {
        (row.group_id, row.start_sequence): row
        for row in project_action_intention_temporal_targets(run_dir)
    }
    assert temporal.keys() == frozen.keys()
    for key, row in temporal.items():
        expected = frozen[key]
        reconstructed = row.reconstruction
        assert (
            reconstructed.status,
            reconstructed.label,
            reconstructed.hit_offset,
            reconstructed.any_override,
            reconstructed.control_dead_end_before_outcome,
        ) == (
            expected.status,
            expected.label,
            expected.hit_offset,
            expected.any_override,
            expected.control_dead_end_before_outcome,
        )


def test_complete_no_hit_window_retains_action_and_reconstructs_negative(
    tmp_path,
) -> None:
    rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(H12_EXPOSURE_ROOTS)
    ]
    rows.append((
        replace(_snapshot(H12_EXPOSURE_ROOTS), in_menu=True),
        _decision("passive", current="left"),
    ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=0)

    target = project_action_intention_temporal_targets(run_dir)[0]

    assert target.reconstruction.status == "accepted-label-0"
    assert target.reconstruction.label is False
    assert target.factual_first_hit_offset is None
    assert all(item.intended_action_executed is True for item in target.offsets)
    assert all(item.action_retained is True for item in target.offsets)
    assert all(item.at_risk for item in target.offsets)
    assert not any(item.action_end for item in target.offsets)
    _assert_frozen_reconstruction(run_dir)


def test_action_end_override_dead_end_and_hit_can_cooccur(tmp_path) -> None:
    rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(3)
    ]
    rows.append((
        _snapshot(3),
        _policy_decision(
            3,
            published="right",
            override_reason="intended-action-no-longer-shield-admissible",
        ),
    ))
    rows.append((
        _snapshot(4, player_state=2, lives=1),
        _decision(
            "control-dead-end:observed shield set empty",
            current="right",
            exposure=_exposure(
                3,
                override_reason="intended-action-no-longer-shield-admissible",
            ),
        ),
    ))
    for frame in range(5, H12_EXPOSURE_ROOTS + 1):
        rows.append((
            replace(_snapshot(frame, player_state=2, lives=1), in_menu=(
                frame == H12_EXPOSURE_ROOTS
            )),
            _decision(
                "passive" if frame == H12_EXPOSURE_ROOTS else "player-not-active",
                current="right",
            ),
        ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=1)

    target = project_action_intention_temporal_targets(run_dir)[0]
    event = target.offsets[3]

    assert event.intended_action_executed is False
    assert event.action_retained is False
    assert event.action_end is True
    assert event.override is True
    assert event.control_dead_end is True
    assert event.hit is True
    assert event.at_risk is True
    assert target.factual_first_hit_offset == 3
    assert target.reconstruction.status == "accepted-label-1"
    assert target.reconstruction.hit_offset == 3
    _assert_frozen_reconstruction(run_dir)


def test_observation_gap_preserves_cooccurring_hit_but_censors_target(tmp_path) -> None:
    rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(4)
    ]
    rows.append((_snapshot(4), _policy_decision(4)))
    rows.append((
        _snapshot(6, player_state=2, lives=1),
        _decision(
            "physical-hit",
            current="left",
            exposure=_exposure(4),
            observation_gap=2,
        ),
    ))
    for sequence in range(6, H12_EXPOSURE_ROOTS + 1):
        game_frame = sequence + 1
        rows.append((
            replace(_snapshot(game_frame, player_state=2, lives=1), in_menu=(
                sequence == H12_EXPOSURE_ROOTS
            )),
            _decision(
                "passive" if sequence == H12_EXPOSURE_ROOTS else "player-not-active",
                current="left",
            ),
        ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=1)

    target = project_action_intention_temporal_targets(run_dir)[0]
    gap = target.offsets[4]

    assert gap.observation_gap is True
    assert gap.hit is True
    assert gap.at_risk is False
    assert gap.action_retained is None
    assert "observation-gap" in gap.learning_exclusion_reasons
    assert target.factual_first_hit_offset == 4
    assert target.reconstruction.status == "censored-observation-gap"
    assert target.reconstruction.hit_offset is None
    _assert_frozen_reconstruction(run_dir)


def test_next_assignment_and_hit_are_separate_cooccurring_facts(tmp_path) -> None:
    rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(4)
    ]
    rows.append((
        _snapshot(4),
        _policy_decision(0, group_id=1, intended="right", current="right"),
    ))
    rows.append((
        _snapshot(5, player_state=2, lives=1),
        _decision("physical-hit", current="right", exposure=_exposure(
            0, group_id=1, intended="right"
        )),
    ))
    for frame in range(6, 17):
        rows.append((
            replace(_snapshot(frame, player_state=2, lives=1), in_menu=(frame == 16)),
            _decision(
                "passive" if frame == 16 else "player-not-active",
                current="right",
            ),
        ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=1)

    targets = project_action_intention_temporal_targets(run_dir)
    original = next(row for row in targets if row.group_id == 0)
    reassignment = original.offsets[4]

    assert reassignment.next_assignment is True
    assert reassignment.hit is True
    assert original.offsets[3].action_end is True
    assert reassignment.action_end is False
    assert reassignment.at_risk is False
    assert original.factual_first_hit_offset == 4
    assert original.reconstruction.status == "censored-next-assignment"
    assert original.reconstruction.hit_offset == 4
    _assert_frozen_reconstruction(run_dir)


def test_initial_nonexecution_has_no_at_risk_action_window(tmp_path) -> None:
    rows = [(_snapshot(0), _policy_decision(0))]
    for step in range(1, H12_EXPOSURE_ROOTS):
        rows.append((
            _snapshot(step),
            _policy_decision(step, current="right", published="right"),
        ))
    rows.append((
        replace(_snapshot(H12_EXPOSURE_ROOTS), in_menu=True),
        _decision("passive", current="right"),
    ))
    run_dir = _write_episode(tmp_path, rows, physical_hits=0)

    target = project_action_intention_temporal_targets(run_dir)[0]

    assert target.offsets[0].executed_action == "right"
    assert target.offsets[0].intended_action_executed is False
    assert target.offsets[0].action_end is False
    assert not any(item.at_risk for item in target.offsets)
    assert target.reconstruction.status == "censored-assignment-not-executed"
    _assert_frozen_reconstruction(run_dir)


def test_episode_truncation_and_incomplete_protocol_remain_explicit(tmp_path) -> None:
    truncated_rows = [
        (_snapshot(step), _policy_decision(step))
        for step in range(4)
    ]
    truncated_rows.append((
        replace(_snapshot(4), in_menu=True),
        _decision("passive", current="left"),
    ))
    truncated_run = _write_episode(
        tmp_path / "truncated", truncated_rows, physical_hits=0
    )

    incomplete_rows = [
        (_snapshot(0), _policy_decision(0)),
        (_snapshot(1), _policy_decision(1)),
    ]
    for frame in range(2, H12_EXPOSURE_ROOTS + 1):
        incomplete_rows.append((
            replace(_snapshot(frame), in_menu=(frame == H12_EXPOSURE_ROOTS)),
            _decision(
                "passive" if frame == H12_EXPOSURE_ROOTS else "input-lease",
                current="left",
            ),
        ))
    incomplete_run = _write_episode(
        tmp_path / "incomplete", incomplete_rows, physical_hits=0
    )

    truncated = project_action_intention_temporal_targets(truncated_run)[0]
    incomplete = project_action_intention_temporal_targets(incomplete_run)[0]

    assert truncated.reconstruction.status == "unsupported-end"
    assert truncated.offsets[4].episode_truncation is True
    assert all(
        not item.episode_truncation for item in truncated.offsets[5:]
    )
    assert incomplete.reconstruction.status == "censored-incomplete-protocol"
    assert incomplete.offsets[2].exposure_step is None
    _assert_frozen_reconstruction(truncated_run)
    _assert_frozen_reconstruction(incomplete_run)
