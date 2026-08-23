from __future__ import annotations

import numpy as np

from th06_rl.corpus import CorpusRecorder, FrameEvidence, RunMetadata
from th06_rl.expert_replay_bc import (
    ACTION_INDEX,
    FEATURE_NAMES,
    build_feature_episode,
    segment_slices,
)
from th06_rl.retail import native
from th06_rl.retail.model import PlayerAttackState
from th06_rl.th06.control_capture import (
    CONTROL_CAPTURE_TIER,
    OFFLINE_FACT_SCHEMA,
    SOURCE_RECORD_SCHEMA,
    ControlSnapshot,
)


def _snapshot(frame: int, stage: int) -> ControlSnapshot:
    return ControlSnapshot(
        capture_tier=CONTROL_CAPTURE_TIER,
        frame=frame,
        stage=stage,
        player_state=0,
        x=192.0,
        y=400.0,
        half_width=1.5,
        half_height=1.5,
        normal_speed=4.0,
        focus_speed=2.0,
        normal_diagonal_speed=2.8,
        focus_diagonal_speed=1.4,
        frame_multiplier=1.0,
        input_mask=0x05,
        bullets=(),
        live_bullet_count=0,
        raw_bullet_tails=b"",
        bullet_sprite_dimensions=(),
        bullets_are_reachable_subset=False,
        laser_count=0,
        in_menu=False,
        time_stopped=False,
        replay_or_demo=True,
        lasers=(),
        enemies=(),
        difficulty=3,
        character=0,
        shot_type=0,
        bomb_active=False,
        spell_active=False,
        rank=0,
        subrank=0,
        max_rank=32,
        min_rank=0,
        rng_seed=12345 + stage,
        rng_generation=frame,
        current_power=64,
        lives_remaining=2,
        source_context="forbidden-source",
        boss_life=None,
        timeline_time=frame,
        timeline_time_float=float(frame),
        capture_attempts=1,
        bullet_read_retries=0,
        raw_enemy_manager_tail=bytes(
            native.ENEMY_MANAGER_SIZE
            - native.ENEMY_ARRAY_OFFSET
            - native.ENEMY_COUNT * native.ENEMY_STRIDE
        ),
        source_record_schema=SOURCE_RECORD_SCHEMA,
        factual_state_schema=OFFLINE_FACT_SCHEMA,
        player_attack=PlayerAttackState(
            (), 0.0, 0.0, 0, False,
            0, 0, 0.0, 0, 0, 0.0,
            ((0.0, 0.0), (0.0, 0.0)), 0, False, False,
        ),
        item_active_upper_bound=0,
        replay_frame_id=frame,
        replay_input_frame=0,
        replay_input_mask=0x05,
    )


def _evidence(stage: int) -> FrameEvidence:
    replay_sha = "a" * 64
    return FrameEvidence(
        phase_id=f"stage:{stage}",
        current_action="stay",
        shield_actions=(),
        baseline_action=None,
        locally_admissible_actions=(),
        proposed_action=None,
        published_action=None,
        behavior_probability=1.0,
        behavior_probabilities=(),
        policy_id="external-replay:fixture",
        policy_generation=0,
        policy_sha256=replay_sha,
        capture_ms=1.0,
        solve_ms=0.0,
        reason="external-replay-passive",
    )


def _episode(tmp_path):
    replay_sha = "a" * 64
    recorder = CorpusRecorder(
        tmp_path,
        RunMetadata(
            "test",
            "exe",
            "native",
            "original-replay-manager-passive-v1",
            3,
            0,
            0,
            1,
            {
                "algorithm": "external-replay-passive-capture-v1",
                "factual_state_schema": OFFLINE_FACT_SCHEMA,
                "source_id": "fixture",
                "source_sha256": replay_sha,
                "menu_input_publication": True,
                "battle_input_publication": False,
                "input_hook_removed_before_capture": True,
                "replay_input_phase_witness": (
                    "retail-replay-record-equals-current-gameplay-input-v1"
                ),
                "time_stopped_root_handling": (
                    "omitted-as-observation-gap-no-completion-witness-v1"
                ),
                "behavior_probability_semantics": (
                    "schema-placeholder-not-a-causal-propensity"
                ),
                "external_claim_is_authority": False,
                "predicts_future_births": False,
            },
            episode_unit="route",
            expected_stages=(1, 2, 3, 4, 5, 6),
        ),
    )
    for stage in range(1, 7):
        recorder.record(_snapshot(10, stage), _evidence(stage))
        recorder.record(_snapshot(11, stage), _evidence(stage))
    return recorder.close({
        "termination_reason": "route-complete",
        "capture_termination_reason": "external-replay-route-complete",
        "stage_completed": True,
        "physical_hits": 0,
        "bombs": 0,
        "external_replay_wine_verified": True,
        "policy_failures": 0,
        "policy_last_error": None,
    })


def test_expert_features_use_next_witnessed_action_and_break_lifecycle(tmp_path) -> None:
    result = build_feature_episode(_episode(tmp_path))

    assert result["features"].shape == (6, len(FEATURE_NAMES))
    assert np.array_equal(result["current_actions"], [ACTION_INDEX["stay"]] * 6)
    assert np.array_equal(result["target_actions"], [ACTION_INDEX["stay"]] * 6)
    assert np.array_equal(result["segments"], np.arange(6))
    assert [part.stop - part.start for part in segment_slices(result["segments"])] == [1] * 6
    assert result["manifest"]["action_changes"] == 0
    assert not any(
        forbidden in name
        for name in FEATURE_NAMES
        for forbidden in ("stage", "frame", "rng", "source", "replay", "run")
    )


def test_segment_slices_reject_nonmonotone_ids() -> None:
    with np.testing.assert_raises(ValueError):
        segment_slices(np.asarray([0, 1, 0], dtype=np.int32))
