"""Passive original-Wine recorder for externally supplied TH06 replays."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

from ..corpus import CorpusError, CorpusRecorder, FrameEvidence, RunMetadata
from ..native import NativeKernel
from ..retail import native as retail_native
from ..retail.hazards.lasers import track_motion
from ..retail.native import (
    NativeDecodeError,
    TARGET_SHA256,
    attach_exact,
    read_supervisor_state,
)
from ..retail.trial import physical_hit
from .background_activity import BackgroundActivityLease
from .background_input import BackgroundInputBridge
from .background_keyboard import BackgroundKeyboard
from .control_capture import CONTROL_CAPTURE_TIER, OFFLINE_FACT_SCHEMA, read_control_snapshot
from .menu import MenuNavigationError, start_replay
from .source import SHIELD_HORIZON, core_action_from_input


PAUSED_CAPTURE_ATTEMPTS = 8
SUPERVISOR_MAIN_MENU = 1
SUPERVISOR_GAMEPLAY = 2
SUPERVISOR_GAMEPLAY_REINIT = 3
SUPERVISOR_REPLAY_RETURN = 8
GIB = 1024**3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_commit(repository: Path) -> str:
    head = (repository / ".git/HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    reference = repository / ".git" / head[5:]
    return reference.read_text(encoding="utf-8").strip()


def _capture_while_paused(process, bridge):
    failures = []
    for attempt in range(1, PAUSED_CAPTURE_ATTEMPTS + 1):
        pause = bridge.suspended()
        pause.__enter__()
        try:
            snapshot = read_control_snapshot(
                process,
                horizon=SHIELD_HORIZON,
                suspend=None,
                max_attempts=1,
            )
        except (NativeDecodeError, OSError, RuntimeError, ValueError) as error:
            pause.__exit__(type(error), error, error.__traceback__)
            failures.append(f"{type(error).__name__}:{str(error)[:512]}")
            if attempt < PAUSED_CAPTURE_ATTEMPTS:
                # A phase rejection at the first replay root can occur just
                # after Supervisor clears input and before ReplayManager's
                # priority-5 callback. Eight 2 ms leases need not span one
                # scheduled 60 Hz calc under Wine; 5 ms keeps a fixed 40 ms
                # fail-closed budget while reliably letting that callback run.
                time.sleep(0.005)
            continue
        if snapshot.capture_attempts != attempt:
            snapshot = replace(snapshot, capture_attempts=attempt)
        return snapshot, pause
    raise RuntimeError(
        "passive replay coherent capture exhausted resume-separated retries; "
        f"failures={failures}"
    )


def _physical_bomb(snapshot) -> bool:
    attack = getattr(snapshot, "player_attack", None)
    return bool(
        snapshot.input_mask & 0x02
        or getattr(snapshot, "bomb_active", False)
        or (attack is not None and attack.bomb_active)
    )


def _unrecordable_root_reason(snapshot) -> str | None:
    """Reject roots for which the recorder has no completed-calc witness."""
    if snapshot.time_stopped:
        return "time-stopped-no-calc-completion-witness"
    return None


def _runtime_loadout_byte(snapshot) -> int:
    """Encode TH06's separate runtime character/shot fields as replay byte 6."""
    return int(snapshot.character) * 2 + int(snapshot.shot_type)


def run(args: argparse.Namespace) -> int:
    if os.name != "nt":
        raise RuntimeError("passive replay recorder must run with Windows Python")
    if not args.armed or not args.stop_game:
        raise RuntimeError("replay recording requires --armed and --stop-game")
    if len(args.replay_sha256) != 64:
        raise ValueError("replay SHA-256 must contain 64 hexadecimal characters")
    retail_native.TARGET_EXE = args.game_executable_name
    process = attach_exact(Path(args.game_dir).resolve())
    bridge = None
    activity = None
    keyboard = None
    recorder = None
    trace = None
    corpus_path = None
    pending_pause = None
    hit_count = 0
    bomb_count = 0
    capture_failure_count = 0
    exit_code = 0
    route_complete = False
    termination_reason = "replay-recorder-interrupted"
    last_stage = 0
    started = time.monotonic()

    def resume() -> None:
        nonlocal pending_pause
        pause = pending_pause
        pending_pause = None
        if pause is not None:
            pause.__exit__(None, None, None)

    def emit(value: dict[str, object]) -> None:
        if trace is None:
            return
        trace.write(json.dumps(value, separators=(",", ":")) + "\n")
        if value.get("event") is not None or int(value.get("frame", 1)) % 60 == 0:
            trace.flush()

    try:
        bridge = BackgroundInputBridge(process)
        bridge.install()
        activity = BackgroundActivityLease(process)
        activity.maintain()
        keyboard = BackgroundKeyboard(process.pid, bridge)
        try:
            start_replay(
                process,
                keyboard,
                stage=1,
                maintain_activity=activity.maintain,
            )
        except MenuNavigationError as error:
            termination_reason = f"replay-menu-navigation-failed:{error}"
            return 77
        keyboard.release_all()
        # The injected call-site bridge exists only to reach Replay from a
        # background window.  Remove it before observing the first factual
        # battle root: replay-manager input must be the sole battle authority,
        # including when the menu mask would otherwise be zero.
        bridge.close()
        kernel = NativeKernel(args.native_library)
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        trace = args.trace.open("a", encoding="utf-8", buffering=256 * 1024)
        previous_snapshot = None
        previous_player_state = None
        last_root: tuple[int, int] | None = None
        gameplay_seen = False
        expected_scope: tuple[int, int, int] | None = None

        while not args.seconds or time.monotonic() - started < args.seconds:
            activity.maintain()
            _wanted, supervisor = read_supervisor_state(process)
            if supervisor in (SUPERVISOR_GAMEPLAY, SUPERVISOR_GAMEPLAY_REINIT):
                gameplay_seen = True
            elif gameplay_seen:
                route_complete = (
                    last_stage == 6
                    and supervisor in (SUPERVISOR_MAIN_MENU, SUPERVISOR_REPLAY_RETURN)
                )
                termination_reason = (
                    "external-replay-route-complete"
                    if route_complete
                    else f"external-replay-ended-before-stage6:supervisor-{supervisor}"
                )
                exit_code = 0 if route_complete else 20
                break
            if supervisor == SUPERVISOR_GAMEPLAY_REINIT:
                time.sleep(0.001)
                continue
            if supervisor != SUPERVISOR_GAMEPLAY:
                time.sleep(0.001)
                continue
            # Game-frame zero still carries the menu-confirm key until the
            # first Supervisor/ReplayManager calc. It has no preceding battle
            # transition and cannot be a witnessed replay action root.
            if retail_native.read_game_frame(process) == 0:
                time.sleep(0.002)
                continue
            capture_started = time.perf_counter()
            try:
                snapshot, pending_pause = _capture_while_paused(process, bridge)
                if snapshot.factual_state_schema != OFFLINE_FACT_SCHEMA:
                    raise RuntimeError("dense replay factual root is incomplete")
            except (NativeDecodeError, OSError, RuntimeError) as error:
                capture_failure_count += 1
                termination_reason = (
                    "external-replay-infrastructure-stop:coherent-snapshot:"
                    f"{type(error).__name__}:{str(error)[:4096]}"
                )
                exit_code = 2
                emit(
                    {
                        "time": time.time(),
                        "event": "capture-stop",
                        "error": termination_reason,
                    }
                )
                resume()
                break
            capture_ms = (time.perf_counter() - capture_started) * 1000.0
            # BulletManager's priority-11 timer witnesses an active completed
            # calc. During time stop it does not tick, while EnemyManager and
            # EffectManager can still mutate at priorities 9 and 10. Such a
            # pause cannot be assigned to a completed root, so retain the
            # resulting elapsed-frame gap instead of storing a torn label.
            if _unrecordable_root_reason(snapshot) is not None:
                resume()
                time.sleep(0.001)
                continue
            root = (int(snapshot.stage), int(snapshot.frame))
            if root == last_root:
                resume()
                time.sleep(0.001)
                continue
            if (
                not snapshot.replay_or_demo
                or snapshot.frame_multiplier != 1.0
                or snapshot.difficulty != args.expected_difficulty
                or snapshot.stage not in range(1, 7)
            ):
                termination_reason = "external-replay-runtime-identity-mismatch"
                exit_code = 2
                resume()
                break
            scope = (snapshot.difficulty, snapshot.character, snapshot.shot_type)
            if expected_scope is None:
                expected_scope = scope
                if (
                    snapshot.stage != 1
                    or _runtime_loadout_byte(snapshot) != args.expected_loadout_byte
                ):
                    termination_reason = "external-replay-header-scope-mismatch"
                    exit_code = 2
                    resume()
                    break
                recorder = CorpusRecorder(
                    args.corpus_root,
                    RunMetadata(
                        code_commit=_code_commit(args.repository),
                        executable_sha256=TARGET_SHA256,
                        native_kernel_sha256=_sha256(kernel.path),
                        input_backend="original-replay-manager-passive-v1",
                        difficulty=snapshot.difficulty,
                        character=snapshot.character,
                        shot_type=snapshot.shot_type,
                        stage=1,
                        online_contract={
                            "algorithm": "external-replay-passive-capture-v1",
                            "factual_state_schema": OFFLINE_FACT_SCHEMA,
                            "source_id": args.replay_source_id,
                            "source_sha256": args.replay_sha256,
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
                        expected_stages=tuple(range(1, 7)),
                    ),
                    max_run_bytes=int(args.max_corpus_gib * GIB),
                    deferred_compression=args.defer_corpus_compression,
                )
            elif scope != expected_scope:
                termination_reason = "external-replay-scope-changed"
                exit_code = 2
                resume()
                break
            if previous_snapshot is not None and snapshot.stage == previous_snapshot.stage:
                snapshot = replace(
                    snapshot,
                    lasers=track_motion(
                        previous_snapshot.lasers,
                        snapshot.lasers,
                        snapshot.frame - previous_snapshot.frame,
                    ),
                )
            observation_gap = (
                1
                if last_root is None or last_root[0] != snapshot.stage
                else max(0, snapshot.frame - last_root[1])
            )
            hit = physical_hit(previous_player_state, snapshot.player_state)
            hit_count += int(hit)
            bomb = _physical_bomb(snapshot)
            bomb_count += int(bomb)
            reason = (
                "external-replay-invalid-bomb"
                if bomb
                else "external-replay-physical-hit"
                if hit
                else "external-replay-passive"
            )
            evidence = FrameEvidence(
                phase_id=f"stage:{snapshot.stage}",
                current_action=core_action_from_input(snapshot.input_mask).name,
                shield_actions=(),
                baseline_action=None,
                locally_admissible_actions=(),
                proposed_action=None,
                published_action=None,
                behavior_probability=1.0,
                behavior_probabilities=(),
                policy_id=f"external-replay:{args.replay_source_id}",
                policy_generation=0,
                policy_sha256=args.replay_sha256,
                capture_ms=capture_ms,
                solve_ms=0.0,
                reason=reason,
                capture_attempts=snapshot.capture_attempts,
                observation_gap=observation_gap,
                snapshot_tier=CONTROL_CAPTURE_TIER,
            )
            assert recorder is not None
            try:
                recorder.record(snapshot, evidence)
            except CorpusError as error:
                termination_reason = f"external-replay-corpus-stop:{error}"
                exit_code = 11 if bomb else 2
                resume()
                break
            last_root = root
            last_stage = snapshot.stage
            previous_snapshot = snapshot
            previous_player_state = snapshot.player_state
            emit(
                {
                    "time": time.time(),
                    "run_id": recorder.run_id,
                    "frame": snapshot.frame,
                    "stage": snapshot.stage,
                    "x": snapshot.x,
                    "y": snapshot.y,
                    "bullets": snapshot.live_bullet_count,
                    "lasers": snapshot.laser_count,
                    "reason": reason,
                    "capture_ms": capture_ms,
                }
            )
            resume()
            if bomb:
                termination_reason = "external-replay-invalid-bomb"
                exit_code = 11
                break
        else:
            termination_reason = "external-replay-time-limit"
            exit_code = 21
    finally:
        resume()
        if trace is not None:
            trace.close()
        try:
            if keyboard is not None:
                keyboard.release_all()
        finally:
            try:
                if recorder is not None:
                    corpus_path = recorder.close(
                        {
                            "termination_reason": (
                                "route-complete" if route_complete else termination_reason
                            ),
                            "capture_termination_reason": termination_reason,
                            "stage_completed": route_complete,
                            "controller_exit_code": exit_code,
                            "physical_hits": hit_count,
                            "bombs": bomb_count,
                            "capture_failures": capture_failure_count,
                            "infrastructure_failures": int(exit_code == 2),
                            "policy_failures": 0,
                            "policy_last_error": None,
                            "external_replay_source_id": args.replay_source_id,
                            "external_replay_sha256": args.replay_sha256,
                            "external_replay_wine_verified": bool(
                                route_complete and hit_count == 0 and bomb_count == 0
                            ),
                            "elapsed_wall_seconds": time.monotonic() - started,
                        }
                    )
            finally:
                try:
                    if activity is not None:
                        activity.release()
                finally:
                    try:
                        if bridge is not None:
                            bridge.close()
                    finally:
                        try:
                            if args.stop_game and process.kernel32.WaitForSingleObject(
                                process.handle, 0
                            ) != 0:
                                process.terminate()
                        finally:
                            process.close()
        print(
            f"external replay {args.replay_source_id}: {termination_reason}; "
            f"physical_hits={hit_count}; bombs={bomb_count}; corpus={corpus_path}",
            flush=True,
        )
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", required=True)
    parser.add_argument("--game-executable-name", default="東方紅魔郷.exe")
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--replay-source-id", required=True)
    parser.add_argument("--replay-sha256", required=True)
    parser.add_argument(
        "--expected-loadout-byte", type=int, choices=range(4), required=True
    )
    parser.add_argument("--expected-difficulty", type=int, choices=range(4), default=3)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--max-corpus-gib", type=float, default=4.0)
    parser.add_argument("--defer-corpus-compression", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--armed", action="store_true", required=True)
    parser.add_argument("--stop-game", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.seconds < 0.0 or args.max_corpus_gib <= 0.0:
        parser.error("time and corpus bounds are invalid")
    args.repository = repository
    return args


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
