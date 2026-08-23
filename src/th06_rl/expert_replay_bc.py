"""Causal, portable features for the first expert-replay imitation gate."""

from __future__ import annotations

from collections import Counter
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Iterable

import numpy as np

from .actions import ACTION_NAMES
from .corpus import OBJECT_SCHEMA, expand_compact
from .episode_dataset import (
    EpisodeDatasetError,
    _episode_contract,
    _iter_episode_links,
    _rows,
    _stream_paths,
)
from .retail import native
from .retail.hazards.geometry import signed_clearance
from .retail.hazards.lasers import signed_laser_clearance
from .retail.model import Bullet, EnemyBody, Laser
from .th06.observed_lasers import LaserRect
from .th06.source import SHIELD_HORIZON, lower_observed_hazards


FEATURE_SCHEMA = "th06-rl-expert-replay-bc-features-v1"
FEATURE_ARTIFACT_SCHEMA = "th06-rl-expert-replay-bc-feature-artifact-v2"
SECTORS = 8
ACTION_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}
_BULLET_FIELDS = tuple(field.name for field in dataclasses.fields(Bullet))

_BASE_FEATURE_NAMES = (
    "player_x",
    "player_y",
    "player_dx",
    "player_dy",
    "player_half_width",
    "player_half_height",
    "normal_speed",
    "focus_speed",
    "normal_diagonal_speed",
    "focus_diagonal_speed",
    "power",
    "lives_remaining",
    "bombs_remaining",
    "extra_lives",
    "player_alive",
    "player_spawning",
    "player_dead",
    "player_invulnerable",
    "boss_life",
    "bullet_count",
    "laser_count",
    "enemy_count",
    "item_count",
)
_SECTOR_FEATURE_NAMES = tuple(
    name
    for sector in range(SECTORS)
    for name in (
        f"bullet_sector_{sector}_count",
        f"bullet_sector_{sector}_nearest",
        f"bullet_sector_{sector}_mean_vx",
        f"bullet_sector_{sector}_mean_vy",
        f"enemy_sector_{sector}_count",
        f"enemy_sector_{sector}_nearest",
        f"enemy_sector_{sector}_mean_vx",
        f"enemy_sector_{sector}_mean_vy",
        f"item_sector_{sector}_count",
        f"item_sector_{sector}_nearest",
    )
)
_ACTION_FEATURE_NAMES = tuple(f"current_action_{name}" for name in ACTION_NAMES)
_AABB_FIELDS = ("relative_x", "relative_y", "half_width", "half_height", "clearance")
_LASER_FIELDS = (
    "relative_x",
    "relative_y",
    "cos_angle",
    "sin_angle",
    "center_offset",
    "length",
    "half_width",
    "clearance",
)


def _moment_names(kind: str, frame: int, fields: tuple[str, ...]) -> tuple[str, ...]:
    return (
        f"{kind}_f{frame}_count",
        *(
            f"{kind}_f{frame}_{stat}_{field}"
            for stat in ("mean", "minimum", "maximum")
            for field in fields
        ),
    )


FEATURE_NAMES = (
    *_BASE_FEATURE_NAMES,
    *_SECTOR_FEATURE_NAMES,
    *_ACTION_FEATURE_NAMES,
    *(
        name
        for frame in range(1, SHIELD_HORIZON + 1)
        for name in (
            *_moment_names("aabb", frame, _AABB_FIELDS),
            *_moment_names("laser", frame, _LASER_FIELDS),
        )
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object_index(run_dir: Path, manifest: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for row in _rows(_stream_paths(run_dir, manifest, "objects")):
        object_id = row.get("object_id")
        if (
            row.get("schema_version") != OBJECT_SCHEMA
            or not isinstance(object_id, str)
            or object_id in result
            or "payload" not in row
        ):
            raise EpisodeDatasetError("expert replay object stream is malformed")
        result[object_id] = row["payload"]
    return result


def _decode_bullets(snapshot: dict[str, object]) -> tuple[Bullet, ...]:
    payload = snapshot.get("raw_bullet_tails", b"")
    if not payload:
        rows = snapshot.get("bullets", ())
        if not isinstance(rows, list):
            raise EpisodeDatasetError("expert replay bullets are malformed")
        try:
            return tuple(Bullet(**row) for row in rows if isinstance(row, dict))
        except (TypeError, ValueError) as error:
            raise EpisodeDatasetError("expert replay bullet row is invalid") from error
    if not isinstance(payload, bytes):
        raise EpisodeDatasetError("expert replay packed bullets are not bytes")
    dimensions: dict[int, tuple[float, float]] = {}
    for row in snapshot.get("bullet_sprite_dimensions", ()):  # type: ignore[union-attr]
        if not isinstance(row, list) or len(row) != 3:
            raise EpisodeDatasetError("expert replay bullet dimensions are malformed")
        pointer = int(row[0])
        if pointer in dimensions:
            raise EpisodeDatasetError("expert replay bullet dimension is duplicated")
        dimensions[pointer] = (float(row[1]), float(row[2]))
    tail_size = native.BULLET_STRIDE - native.BULLET_SIZE_OFFSET
    record_size = 6 + tail_size
    if len(payload) % record_size:
        raise EpisodeDatasetError("expert replay packed bullets are truncated")
    bullets = []
    for offset in range(0, len(payload), record_size):
        slot, sprite_pointer = struct.unpack_from("<HI", payload, offset)
        bullet = native._decode_bullet_tail(
            payload[offset + 6 : offset + record_size],
            slot,
            dimensions.get(sprite_pointer),
        )
        if bullet is not None and bullet.state != 5:
            bullets.append(bullet)
    return tuple(bullets)


def _decode_enemies(snapshot: dict[str, object]) -> tuple[EnemyBody, ...]:
    rows = snapshot.get("enemies", ())
    if not isinstance(rows, list):
        raise EpisodeDatasetError("expert replay enemies are malformed")
    try:
        return tuple(EnemyBody(**row) for row in rows if isinstance(row, dict))
    except (TypeError, ValueError) as error:
        raise EpisodeDatasetError("expert replay enemy row is invalid") from error


def _decode_lasers(
    snapshot: dict[str, object],
    previous: dict[int, Laser] | None,
    contiguous: bool,
) -> tuple[Laser, ...]:
    rows = snapshot.get("lasers", ())
    if not isinstance(rows, list):
        raise EpisodeDatasetError("expert replay lasers are malformed")
    lasers = []
    for unresolved in rows:
        if not isinstance(unresolved, dict):
            raise EpisodeDatasetError("expert replay laser row is invalid")
        row = dict(unresolved)
        row["angular_velocity"] = 0.0
        row["motion_known"] = False
        try:
            laser = Laser(**row)
        except (TypeError, ValueError) as error:
            raise EpisodeDatasetError("expert replay laser row is invalid") from error
        prior = previous.get(laser.slot) if contiguous and previous is not None else None
        if prior is not None:
            angle_delta = math.remainder(laser.angle - prior.angle, math.tau)
            laser = dataclasses.replace(
                laser,
                angular_velocity=angle_delta,
                motion_known=True,
            )
        lasers.append(laser)
    return tuple(lasers)


def _sector(x: float, y: float) -> int:
    angle = math.atan2(y, x)
    return int(math.floor((angle + math.pi) * SECTORS / math.tau)) % SECTORS


def _sector_summary(
    player_x: float,
    player_y: float,
    bullets: tuple[Bullet, ...],
    enemies: tuple[EnemyBody, ...],
    items: list[dict[str, object]],
) -> list[float]:
    bullet_rows: list[list[tuple[float, float, float]]] = [[] for _ in range(SECTORS)]
    enemy_rows: list[list[tuple[float, float, float]]] = [[] for _ in range(SECTORS)]
    item_rows: list[list[float]] = [[] for _ in range(SECTORS)]
    for bullet in bullets:
        dx, dy = bullet.x - player_x, bullet.y - player_y
        bullet_rows[_sector(dx, dy)].append((math.hypot(dx, dy), bullet.vx, bullet.vy))
    for enemy in enemies:
        dx, dy = enemy.x - player_x, enemy.y - player_y
        enemy_rows[_sector(dx, dy)].append(
            (math.hypot(dx, dy), enemy.velocity_x, enemy.velocity_y)
        )
    for item in items:
        try:
            dx = float(item["x"]) - player_x
            dy = float(item["y"]) - player_y
        except (KeyError, TypeError, ValueError) as error:
            raise EpisodeDatasetError("expert replay item row is invalid") from error
        item_rows[_sector(dx, dy)].append(math.hypot(dx, dy))
    result = []
    for bullet_group, enemy_group, item_group in zip(
        bullet_rows, enemy_rows, item_rows, strict=True
    ):
        result.extend((
            math.log1p(len(bullet_group)) / math.log1p(640.0),
            min((row[0] for row in bullet_group), default=512.0) / 512.0,
            float(np.mean([row[1] for row in bullet_group])) / 8.0
            if bullet_group else 0.0,
            float(np.mean([row[2] for row in bullet_group])) / 8.0
            if bullet_group else 0.0,
            math.log1p(len(enemy_group)) / math.log1p(256.0),
            min((row[0] for row in enemy_group), default=512.0) / 512.0,
            float(np.mean([row[1] for row in enemy_group])) / 8.0
            if enemy_group else 0.0,
            float(np.mean([row[2] for row in enemy_group])) / 8.0
            if enemy_group else 0.0,
            math.log1p(len(item_group)) / math.log1p(512.0),
            min(item_group, default=512.0) / 512.0,
        ))
    return result


def _moments(rows: list[tuple[float, ...]], width: int, count_scale: int) -> list[float]:
    if not rows:
        return [0.0] * (1 + 3 * width)
    values = np.asarray(rows, dtype=np.float64)
    if values.shape != (len(rows), width) or not np.all(np.isfinite(values)):
        raise EpisodeDatasetError("expert replay hazard moments are malformed")
    return [
        math.log1p(len(rows)) / math.log1p(float(count_scale)),
        *values.mean(axis=0).tolist(),
        *values.min(axis=0).tolist(),
        *values.max(axis=0).tolist(),
    ]


def _feature_vector(
    snapshot: dict[str, object],
    action: str,
    previous_snapshot: dict[str, object] | None,
    previous_lasers: dict[int, Laser] | None,
    contiguous: bool,
) -> tuple[np.ndarray, dict[str, int], dict[int, Laser]]:
    try:
        player_x = float(snapshot["x"])
        player_y = float(snapshot["y"])
        half_width = float(snapshot["half_width"])
        half_height = float(snapshot["half_height"])
        player_state = int(snapshot["player_state"])
    except (KeyError, TypeError, ValueError) as error:
        raise EpisodeDatasetError("expert replay player root is malformed") from error
    if action not in ACTION_INDEX or player_state not in range(4):
        raise EpisodeDatasetError("expert replay player action/state is invalid")
    bullets = _decode_bullets(snapshot)
    enemies = _decode_enemies(snapshot)
    lasers = _decode_lasers(snapshot, previous_lasers, contiguous)
    items = snapshot.get("item_states", ())
    if not isinstance(items, list):
        raise EpisodeDatasetError("expert replay items are malformed")
    prior_x = float(previous_snapshot["x"]) if contiguous and previous_snapshot else player_x
    prior_y = float(previous_snapshot["y"]) if contiguous and previous_snapshot else player_y
    boss_life = snapshot.get("boss_life")
    boss_life_value = max(0.0, float(boss_life)) if boss_life is not None else 0.0
    vector = [
        (player_x - 192.0) / 192.0,
        (player_y - 224.0) / 224.0,
        (player_x - prior_x) / 4.0,
        (player_y - prior_y) / 4.0,
        half_width / 8.0,
        half_height / 8.0,
        float(snapshot["normal_speed"]) / 4.0,
        float(snapshot["focus_speed"]) / 4.0,
        float(snapshot["normal_diagonal_speed"]) / 4.0,
        float(snapshot["focus_diagonal_speed"]) / 4.0,
        float(snapshot["current_power"]) / 128.0,
        float(snapshot["lives_remaining"]) / 8.0,
        float(snapshot["bombs_remaining"]) / 8.0,
        float(snapshot["extra_lives"]) / 8.0,
        *(float(player_state == state) for state in range(4)),
        math.log1p(boss_life_value) / math.log1p(100000.0),
        math.log1p(len(bullets)) / math.log1p(640.0),
        math.log1p(len(lasers)) / math.log1p(64.0),
        math.log1p(len(enemies)) / math.log1p(256.0),
        math.log1p(len(items)) / math.log1p(512.0),
        *_sector_summary(player_x, player_y, bullets, enemies, items),
        *(float(index == ACTION_INDEX[action]) for index in range(len(ACTION_NAMES))),
    ]
    view = SimpleNamespace(
        x=player_x,
        y=player_y,
        half_width=half_width,
        half_height=half_height,
        normal_speed=float(snapshot["normal_speed"]),
        focus_speed=float(snapshot["focus_speed"]),
        normal_diagonal_speed=float(snapshot["normal_diagonal_speed"]),
        focus_diagonal_speed=float(snapshot["focus_diagonal_speed"]),
        bullets=bullets,
        lasers=lasers,
        enemies=enemies,
    )
    projection = lower_observed_hazards(view, SHIELD_HORIZON)
    maxima = {"aabbs": 0, "lasers": 0}
    for aabbs, laser_rows in zip(
        projection.hazards.aabb_frames,
        projection.hazards.laser_frames,
        strict=True,
    ):
        maxima["aabbs"] = max(maxima["aabbs"], len(aabbs))
        maxima["lasers"] = max(maxima["lasers"], len(laser_rows))
        aabb_values = []
        for hazard in aabbs:
            box = (hazard.left, hazard.top, hazard.right, hazard.bottom)
            aabb_values.append((
                ((hazard.left + hazard.right) * 0.5 - player_x) / 384.0,
                ((hazard.top + hazard.bottom) * 0.5 - player_y) / 448.0,
                (hazard.right - hazard.left) * 0.5 / 64.0,
                (hazard.bottom - hazard.top) * 0.5 / 64.0,
                max(-1.0, min(4.0, signed_clearance(
                    player_x, player_y, half_width, half_height, box
                ) / 128.0)),
            ))
        vector.extend(_moments(aabb_values, len(_AABB_FIELDS), 640))
        laser_values = []
        for hazard in laser_rows:
            laser_hazard = LaserRect(
                hazard.origin_x,
                hazard.origin_y,
                hazard.angle,
                hazard.center_offset,
                hazard.size_x,
                hazard.size_y,
            )
            laser_values.append((
                (hazard.origin_x - player_x) / 384.0,
                (hazard.origin_y - player_y) / 448.0,
                math.cos(hazard.angle),
                math.sin(hazard.angle),
                hazard.center_offset / 512.0,
                hazard.size_x / 512.0,
                hazard.size_y / 64.0,
                max(-1.0, min(4.0, signed_laser_clearance(
                    player_x, player_y, half_width, half_height, laser_hazard
                ) / 128.0)),
            ))
        vector.extend(_moments(laser_values, len(_LASER_FIELDS), 64))
    result = np.asarray(vector, dtype=np.float32)
    if result.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(result)):
        raise EpisodeDatasetError("expert replay feature vector is malformed")
    return result, maxima, {laser.slot: laser for laser in lasers if laser.slot >= 0}


def build_feature_episode(run_dir: Path) -> dict[str, object]:
    """Build one in-memory feature episode without crossing factual gaps."""
    run_dir, manifest, metadata, schemas = _episode_contract(run_dir)
    contract = metadata.get("online_contract")
    outcome = manifest.get("run_outcome")
    if (
        metadata.get("input_backend") != "original-replay-manager-passive-v1"
        or not isinstance(contract, dict)
        or contract.get("battle_input_publication") is not False
        or contract.get("time_stopped_root_handling")
        != "omitted-as-observation-gap-no-completion-witness-v1"
        or not isinstance(outcome, dict)
        or outcome.get("external_replay_wine_verified") is not True
        or int(outcome.get("physical_hits", -1)) != 0
        or int(outcome.get("bombs", -1)) != 0
    ):
        raise EpisodeDatasetError("episode is not admitted expert replay occupancy")
    objects = _object_index(run_dir, manifest)
    features = []
    current_actions = []
    target_actions = []
    segments = []
    segment = -1
    previous_snapshot: dict[str, object] | None = None
    previous_lasers: dict[int, Laser] | None = None
    previous_stage: int | None = None
    prior_row_was_eligible = False
    maxima = {"aabbs": 0, "lasers": 0}
    for before, transition, after in _iter_episode_links(run_dir):
        expanded = expand_compact(before.snapshot, objects)
        if not isinstance(expanded, dict):
            raise EpisodeDatasetError("expert replay snapshot expansion failed")
        current_action = str(before.decision.get("current_action", ""))
        target_action = transition.sampled_action
        gap_to_current = int(before.decision.get("observation_gap", 0))
        contiguous_history = (
            previous_snapshot is not None
            and previous_stage == before.stage
            and gap_to_current == 1
            and prior_row_was_eligible
        )
        target_gap = int(transition.outcome.get("observation_gap", 0))
        eligible = (
            target_action in ACTION_INDEX
            and transition.executed_action == target_action
            and str(after.decision.get("current_action", "")) == target_action
            and target_gap == 1
            and not bool(transition.outcome.get("phase_changed"))
            and before.stage == after.stage
        )
        vector, root_maxima, current_lasers = _feature_vector(
            expanded,
            current_action,
            previous_snapshot,
            previous_lasers,
            contiguous_history,
        )
        for name in maxima:
            maxima[name] = max(maxima[name], root_maxima[name])
        if eligible:
            if not contiguous_history:
                segment += 1
            features.append(vector)
            current_actions.append(ACTION_INDEX[current_action])
            target_actions.append(ACTION_INDEX[str(target_action)])
            segments.append(segment)
        previous_snapshot = expanded
        previous_lasers = current_lasers
        previous_stage = before.stage
        prior_row_was_eligible = eligible
    feature_array = np.asarray(features, dtype=np.float32)
    current_array = np.asarray(current_actions, dtype=np.uint8)
    target_array = np.asarray(target_actions, dtype=np.uint8)
    segment_array = np.asarray(segments, dtype=np.int32)
    rows = len(features)
    if (
        rows == 0
        or feature_array.shape != (rows, len(FEATURE_NAMES))
        or not (
            current_array.shape == target_array.shape == segment_array.shape
        )
        or current_array.shape != (rows,)
        or np.any(current_array >= len(ACTION_NAMES))
        or np.any(target_array >= len(ACTION_NAMES))
        or not np.all(np.isfinite(feature_array))
    ):
        raise EpisodeDatasetError("expert replay feature episode is malformed")
    source_id = str(contract.get("source_id", ""))
    source_sha256 = str(contract.get("source_sha256", ""))
    return {
        "features": feature_array,
        "current_actions": current_array,
        "target_actions": target_array,
        "segments": segment_array,
        "manifest": {
            "schema": FEATURE_ARTIFACT_SCHEMA,
            "feature_schema": FEATURE_SCHEMA,
            "feature_names": list(FEATURE_NAMES),
            "source_id": source_id,
            "source_sha256": source_sha256,
            "run_id": str(manifest.get("run_id", "")),
            "run_sha256": _sha256(run_dir / "run.json"),
            "corpus_manifest_sha256": _sha256(run_dir / "manifest.json"),
            "frame_schema": schemas.get("frame"),
            "transition_schema": schemas.get("transition"),
            "rows": rows,
            "segments": int(segment_array[-1]) + 1,
            "action_changes": int(np.count_nonzero(current_array != target_array)),
            "current_action_counts": dict(sorted(Counter(
                ACTION_NAMES[int(value)] for value in current_array
            ).items())),
            "target_action_counts": dict(sorted(Counter(
                ACTION_NAMES[int(value)] for value in target_array
            ).items())),
            "maximum_projected_aabbs_per_frame": maxima["aabbs"],
            "maximum_projected_lasers_per_frame": maxima["lasers"],
            "forbidden_actor_fields": [
                "stage",
                "absolute_frame",
                "boss_or_spell_identity",
                "ECL_or_source_address",
                "RNG",
                "replay_or_run_identity",
                "future_facts",
            ],
        },
    }


def _paired_admission(
    run_dir: Path,
    differential_path: Path,
    canonical_side: str,
) -> dict[str, object]:
    differential_path = differential_path.resolve()
    differential = json.loads(differential_path.read_text(encoding="utf-8"))
    if (
        not isinstance(differential, dict)
        or differential.get("schema")
        != "th06-rl-original-wine-replay-differential-v3"
        or differential.get("passes") is not True
        or canonical_side not in ("left", "right")
    ):
        raise EpisodeDatasetError("expert replay paired admission did not pass v3")
    side = differential.get(canonical_side)
    paired_side = differential.get("right" if canonical_side == "left" else "left")
    if (
        not isinstance(side, dict)
        or not isinstance(side.get("path"), str)
        or not isinstance(side.get("sha256"), str)
        or not isinstance(paired_side, dict)
        or not isinstance(paired_side.get("sha256"), str)
    ):
        raise EpisodeDatasetError("expert replay paired admission side is malformed")
    report_path = Path(str(side["path"])).resolve()
    if not report_path.is_file() or _sha256(report_path) != side.get("sha256"):
        raise EpisodeDatasetError("expert replay paired admission report digest differs")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    audits = report.get("corpus_audits") if isinstance(report, dict) else None
    matching_audits = [
        row for row in audits or ()
        if isinstance(row, dict) and row.get("run_id") == run_dir.resolve().name
    ]
    if (
        report.get("schema") != "th06-rl-original-wine-replay-import-v1"
        or report.get("wine_verification_admitted") is not True
        or report.get("repository_worktree_clean") is not True
        or report.get("source_id") != differential.get("source_id")
        or report.get("source_sha256") != differential.get("source_sha256")
        or len(matching_audits) != 1
        or matching_audits[0].get("returncode") != 0
        or matching_audits[0].get("error") is not None
        or matching_audits[0].get("integrity_errors") != []
        or matching_audits[0].get("physical_hits") != 0
        or matching_audits[0].get("bomb_events") != 0
    ):
        raise EpisodeDatasetError("expert replay canonical report is not admitted")
    return {
        "schema": str(differential["schema"]),
        "differential_path": str(differential_path),
        "differential_sha256": _sha256(differential_path),
        "canonical_side": canonical_side,
        "canonical_report_path": str(report_path),
        "canonical_report_sha256": str(side["sha256"]),
        "paired_report_sha256": str(paired_side["sha256"]),
        "physical_projection": str(differential.get("physical_projection", "")),
    }


def write_feature_episode(
    run_dir: Path,
    output_dir: Path,
    *,
    admission_differential: Path | None,
    canonical_side: str = "left",
    development_smoke: bool = False,
) -> dict[str, object]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"feature output already exists: {output_dir}")
    if admission_differential is None and not development_smoke:
        raise EpisodeDatasetError(
            "formal expert replay features require a passing paired differential"
        )
    result = build_feature_episode(run_dir)
    output_dir.mkdir(parents=True)
    np.save(output_dir / "features.npy", result["features"], allow_pickle=False)
    np.save(
        output_dir / "current-actions.npy",
        result["current_actions"],
        allow_pickle=False,
    )
    np.save(
        output_dir / "target-actions.npy",
        result["target_actions"],
        allow_pickle=False,
    )
    np.save(output_dir / "segments.npy", result["segments"], allow_pickle=False)
    manifest = dict(result["manifest"])
    manifest["evidence_eligible"] = not development_smoke
    manifest["paired_admission"] = (
        _paired_admission(run_dir, admission_differential, canonical_side)
        if admission_differential is not None
        else None
    )
    manifest["arrays"] = {
        name: {
            "sha256": _sha256(output_dir / name),
            "bytes": (output_dir / name).stat().st_size,
        }
        for name in (
            "features.npy",
            "current-actions.npy",
            "target-actions.npy",
            "segments.npy",
        )
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def segment_slices(segments: np.ndarray) -> tuple[slice, ...]:
    """Return exact contiguous causal segments from a feature artifact."""
    if segments.ndim != 1 or not np.issubdtype(segments.dtype, np.integer):
        raise ValueError("expert replay segment array is malformed")
    if len(segments) == 0:
        return ()
    boundaries = np.flatnonzero(segments[1:] != segments[:-1]) + 1
    starts = np.concatenate((np.asarray([0]), boundaries))
    stops = np.concatenate((boundaries, np.asarray([len(segments)])))
    if np.any(segments[1:] < segments[:-1]):
        raise ValueError("expert replay segment IDs are not monotone")
    return tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops, strict=True))


def feature_artifact_inventory(paths: Iterable[Path]) -> tuple[dict[str, object], ...]:
    inventory = []
    for unresolved in paths:
        path = Path(unresolved).resolve()
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != FEATURE_ARTIFACT_SCHEMA
            or manifest.get("feature_schema") != FEATURE_SCHEMA
            or manifest.get("feature_names") != list(FEATURE_NAMES)
            or manifest.get("evidence_eligible") is not True
        ):
            raise ValueError(f"feature artifact contract differs: {path}")
        admission = manifest.get("paired_admission")
        if (
            not isinstance(admission, dict)
            or admission.get("schema")
            != "th06-rl-original-wine-replay-differential-v3"
            or admission.get("canonical_side") != "left"
            or admission.get("physical_projection")
            != "portable-instantiated-physical-observation-v1"
            or any(
                not isinstance(admission.get(name), str)
                or len(str(admission[name])) != 64
                for name in (
                    "differential_sha256",
                    "canonical_report_sha256",
                    "paired_report_sha256",
                )
            )
        ):
            raise ValueError(f"feature paired admission differs: {path}")
        for name, declaration in (manifest.get("arrays") or {}).items():
            array_path = path / str(name)
            if (
                not isinstance(declaration, dict)
                or not array_path.is_file()
                or _sha256(array_path) != declaration.get("sha256")
                or array_path.stat().st_size != int(declaration.get("bytes", -1))
            ):
                raise ValueError(f"feature array digest differs: {array_path}")
        inventory.append({**manifest, "path": str(path), "manifest_sha256": _sha256(manifest_path)})
    return tuple(inventory)
