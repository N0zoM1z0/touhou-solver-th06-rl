#!/usr/bin/env python3
"""Compare shared factual roots from two admitted passive Wine playbacks."""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Iterator

from th06_rl.corpus import FRAME_SCHEMA, expand_compact
from th06_rl.retail import native
from th06_rl.retail.model import Bullet
from th06_rl.retail.model import action_from_input


SCHEMA = "th06-rl-original-wine-replay-differential-v3"
REPORT_SCHEMA = "th06-rl-original-wine-replay-import-v1"
MIN_SHARED_ROOT_FRACTION = 0.99
MIN_SHARED_ACTION_CHANGE_FRACTION = 0.98
IDENTITY_FIELDS = (
    "source_id",
    "source_sha256",
    "manifest_sha256",
    "repository_commit",
    "retail_sha256",
    "native_sha256",
    "windows_python_sha256",
    "configured_game_config_sha256",
    "wine_version",
)
# The admission projection is positive and actor-portable. Raw ECL, RNG,
# source-record, address, timeline, replay-identity, and capture-scheduling
# facts remain in the forensic hash but cannot accidentally become policy
# observations or physical admission criteria.
_PORTABLE_SCALAR_FIELDS = (
    "player_state",
    "x",
    "y",
    "half_width",
    "half_height",
    "normal_speed",
    "focus_speed",
    "normal_diagonal_speed",
    "focus_diagonal_speed",
    "frame_multiplier",
    "live_bullet_count",
    "laser_count",
    "in_menu",
    "time_stopped",
    "replay_or_demo",
    "bomb_active",
    "spell_active",
    "rank",
    "subrank",
    "max_rank",
    "min_rank",
    "current_power",
    "lives_remaining",
    "boss_life",
    "item_next_index",
    "item_active_upper_bound",
    "gui_score",
    "score",
    "next_score_increment",
    "high_score",
    "graze_in_stage",
    "graze_total",
    "deaths",
    "bombs_used",
    "spellcards_captured",
    "point_items_collected_in_stage",
    "point_items_collected",
    "power_item_count_for_score",
    "bombs_remaining",
    "extra_lives",
)
_PORTABLE_STRUCTURED_FIELDS = (
    "enemies",
    "player_attack",
    "item_states",
)
_FORENSIC_NORMALIZATION_FIELDS = frozenset({
    "capture_attempts",
    "bullet_read_retries",
    "lasers",
})
_ACTION_WITNESS_FIELDS = frozenset({
    "input_mask",
    "replay_frame_id",
    "replay_input_frame",
    "replay_input_mask",
})
_MAX_COUNTEREXAMPLES = 32
_BULLET_FIELDS = tuple(field.name for field in dataclasses.fields(Bullet))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Wine replay report is not an object: {path}")
    return value


def _sole_audit(report: dict[str, Any], label: str, errors: list[str]) -> Any:
    audits = report.get("corpus_audits")
    if not isinstance(audits, list) or len(audits) != 1:
        errors.append(f"{label}: expected exactly one corpus audit")
        return None
    audit = audits[0]
    if not isinstance(audit, dict):
        errors.append(f"{label}: corpus audit is malformed")
        return None
    digest = audit.get("normalized_factual_digest")
    if not isinstance(digest, dict) or not isinstance(digest.get("sha256"), str):
        errors.append(f"{label}: individual normalized factual digest is absent")
    return audit


def _sole_run_id(report: dict[str, Any], label: str, errors: list[str]) -> str | None:
    run_ids = (report.get("trace") or {}).get("run_ids")
    if not isinstance(run_ids, list) or len(run_ids) != 1 or not run_ids[0]:
        errors.append(f"{label}: report does not identify one physical episode")
        return None
    return str(run_ids[0])


def _run_dir(
    report: dict[str, Any],
    run_id: str | None,
    override: Path | None,
    label: str,
    errors: list[str],
) -> Path | None:
    if run_id is None:
        return None
    value = override
    if value is None and isinstance(report.get("corpus_root"), str):
        value = Path(str(report["corpus_root"])) / run_id
    if value is None:
        errors.append(f"{label}: corpus directory is not available")
        return None
    value = value.resolve()
    if not (value / "manifest.json").is_file():
        errors.append(f"{label}: corpus manifest is absent: {value}")
        return None
    return value


def _frame_rows(run_dir: Path) -> Iterator[dict[str, Any]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    shards = sorted(
        (
            row
            for row in manifest.get("shards", ())
            if isinstance(row, dict) and row.get("stream") == "frames"
        ),
        key=lambda row: (int(row.get("first_sequence", -1)), str(row.get("path"))),
    )
    if not shards:
        raise ValueError("corpus has no frame shards")
    for shard in shards:
        relative = str(shard.get("path", ""))
        path = run_dir / relative
        if Path(relative).name != relative or not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid frame shard path: {relative}")
        if _sha256(path) != shard.get("sha256"):
            raise ValueError(f"frame shard hash differs: {relative}")
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("frame row is not an object")
                yield row
                count += 1
        if count != int(shard.get("records", -1)):
            raise ValueError(f"frame shard count differs: {relative}")


def _object_index(run_dir: Path) -> dict[str, object]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    result: dict[str, object] = {}
    shards = sorted(
        (
            row
            for row in manifest.get("shards", ())
            if isinstance(row, dict) and row.get("stream") == "objects"
        ),
        key=lambda row: (int(row.get("first_sequence", -1)), str(row.get("path"))),
    )
    for shard in shards:
        relative = str(shard.get("path", ""))
        path = run_dir / relative
        if Path(relative).name != relative or not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid object shard path: {relative}")
        if _sha256(path) != shard.get("sha256"):
            raise ValueError(f"object shard hash differs: {relative}")
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("object_id"), str)
                    or row["object_id"] in result
                    or "payload" not in row
                ):
                    raise ValueError("object stream is malformed")
                result[row["object_id"]] = row["payload"]
                count += 1
        if count != int(shard.get("records", -1)):
            raise ValueError(f"object shard count differs: {relative}")
    return result


def _portable_bullets(snapshot: dict[str, Any]) -> list[object]:
    payload = snapshot.get("raw_bullet_tails", b"")
    if not payload:
        value = snapshot.get("bullets", [])
        if not isinstance(value, list):
            raise ValueError("portable bullet rows are malformed")
        return value
    if not isinstance(payload, bytes):
        raise ValueError("packed portable bullets are not bytes")
    dimensions = {}
    for row in snapshot.get("bullet_sprite_dimensions", ()):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("portable bullet dimensions are malformed")
        pointer, width, height = int(row[0]), float(row[1]), float(row[2])
        if pointer in dimensions:
            raise ValueError("portable bullet dimension pointer is duplicated")
        dimensions[pointer] = (width, height)
    tail_size = native.BULLET_STRIDE - native.BULLET_SIZE_OFFSET
    record_size = 6 + tail_size
    if len(payload) % record_size:
        raise ValueError("packed portable bullet rows are truncated")
    bullets = []
    for offset in range(0, len(payload), record_size):
        slot, sprite_pointer = struct.unpack_from("<HI", payload, offset)
        bullet = native._decode_bullet_tail(
            payload[offset + 6 : offset + record_size],
            slot,
            dimensions.get(sprite_pointer),
        )
        if bullet is not None and bullet.state != 5:
            bullets.append([getattr(bullet, name) for name in _BULLET_FIELDS])
    return bullets


def _portable_lasers(snapshot: dict[str, Any]) -> list[object]:
    value = snapshot.get("lasers", [])
    if not isinstance(value, list):
        raise ValueError("portable laser rows are malformed")
    result = []
    for row in value:
        if not isinstance(row, dict):
            raise ValueError("portable laser row is malformed")
        # These two fields are reconstructed from the preceding captured root
        # and therefore depend on host sampling gaps rather than current Wine
        # state. Every remaining Laser field is a current instantiated fact.
        result.append({
            name: item
            for name, item in row.items()
            if name not in {"angular_velocity", "motion_known"}
        })
    return result


def _portable_physical_projection(
    snapshot: dict[str, Any], objects: dict[str, object]
) -> dict[str, Any]:
    expanded = expand_compact(snapshot, objects)
    if not isinstance(expanded, dict):
        raise ValueError("expanded replay snapshot is not an object")
    result = {
        name: expanded[name]
        for name in _PORTABLE_SCALAR_FIELDS
        if name in expanded
    }
    for name in _PORTABLE_STRUCTURED_FIELDS:
        if name in expanded:
            result[name] = expanded[name]
    result["bullets"] = _portable_bullets(expanded)
    result["lasers"] = _portable_lasers(expanded)
    return result


def _root_rows(
    run_dir: Path,
) -> Iterator[tuple[tuple[int, int], dict[str, Any], bool]]:
    """Yield validated roots in game order without retaining a whole corpus."""
    objects = _object_index(run_dir)
    expected_sequence = 0
    previous_key: tuple[int, int] | None = None
    previous_action: str | None = None
    for row in _frame_rows(run_dir):
        if row.get("schema_version") != FRAME_SCHEMA:
            raise ValueError(
                f"paired replay requires current frame schema {FRAME_SCHEMA}"
            )
        if int(row.get("sequence", -1)) != expected_sequence:
            raise ValueError("frame stream sequence is not contiguous")
        snapshot = row.get("snapshot")
        decision = row.get("decision")
        if not isinstance(snapshot, dict) or not isinstance(decision, dict):
            raise ValueError("frame lacks snapshot or decision")
        stage = int(snapshot.get("stage", -1))
        frame = int(snapshot.get("frame", -1))
        key = (stage, frame)
        input_mask = int(snapshot.get("input_mask", -1))
        replay_mask = int(snapshot.get("replay_input_mask", -1))
        action = str(decision.get("current_action", ""))
        if (
            stage not in range(1, 7)
            or frame < 0
            or (previous_key is not None and key <= previous_key)
            or replay_mask < 0
            or action_from_input(input_mask).name != action
            or replay_mask != input_mask & 0x01F7
        ):
            raise ValueError(f"invalid replay root at sequence {expected_sequence}")
        forensic = {
            name: value
            for name, value in snapshot.items()
            if name not in _FORENSIC_NORMALIZATION_FIELDS | _ACTION_WITNESS_FIELDS
        }
        changed = bool(
            previous_key == (stage, frame - 1)
            and previous_action is not None
            and previous_action != action
        )
        yield key, {
            "physical": _portable_physical_projection(snapshot, objects),
            "forensic": forensic,
            "action": action,
            "witness": tuple(
                int(snapshot.get(name, -1))
                for name in sorted(_ACTION_WITNESS_FIELDS)
            ),
        }, changed
        previous_key = key
        previous_action = action
        expected_sequence += 1
    if expected_sequence == 0:
        raise ValueError("corpus contains no replay roots")


def _compare_root_streams(left_dir: Path, right_dir: Path) -> dict[str, Any]:
    """Merge two complete ordered streams and compare every shared root."""
    left_iterator = iter(_root_rows(left_dir))
    right_iterator = iter(_root_rows(right_dir))
    left = next(left_iterator, None)
    right = next(right_iterator, None)
    left_roots = 0
    right_roots = 0
    shared_roots = 0
    left_only = 0
    right_only = 0
    physical_mismatches = 0
    forensic_mismatches = 0
    action_mismatches = 0
    observed_stages = set()
    left_changes = set()
    right_changes = set()
    physical_counterexamples = []
    forensic_counterexamples = []
    action_counterexamples = []
    while left is not None or right is not None:
        if right is None or (left is not None and left[0] < right[0]):
            key, _root, changed = left
            left_roots += 1
            left_only += 1
            if changed:
                left_changes.add(key)
            left = next(left_iterator, None)
            continue
        if left is None or right[0] < left[0]:
            key, _root, changed = right
            right_roots += 1
            right_only += 1
            if changed:
                right_changes.add(key)
            right = next(right_iterator, None)
            continue
        key = left[0]
        left_root, left_changed = left[1], left[2]
        right_root, right_changed = right[1], right[2]
        left_roots += 1
        right_roots += 1
        shared_roots += 1
        observed_stages.add(key[0])
        if left_changed:
            left_changes.add(key)
        if right_changed:
            right_changes.add(key)
        # Both sides have the same repository/schema identity, so decoded
        # field types are fixed. Direct structural equality is the same exact
        # comparison previously obtained by canonical JSON hashes, without
        # retaining or serializing every root in both complete episodes.
        if left_root["physical"] != right_root["physical"]:
            physical_mismatches += 1
            if len(physical_counterexamples) < _MAX_COUNTEREXAMPLES:
                physical_counterexamples.append({"stage": key[0], "frame": key[1]})
        if left_root["forensic"] != right_root["forensic"]:
            forensic_mismatches += 1
            if len(forensic_counterexamples) < _MAX_COUNTEREXAMPLES:
                forensic_counterexamples.append({"stage": key[0], "frame": key[1]})
        if (
            left_root["action"] != right_root["action"]
            or left_root["witness"] != right_root["witness"]
        ):
            action_mismatches += 1
            if len(action_counterexamples) < _MAX_COUNTEREXAMPLES:
                action_counterexamples.append({
                    "stage": key[0],
                    "frame": key[1],
                    "left_action": left_root["action"],
                    "right_action": right_root["action"],
                    "left_witness": list(left_root["witness"]),
                    "right_witness": list(right_root["witness"]),
                })
        left = next(left_iterator, None)
        right = next(right_iterator, None)
    smaller = min(left_roots, right_roots)
    smaller_changes = min(len(left_changes), len(right_changes))
    common_changes = left_changes & right_changes
    return {
        "left_roots": left_roots,
        "right_roots": right_roots,
        "shared_roots": shared_roots,
        "shared_root_fraction_of_smaller": shared_roots / smaller,
        "left_only_roots": left_only,
        "right_only_roots": right_only,
        "left_action_changes": len(left_changes),
        "right_action_changes": len(right_changes),
        "shared_action_changes": len(common_changes),
        "shared_action_change_fraction_of_smaller": (
            len(common_changes) / smaller_changes if smaller_changes else 0.0
        ),
        "observed_stages": sorted(observed_stages),
        "physical_mismatches": physical_mismatches,
        "forensic_snapshot_mismatches_diagnostic": forensic_mismatches,
        "action_witness_mismatches": action_mismatches,
        "physical_counterexamples": physical_counterexamples,
        "forensic_counterexamples_diagnostic": forensic_counterexamples,
        "action_witness_counterexamples": action_counterexamples,
    }


def compare_reports(
    left_path: Path,
    right_path: Path,
    *,
    left_run_dir: Path | None = None,
    right_run_dir: Path | None = None,
) -> dict[str, Any]:
    left_path = left_path.resolve()
    right_path = right_path.resolve()
    left = _load(left_path)
    right = _load(right_path)
    errors: list[str] = []
    if left_path == right_path:
        errors.append("the two report paths are identical")
    audits = {}
    for label, report in (("left", left), ("right", right)):
        if report.get("schema") != REPORT_SCHEMA:
            errors.append(f"{label}: report schema is not {REPORT_SCHEMA}")
        if report.get("wine_verification_admitted") is not True:
            errors.append(f"{label}: playback was not individually admitted")
        if report.get("authority") != "original-wine-verified-expert-occupancy":
            errors.append(f"{label}: original-Wine occupancy authority is absent")
        if report.get("repository_worktree_clean") is not True:
            errors.append(f"{label}: evidence did not use a clean worktree")
        if report.get("staged_slot_restored") is not True:
            errors.append(f"{label}: replay slot restoration did not pass")
        if report.get("leftover_prefix_processes") != []:
            errors.append(f"{label}: Wine prefix cleanup did not pass")
        audits[label] = _sole_audit(report, label, errors)
    identity_equal: dict[str, bool] = {}
    for field in IDENTITY_FIELDS:
        same = left.get(field) is not None and left.get(field) == right.get(field)
        identity_equal[field] = same
        if not same:
            errors.append(f"identity differs or is absent: {field}")
    left_run_id = _sole_run_id(left, "left", errors)
    right_run_id = _sole_run_id(right, "right", errors)
    distinct_episode_ids = bool(
        left_run_id and right_run_id and left_run_id != right_run_id
    )
    if not distinct_episode_ids:
        errors.append("reports do not identify two distinct physical episodes")
    left_dir = _run_dir(left, left_run_id, left_run_dir, "left", errors)
    right_dir = _run_dir(right, right_run_id, right_run_dir, "right", errors)
    root_comparison = None
    if left_dir is not None and right_dir is not None:
        try:
            root_comparison = _compare_root_streams(left_dir, right_dir)
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"paired root comparison failed: {error}")
    if root_comparison is not None:
        if root_comparison["observed_stages"] != list(range(1, 7)):
            errors.append("shared roots do not cover all six stages")
        if (
            root_comparison["shared_root_fraction_of_smaller"]
            < MIN_SHARED_ROOT_FRACTION
        ):
            errors.append("shared-root coverage is below the preregistered bound")
        if (
            root_comparison["shared_action_change_fraction_of_smaller"]
            < MIN_SHARED_ACTION_CHANGE_FRACTION
        ):
            errors.append("shared action-change coverage is below the preregistered bound")
        if root_comparison["physical_mismatches"]:
            errors.append("shared portable physical roots differ")
        if root_comparison["action_witness_mismatches"]:
            errors.append("shared replay action witnesses differ")
    left_digest = (audits.get("left") or {}).get("normalized_factual_digest")
    right_digest = (audits.get("right") or {}).get("normalized_factual_digest")
    exact_stream_digest_equal = bool(
        isinstance(left_digest, dict)
        and isinstance(right_digest, dict)
        and left_digest == right_digest
    )
    return {
        "schema": SCHEMA,
        "passes": not errors,
        "errors": errors,
        "thresholds": {
            "minimum_shared_root_fraction_of_smaller": MIN_SHARED_ROOT_FRACTION,
            "minimum_shared_action_change_fraction_of_smaller": (
                MIN_SHARED_ACTION_CHANGE_FRACTION
            ),
        },
        "physical_projection": "portable-instantiated-physical-observation-v1",
        "left": {"path": str(left_path), "sha256": _sha256(left_path)},
        "right": {"path": str(right_path), "sha256": _sha256(right_path)},
        "source_id": left.get("source_id"),
        "source_sha256": left.get("source_sha256"),
        "identity_equal": identity_equal,
        "distinct_episode_ids": distinct_episode_ids,
        "exact_whole_stream_digest_equal_diagnostic": exact_stream_digest_equal,
        "root_comparison": root_comparison,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_report", type=Path)
    parser.add_argument("right_report", type=Path)
    parser.add_argument("--left-run-dir", type=Path)
    parser.add_argument("--right-run-dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = compare_reports(
        args.left_report,
        args.right_report,
        left_run_dir=args.left_run_dir,
        right_run_dir=args.right_run_dir,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["passes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
