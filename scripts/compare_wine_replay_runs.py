#!/usr/bin/env python3
"""Compare two admitted passive Wine playbacks of one TH06 replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = "th06-rl-original-wine-replay-differential-v1"
REPORT_SCHEMA = "th06-rl-original-wine-replay-import-v1"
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


def _sole_digest(report: dict[str, Any], label: str, errors: list[str]) -> Any:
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
        errors.append(f"{label}: normalized factual/action digest is absent")
        return None
    return digest


def compare_reports(
    left_path: Path,
    right_path: Path,
) -> dict[str, Any]:
    left_path = left_path.resolve()
    right_path = right_path.resolve()
    left = _load(left_path)
    right = _load(right_path)
    errors: list[str] = []
    if left_path == right_path:
        errors.append("the two report paths are identical")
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
    identity_equal: dict[str, bool] = {}
    for field in IDENTITY_FIELDS:
        same = left.get(field) is not None and left.get(field) == right.get(field)
        identity_equal[field] = same
        if not same:
            errors.append(f"identity differs or is absent: {field}")
    left_digest = _sole_digest(left, "left", errors)
    right_digest = _sole_digest(right, "right", errors)
    digest_equal = bool(
        left_digest is not None
        and right_digest is not None
        and left_digest == right_digest
    )
    if not digest_equal:
        errors.append("normalized factual/action digests differ")
    left_run_ids = (left.get("trace") or {}).get("run_ids")
    right_run_ids = (right.get("trace") or {}).get("run_ids")
    distinct_episode_ids = bool(
        isinstance(left_run_ids, list)
        and len(left_run_ids) == 1
        and isinstance(right_run_ids, list)
        and len(right_run_ids) == 1
        and left_run_ids != right_run_ids
    )
    if not distinct_episode_ids:
        errors.append("reports do not identify two distinct physical episodes")
    return {
        "schema": SCHEMA,
        "passes": not errors,
        "errors": errors,
        "left": {"path": str(left_path), "sha256": _sha256(left_path)},
        "right": {"path": str(right_path), "sha256": _sha256(right_path)},
        "source_id": left.get("source_id"),
        "source_sha256": left.get("source_sha256"),
        "identity_equal": identity_equal,
        "distinct_episode_ids": distinct_episode_ids,
        "normalized_factual_action_digest_equal": digest_equal,
        "normalized_factual_action_digest": (
            left_digest if digest_equal else None
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_report", type=Path)
    parser.add_argument("right_report", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = compare_reports(args.left_report, args.right_report)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["passes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
