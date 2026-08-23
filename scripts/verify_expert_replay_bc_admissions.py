#!/usr/bin/env python3
"""Verify the tracked BC admission inventory against restored local assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from th06_rl.expert_replay_bc import feature_artifact_inventory


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object expected: {path}")
    return value


def verify(repository: Path, inventory_path: Path) -> dict[str, object]:
    inventory = _load(inventory_path)
    source_manifest = _load(repository / "config/th06_expert_replays.json")
    sources = {
        str(row["source_id"]): row
        for row in source_manifest.get("replays", ())
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    }
    rows = inventory.get("admissions")
    if (
        inventory.get("schema") != "th06-rl-expert-replay-bc-admissions-v1"
        or not isinstance(rows, list)
        or not rows
    ):
        raise ValueError("BC admission inventory is malformed")
    results = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("BC admission row is malformed")
        source_id = str(row.get("source_id", ""))
        source = sources.get(source_id)
        if source is None or source.get("sha256") != row.get("source_sha256"):
            raise ValueError(f"source provenance differs: {source_id}")
        for side_name in ("canonical", "paired"):
            side = row.get(side_name)
            if not isinstance(side, dict):
                raise ValueError(f"{source_id} {side_name} declaration is malformed")
            run_dir = repository / str(side.get("run_dir", ""))
            artifact_dir = repository / str(side.get("artifact_dir", ""))
            report_path = artifact_dir / "report.json"
            audit_path = artifact_dir / f"audit-{run_dir.name}.json"
            if (
                not (run_dir / "manifest.json").is_file()
                or not report_path.is_file()
                or not audit_path.is_file()
                or _sha256(report_path) != side.get("report_sha256")
                or _sha256(audit_path) != side.get("audit_sha256")
            ):
                raise ValueError(f"{source_id} {side_name} restored asset differs")
        differential = row.get("differential")
        feature = row.get("feature")
        if not isinstance(differential, dict) or not isinstance(feature, dict):
            raise ValueError(f"{source_id} derived declaration is malformed")
        differential_path = repository / str(differential.get("path", ""))
        feature_path = repository / str(feature.get("path", ""))
        differential_value = _load(differential_path)
        if (
            _sha256(differential_path) != differential.get("sha256")
            or differential_value.get("passes") is not True
            or differential_value.get("source_id") != source_id
            or (differential_value.get("left") or {}).get("sha256")
            != row["canonical"]["report_sha256"]
            or (differential_value.get("right") or {}).get("sha256")
            != row["paired"]["report_sha256"]
        ):
            raise ValueError(f"{source_id} paired differential differs")
        feature_manifest = feature_artifact_inventory([feature_path])[0]
        if (
            feature_manifest.get("manifest_sha256") != feature.get("manifest_sha256")
            or feature_manifest.get("source_id") != source_id
            or feature_manifest.get("rows") != feature.get("rows")
            or feature_manifest.get("segments") != feature.get("segments")
            or feature_manifest.get("action_changes") != feature.get("action_changes")
            or feature_manifest["paired_admission"].get("differential_sha256")
            != differential.get("sha256")
        ):
            raise ValueError(f"{source_id} feature artifact differs")
        results.append({
            "source_id": source_id,
            "canonical_run_id": Path(str(row["canonical"]["run_dir"])).name,
            "paired_run_id": Path(str(row["paired"]["run_dir"])).name,
            "feature_rows": feature_manifest["rows"],
            "verified": True,
        })
    return {
        "schema": "th06-rl-expert-replay-bc-admission-verification-v1",
        "inventory": str(inventory_path),
        "verified": len(results),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("config/expert_replay_bc_admissions_v1.json"),
    )
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    print(json.dumps(
        verify(repository, args.inventory.resolve()), indent=2, sort_keys=True
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
