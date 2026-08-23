from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from scripts.compare_wine_replay_runs import compare_reports


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows() -> list[dict[str, object]]:
    rows = []
    for stage in range(1, 7):
        for frame, mask, action, y in (
            (1, 0x05, "stay", 400.0),
            (2, 0x25, "down", 402.0),
            (3, 0x25, "down", 404.0),
        ):
            rows.append({
                "schema_version": "th06-rl-authoritative-frame-v17",
                "sequence": len(rows),
                "snapshot": {
                    "stage": stage,
                    "frame": frame,
                    "x": 192.0,
                    "y": y,
                    "input_mask": mask,
                    "replay_frame_id": frame,
                    "replay_input_frame": 0 if frame == 1 else 2,
                    "replay_input_mask": mask,
                    "capture_attempts": 1,
                    "bullet_read_retries": 0,
                    "lasers": [],
                    "raw_laser_records": {"codec": "bytes-base64-v1", "data": ""},
                },
                "decision": {"current_action": action},
            })
    return rows


def _write_run(root: Path, run_id: str, rows: list[dict[str, object]]) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    for sequence, row in enumerate(rows):
        row["sequence"] = sequence
    shard = run_dir / "frames.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, separators=(",", ":")) + "\n")
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "shards": [{
                "stream": "frames",
                "path": shard.name,
                "first_sequence": 0,
                "last_sequence": len(rows) - 1,
                "records": len(rows),
                "sha256": _sha256(shard),
            }]
        }),
        encoding="utf-8",
    )
    return run_dir


def _report(run_id: str, corpus_root: Path, digest: str) -> dict[str, object]:
    return {
        "schema": "th06-rl-original-wine-replay-import-v1",
        "wine_verification_admitted": True,
        "authority": "original-wine-verified-expert-occupancy",
        "repository_worktree_clean": True,
        "staged_slot_restored": True,
        "leftover_prefix_processes": [],
        "source_id": "silentselene-th06-75508",
        "source_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "repository_commit": "c" * 40,
        "retail_sha256": "d" * 64,
        "native_sha256": "e" * 64,
        "windows_python_sha256": "f" * 64,
        "configured_game_config_sha256": "1" * 64,
        "wine_version": "wine-10.0",
        "corpus_root": str(corpus_root),
        "trace": {"run_ids": [run_id]},
        "corpus_audits": [{
            "run_id": run_id,
            "normalized_factual_digest": {
                "schema": "th06-rl-normalized-factual-digest-v2",
                "sha256": digest,
            },
        }],
    }


def test_sparse_capture_with_exact_shared_roots_passes(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    left_rows = _rows()
    right_rows = [
        row for row in _rows()
        if not (row["snapshot"]["stage"] == 1 and row["snapshot"]["frame"] == 3)
    ]
    _write_run(corpus, "run-left", left_rows)
    _write_run(corpus, "run-right", right_rows)
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(
        json.dumps(_report("run-left", corpus, "2" * 64)), encoding="utf-8"
    )
    right.write_text(
        json.dumps(_report("run-right", corpus, "9" * 64)), encoding="utf-8"
    )

    result = compare_reports(left, right)

    assert result["passes"] is True
    assert result["exact_whole_stream_digest_equal_diagnostic"] is False
    assert result["root_comparison"]["physical_mismatches"] == 0
    assert result["root_comparison"]["action_witness_mismatches"] == 0


def test_forensic_rng_and_raw_source_drift_is_reported_not_actor_input(
    tmp_path,
) -> None:
    corpus = tmp_path / "corpus"
    left_rows = _rows()
    right_rows = _rows()
    right_rows[8]["snapshot"].update({
        "rng_seed": 12345,
        "rng_generation": 678,
        "raw_enemy_records": {"codec": "bytes-base64-v1", "data": "AA=="},
    })
    _write_run(corpus, "run-left", left_rows)
    _write_run(corpus, "run-right", right_rows)
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(
        json.dumps(_report("run-left", corpus, "2" * 64)), encoding="utf-8"
    )
    right.write_text(
        json.dumps(_report("run-right", corpus, "9" * 64)), encoding="utf-8"
    )

    result = compare_reports(left, right)

    assert result["passes"] is True
    comparison = result["root_comparison"]
    assert comparison["physical_mismatches"] == 0
    assert comparison["forensic_snapshot_mismatches_diagnostic"] == 1
    assert comparison["forensic_counterexamples_diagnostic"] == [
        {"stage": 3, "frame": 3}
    ]


def test_shared_physical_or_action_drift_fails(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    left_rows = _rows()
    right_rows = _rows()
    right_rows[8]["snapshot"]["y"] = 405.0
    right_rows[13]["snapshot"].update({
        "input_mask": 0x65,
        "replay_input_mask": 0x65,
    })
    right_rows[13]["decision"]["current_action"] = "down_left"
    _write_run(corpus, "run-left", left_rows)
    _write_run(corpus, "run-right", right_rows)
    left_value = _report("run-left", corpus, "2" * 64)
    right_value = _report("run-right", corpus, "9" * 64)
    right_value["wine_version"] = "wine-changed"
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(left_value), encoding="utf-8")
    right.write_text(json.dumps(right_value), encoding="utf-8")

    result = compare_reports(left, right)

    assert result["passes"] is False
    assert "identity differs or is absent: wine_version" in result["errors"]
    assert "shared portable physical roots differ" in result["errors"]
    assert "shared replay action witnesses differ" in result["errors"]
