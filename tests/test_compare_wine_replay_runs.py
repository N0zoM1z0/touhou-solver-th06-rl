from __future__ import annotations

import json

from scripts.compare_wine_replay_runs import compare_reports


def _report(run_id: str) -> dict[str, object]:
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
        "trace": {"run_ids": [run_id]},
        "corpus_audits": [
            {
                "run_id": run_id,
                "normalized_factual_digest": {
                    "schema": "th06-rl-normalized-factual-digest-v2",
                    "sha256": "2" * 64,
                    "stream_sha256": {"frames": "3" * 64},
                    "records": {"frames": 100},
                },
            }
        ],
    }


def test_two_distinct_identical_playbacks_pass(tmp_path) -> None:
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(_report("run-left")), encoding="utf-8")
    right.write_text(json.dumps(_report("run-right")), encoding="utf-8")

    result = compare_reports(left, right)

    assert result["passes"] is True
    assert result["normalized_factual_action_digest_equal"] is True
    assert result["distinct_episode_ids"] is True


def test_digest_or_environment_drift_fails(tmp_path) -> None:
    left_value = _report("run-left")
    right_value = _report("run-right")
    right_value["wine_version"] = "wine-changed"
    right_value["corpus_audits"][0]["normalized_factual_digest"]["sha256"] = (
        "9" * 64
    )
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(left_value), encoding="utf-8")
    right.write_text(json.dumps(right_value), encoding="utf-8")

    result = compare_reports(left, right)

    assert result["passes"] is False
    assert "identity differs or is absent: wine_version" in result["errors"]
    assert "normalized factual/action digests differ" in result["errors"]
