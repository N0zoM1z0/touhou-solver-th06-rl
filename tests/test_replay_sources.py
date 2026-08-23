from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import pytest

from th06_rl.replay_sources import (
    HEADER_SIZE,
    MANIFEST_SCHEMA,
    ReplaySourceError,
    inspect_replay_bytes,
    load_replay_manifest,
    verify_replay_file,
)


def _replay_bytes(*, shot_type: int = 1, difficulty: int = 3) -> bytes:
    decoded = bytearray(HEADER_SIZE + 24)
    decoded[:4] = b"T6RP"
    struct.pack_into("<H", decoded, 4, 0x0102)
    decoded[6] = shot_type
    decoded[7] = difficulty
    decoded[14] = 73
    decoded[15] = 19
    decoded[16:25] = b"01/02/03\0"
    decoded[25:33] = b"TEST\0\0\0\0"
    struct.pack_into("<I", decoded, 36, 123456)
    struct.pack_into("<7I", decoded, 52, 80, 84, 88, 92, 96, 100, 0)
    for index in range(80, len(decoded)):
        decoded[index] = index & 0xFF
    checksum = (0x3F000318 + sum(decoded[14:])) & 0xFFFFFFFF
    struct.pack_into("<I", decoded, 8, checksum)
    encoded = bytearray(decoded)
    offset = encoded[14]
    for index in range(15, len(encoded)):
        encoded[index] = (encoded[index] + offset) & 0xFF
        offset = (offset + 7) & 0xFF
    return bytes(encoded)


def _source(payload: bytes) -> dict[str, object]:
    return {
        "source_id": "test-replay",
        "provider_id": 1,
        "download_url": "https://example.invalid/test.rpy",
        "shot_type": "reimu-b",
        "score": 123456,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "header": {
            "version_u16_le": 0x0102,
            "shot_type_byte": 1,
            "difficulty_byte": 3,
        },
    }


def test_inspect_replay_validates_container_without_exposing_inputs() -> None:
    metadata = inspect_replay_bytes(_replay_bytes())

    assert metadata["shot_type"] == "reimu-b"
    assert metadata["six_stage_route"] is True
    assert metadata["container_checksum_valid"] is True
    assert "inputs" not in metadata


def test_inspect_replay_fails_closed_on_corruption_or_non_lunatic() -> None:
    corrupted = bytearray(_replay_bytes())
    corrupted[-1] ^= 1
    with pytest.raises(ReplaySourceError, match="checksum"):
        inspect_replay_bytes(bytes(corrupted))
    with pytest.raises(ReplaySourceError, match="not Lunatic"):
        inspect_replay_bytes(_replay_bytes(difficulty=2))


def test_manifest_and_file_verification_keep_external_authority_narrow(
    tmp_path: Path,
) -> None:
    payload = _replay_bytes()
    source = _source(payload)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema": MANIFEST_SCHEMA,
        "authority": "external-claim-only-until-original-wine-verification",
        "replays": [source],
    }), encoding="utf-8")
    replay_path = tmp_path / "test.rpy"
    replay_path.write_bytes(payload)

    manifest = load_replay_manifest(manifest_path)
    result = verify_replay_file(replay_path, manifest["replays"][0])

    assert result["authority"] == (
        "format-and-source-verified-not-yet-wine-verified"
    )


def test_tracked_manifest_is_portable_and_has_diverse_players_and_shots() -> None:
    repository = Path(__file__).resolve().parents[1]
    manifest = load_replay_manifest(repository / "config/th06_expert_replays.json")
    rows = manifest["replays"]

    assert len(rows) == 12
    assert {row["shot_type"] for row in rows} == {
        "reimu-a", "reimu-b", "marisa-a", "marisa-b"
    }
    assert len({row["player"] for row in rows}) >= 6
    assert "/home/" not in json.dumps(manifest)
