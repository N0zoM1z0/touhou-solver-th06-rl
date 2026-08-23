"""External TH06 replay acquisition and format-integrity checks.

Replay bytes are input programs supplied by third parties. Parsing their
container header does not turn them into authoritative trajectories; only
original-Wine playback and recorder verification can do that.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Iterable
from urllib.parse import urlparse
from urllib.request import Request, urlopen


MANIFEST_SCHEMA = "th06-rl-external-replay-sources-v1"
REPLAY_MAGIC = b"T6RP"
RETAIL_VERSION = 0x0102
LUNATIC_DIFFICULTY = 3
HEADER_SIZE = 80
SHOT_TYPES = {
    0: "reimu-a",
    1: "reimu-b",
    2: "marisa-a",
    3: "marisa-b",
}


class ReplaySourceError(ValueError):
    """The source manifest or downloaded replay failed closed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_replay_manifest(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != MANIFEST_SCHEMA:
        raise ReplaySourceError("external replay manifest schema mismatch")
    if value.get("authority") != (
        "external-claim-only-until-original-wine-verification"
    ):
        raise ReplaySourceError("external replay authority was widened")
    rows = value.get("replays")
    if not isinstance(rows, list) or not rows:
        raise ReplaySourceError("external replay manifest has no sources")
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ReplaySourceError("external replay source is not an object")
        source_id = row.get("source_id")
        digest = row.get("sha256")
        if not isinstance(source_id, str) or not source_id:
            raise ReplaySourceError("external replay source lacks source_id")
        if source_id in seen_ids:
            raise ReplaySourceError(f"duplicate replay source_id: {source_id}")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ReplaySourceError(f"invalid replay digest: {source_id}")
        if digest in seen_hashes:
            raise ReplaySourceError(f"duplicate replay bytes: {source_id}")
        url = row.get("download_url")
        if not isinstance(url, str) or urlparse(url).scheme != "https":
            raise ReplaySourceError(f"replay URL is not HTTPS: {source_id}")
        expected_header = row.get("header")
        if not isinstance(expected_header, dict):
            raise ReplaySourceError(f"replay header contract missing: {source_id}")
        seen_ids.add(source_id)
        seen_hashes.add(digest)
    return value


def inspect_replay_bytes(payload: bytes) -> dict[str, object]:
    """Validate original TH06 replay checksum and return header metadata only."""
    if len(payload) < HEADER_SIZE:
        raise ReplaySourceError("TH06 replay is shorter than its header")
    if payload[:4] != REPLAY_MAGIC:
        raise ReplaySourceError("TH06 replay magic mismatch")

    decoded = bytearray(payload)
    key = decoded[14]
    offset = key
    for index in range(15, len(decoded)):
        decoded[index] = (decoded[index] - offset) & 0xFF
        offset = (offset + 7) & 0xFF

    stored_checksum = struct.unpack_from("<I", decoded, 8)[0]
    computed_checksum = (0x3F000318 + sum(decoded[14:])) & 0xFFFFFFFF
    if computed_checksum != stored_checksum:
        raise ReplaySourceError("TH06 replay checksum mismatch")

    version = struct.unpack_from("<H", decoded, 4)[0]
    shot_type_byte = decoded[6]
    difficulty_byte = decoded[7]
    if version != RETAIL_VERSION:
        raise ReplaySourceError(f"unsupported TH06 replay version: 0x{version:04x}")
    if shot_type_byte not in SHOT_TYPES:
        raise ReplaySourceError(f"invalid TH06 replay shot type: {shot_type_byte}")
    if difficulty_byte != LUNATIC_DIFFICULTY:
        raise ReplaySourceError(
            f"TH06 replay is not Lunatic: difficulty={difficulty_byte}"
        )

    stage_offsets = struct.unpack_from("<7I", decoded, 52)
    nonzero = tuple(value for value in stage_offsets if value)
    if tuple(sorted(nonzero)) != nonzero or any(
        value < HEADER_SIZE or value >= len(decoded) for value in nonzero
    ):
        raise ReplaySourceError("TH06 replay stage offsets are invalid")
    if not all(stage_offsets[index] for index in range(6)):
        raise ReplaySourceError("TH06 replay is not a six-stage full route")

    def text(start: int, end: int, encoding: str) -> str:
        return bytes(decoded[start:end]).split(b"\0", 1)[0].decode(
            encoding, errors="replace"
        ).rstrip()

    return {
        "magic": REPLAY_MAGIC.decode("ascii"),
        "version_u16_le": version,
        "shot_type_byte": shot_type_byte,
        "shot_type": SHOT_TYPES[shot_type_byte],
        "difficulty_byte": difficulty_byte,
        "header_date": text(16, 25, "ascii"),
        "header_name": text(25, 33, "cp932"),
        "score": struct.unpack_from("<I", decoded, 36)[0],
        "stage_offsets": list(stage_offsets),
        "six_stage_route": True,
        "container_checksum_valid": True,
    }


def replay_output_path(output_root: Path, source: dict[str, object]) -> Path:
    provider_id = source.get("provider_id")
    if not isinstance(provider_id, int) or provider_id <= 0:
        raise ReplaySourceError("replay provider_id is invalid")
    return output_root / "silentselene" / f"{provider_id}.rpy"


def verify_replay_file(path: Path, source: dict[str, object]) -> dict[str, object]:
    expected_size = source.get("bytes")
    expected_digest = source.get("sha256")
    if path.stat().st_size != expected_size:
        raise ReplaySourceError(f"replay byte count mismatch: {path}")
    digest = sha256_file(path)
    if digest != expected_digest:
        raise ReplaySourceError(f"replay SHA-256 mismatch: {path}")
    header = inspect_replay_bytes(path.read_bytes())
    expected_header = source["header"]
    assert isinstance(expected_header, dict)
    for key in ("version_u16_le", "shot_type_byte", "difficulty_byte"):
        if header[key] != expected_header.get(key):
            raise ReplaySourceError(f"replay {key} mismatch: {path}")
    if header["shot_type"] != source.get("shot_type"):
        raise ReplaySourceError(f"replay shot-type label mismatch: {path}")
    if header["score"] != source.get("score"):
        raise ReplaySourceError(f"replay score label mismatch: {path}")
    return {
        "source_id": source["source_id"],
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "header": header,
        "authority": "format-and-source-verified-not-yet-wine-verified",
    }


def selected_sources(
    manifest: dict[str, object], source_ids: Iterable[str]
) -> tuple[dict[str, object], ...]:
    requested = tuple(source_ids)
    rows = manifest["replays"]
    assert isinstance(rows, list)
    available = {str(row["source_id"]): row for row in rows}
    missing = sorted(set(requested) - available.keys())
    if missing:
        raise ReplaySourceError(f"unknown replay source ids: {missing}")
    if requested:
        return tuple(available[source_id] for source_id in requested)
    return tuple(rows)


def fetch_replay(
    source: dict[str, object],
    output_root: Path,
    *,
    verify_only: bool,
    timeout: float,
) -> dict[str, object]:
    destination = replay_output_path(output_root, source)
    if destination.is_file():
        return verify_replay_file(destination, source)
    if verify_only:
        raise ReplaySourceError(f"replay is not downloaded: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        str(source["download_url"]),
        headers={"User-Agent": "touhou-solver-th06-rl replay fetcher/1"},
    )
    temporary_name: str | None = None
    try:
        with urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.",
                suffix=".download",
                dir=destination.parent,
                delete=False,
            ) as temporary:
                temporary_name = temporary.name
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
                temporary.flush()
                os.fsync(temporary.fileno())
        temporary_path = Path(temporary_name)
        result = verify_replay_file(temporary_path, source)
        os.replace(temporary_path, destination)
        return {**result, "path": str(destination)}
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
