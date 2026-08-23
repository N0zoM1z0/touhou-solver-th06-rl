from __future__ import annotations

import struct

import pytest

from th06_rl.retail import native


def _player_block_with_shot(*, bullet_type: int, size_y: float) -> bytes:
    relative = lambda absolute: absolute - native.PLAYER_POSITION_OFFSET
    player = bytearray(relative(native.PLAYER_BOMB_ACTIVE_OFFSET) + 4)
    base = relative(native.PLAYER_BULLETS_OFFSET)
    sprite_pointer = 0x123456
    struct.pack_into("<I", player, base + native.ANM_VM_SPRITE_OFFSET, sprite_pointer)
    struct.pack_into("<ff", player, base + native.PLAYER_BULLET_POSITION_OFFSET, 10.0, -3.0)
    struct.pack_into("<ff", player, base + native.PLAYER_BULLET_SIZE_OFFSET, 20.0, size_y)
    struct.pack_into("<ff", player, base + native.PLAYER_BULLET_VELOCITY_OFFSET, 0.0, -3.0)
    struct.pack_into(
        "<hhhhh",
        player,
        base + native.PLAYER_BULLET_DAMAGE_OFFSET,
        6,
        1,
        bullet_type,
        0,
        1,
    )
    return bytes(player)


@pytest.mark.parametrize("size_y", [0.0, -4.0])
def test_marisa_b_laser_preserves_nonpositive_source_height(size_y: float) -> None:
    attack = native._decode_player_attack(
        _player_block_with_shot(
            bullet_type=native.PLAYER_BULLET_TYPE_LASER,
            size_y=size_y,
        ),
        {0x123456: (14.0, 14.0)},
        shot_type=1,
        spell_active=False,
    )

    assert len(attack.shots) == 1
    assert attack.shots[0].half_height == size_y / 2.0


def test_ordinary_player_bullet_still_rejects_nonpositive_height() -> None:
    with pytest.raises(RuntimeError, match=r"size=\(20\.0,-4\.0\)"):
        native._decode_player_attack(
            _player_block_with_shot(bullet_type=0, size_y=-4.0),
            {0x123456: (14.0, 14.0)},
            shot_type=1,
            spell_active=False,
        )
