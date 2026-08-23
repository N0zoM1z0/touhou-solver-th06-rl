from types import SimpleNamespace

from th06_rl.th06.replay_recorder import (
    _runtime_loadout_byte,
    _unrecordable_root_reason,
)


def test_replay_loadout_byte_combines_character_and_shot_type() -> None:
    assert [
        _runtime_loadout_byte(SimpleNamespace(character=character, shot_type=shot_type))
        for character in range(2)
        for shot_type in range(2)
    ] == [0, 1, 2, 3]


def test_time_stopped_replay_root_has_no_completed_calc_witness() -> None:
    assert _unrecordable_root_reason(SimpleNamespace(time_stopped=True)) == (
        "time-stopped-no-calc-completion-witness"
    )
    assert _unrecordable_root_reason(SimpleNamespace(time_stopped=False)) is None
