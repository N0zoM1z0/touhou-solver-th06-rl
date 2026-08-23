from types import SimpleNamespace

from th06_rl.th06.replay_recorder import _unrecordable_root_reason


def test_time_stopped_replay_root_has_no_completed_calc_witness() -> None:
    assert _unrecordable_root_reason(SimpleNamespace(time_stopped=True)) == (
        "time-stopped-no-calc-completion-witness"
    )
    assert _unrecordable_root_reason(SimpleNamespace(time_stopped=False)) is None

