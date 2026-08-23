from __future__ import annotations

from types import SimpleNamespace

from th06_rl.action_intention_history import _history_prefix


def _epoch(start: int, *, hit: int = 0, eligible: bool = True):
    return SimpleNamespace(
        start_sequence=start,
        next_sequence=start + 1,
        learning_eligible=eligible,
        published_action="stay",
        elapsed_game_frames=1,
        hit_cost=hit,
        transition_sequences=(start,),
        executed_actions=("stay",),
    )


def test_intention_history_is_unpadded_consecutive_and_resets_on_hit() -> None:
    epochs = (_epoch(0), _epoch(1), _epoch(2))

    assert _history_prefix(epochs, 1, 2) is None
    assert _history_prefix(epochs, 2, 2) == epochs[:2]
    assert _history_prefix((_epoch(0, hit=1), _epoch(1), _epoch(2)), 2, 2) is None
