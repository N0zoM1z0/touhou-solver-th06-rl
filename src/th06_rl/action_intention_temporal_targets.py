"""Factual per-offset lifecycle targets for randomized h12 intentions.

This projection is independent of the frozen L2l/L2m target implementation.
It preserves witnessed execution and physical outcomes under the randomized
intention protocol without constructing an alternate successor or treating a
post-treatment lifecycle fact as an actor feature, reward, or action value.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .episode_dataset import iter_decision_epochs, iter_episode_transitions


TEMPORAL_TARGET_SCHEMA = "th06-rl-h12-intention-temporal-target-v1"
H12_EXPOSURE_ROOTS = 12


@dataclass(frozen=True)
class ActionIntentionTemporalOffset:
    """Independent factual lifecycle and censoring facts at one h12 offset."""

    offset: int
    transition_observed: bool
    elapsed_frames: int | None
    executed_action: str | None
    intended_action_executed: bool | None
    action_retained: bool | None
    action_end: bool
    override: bool
    override_reason: str | None
    control_dead_end: bool
    hit: bool
    at_risk: bool
    observation_gap: bool
    next_assignment: bool
    episode_truncation: bool
    exposure_group_id: int | None
    exposure_step: int | None
    learning_eligible: bool | None
    learning_exclusion_reasons: tuple[str, ...]


@dataclass(frozen=True)
class ActionIntentionTargetReconstruction:
    """The exact frozen h12 row fields reconstructed from temporal facts."""

    status: str
    label: bool | None
    hit_offset: int | None
    any_override: bool
    control_dead_end_before_outcome: bool


@dataclass(frozen=True)
class ActionIntentionTemporalTargetRow:
    """One complete-episode group start and its factual h12 target window."""

    schema: str
    episode_id: str
    group_id: int
    start_sequence: int
    intended_action: str
    assignment_probability: float
    offsets: tuple[ActionIntentionTemporalOffset, ...]
    factual_first_hit_offset: int | None

    @property
    def reconstruction(self) -> ActionIntentionTargetReconstruction:
        return reconstruct_h12_target(self)


@dataclass(frozen=True)
class _TransitionFacts:
    elapsed_frames: int
    executed_action: str | None
    override_reason: str | None
    control_dead_end: bool
    hit: bool
    exposure_group_id: int | None
    exposure_step: int | None
    learning_eligible: bool
    learning_exclusion_reasons: tuple[str, ...]


def reconstruct_h12_target(
    row: ActionIntentionTemporalTargetRow,
) -> ActionIntentionTargetReconstruction:
    """Reproduce the frozen h12 status, label, and mediator summary exactly."""
    offsets = row.offsets
    if len(offsets) != H12_EXPOSURE_ROOTS:
        raise ValueError("temporal target row is not h12")
    if any(not item.transition_observed for item in offsets):
        return ActionIntentionTargetReconstruction(
            "unsupported-end", None, None, False, False
        )

    if any(item.observation_gap for item in offsets):
        return ActionIntentionTargetReconstruction(
            "censored-observation-gap",
            None,
            None,
            any(item.override for item in offsets),
            any(item.control_dead_end for item in offsets),
        )

    first_hit = next((item.offset for item in offsets if item.hit), None)
    outcome_length = H12_EXPOSURE_ROOTS if first_hit is None else first_hit + 1
    observed = offsets[:outcome_length]
    any_override = any(item.override for item in observed)
    any_dead_end = any(item.control_dead_end for item in observed)

    if observed[0].intended_action_executed is not True:
        status = "censored-assignment-not-executed"
        label = None
    elif any(item.next_assignment for item in observed):
        status = "censored-next-assignment"
        label = None
    elif first_hit is None and [
        item.exposure_step for item in offsets
    ] != list(range(H12_EXPOSURE_ROOTS)):
        status = "censored-incomplete-protocol"
        label = None
    else:
        label = first_hit is not None
        status = f"accepted-label-{int(label)}"

    return ActionIntentionTargetReconstruction(
        status,
        label,
        first_hit,
        any_override,
        any_dead_end,
    )


def project_action_intention_temporal_targets(
    run_dir: Path,
    *,
    exposure_roots: int = H12_EXPOSURE_ROOTS,
) -> tuple[ActionIntentionTemporalTargetRow, ...]:
    """Project factual h12 lifecycle targets from one complete Wine episode.

    HIT remains an intention-to-treat physical outcome.  ``at_risk`` includes
    the first HIT transition and does not close merely because action end,
    override, or control dead end occurred.  It does close before an observed
    gap, a new randomized assignment, episode truncation, or initial
    non-execution.  No successor object is exposed by this projection.
    """
    if exposure_roots != H12_EXPOSURE_ROOTS:
        raise ValueError("temporal target projection is frozen to h12")

    starts: list[tuple[str, int, int, str, float]] = []
    for epoch in iter_decision_epochs(run_dir):
        exposure = epoch.action_exposure
        if exposure is not None and exposure.step == 0:
            starts.append((
                epoch.episode_id,
                exposure.group_id,
                epoch.start_sequence,
                exposure.intended_action,
                exposure.assignment_probability,
            ))

    needed = {
        sequence + offset
        for _episode, _group, sequence, _action, _probability in starts
        for offset in range(exposure_roots)
    }
    transitions: dict[int, _TransitionFacts] = {}
    for item in iter_episode_transitions(run_dir):
        if item.sequence not in needed:
            continue
        exposure = item.action_exposure
        transitions[item.sequence] = _TransitionFacts(
            int(item.outcome.get("elapsed_frames", -1)),
            item.executed_action,
            None if exposure is None else exposure.override_reason,
            bool(item.outcome.get("control_dead_end")),
            bool(item.outcome.get("life_lost")),
            None if exposure is None else exposure.group_id,
            None if exposure is None else exposure.step,
            item.learning_eligible,
            item.learning_exclusion_reasons,
        )

    rows = []
    for episode_id, group_id, start, intended, probability in starts:
        projected = []
        factual_first_hit = None
        action_retained = True
        retention_known = True
        risk_open = True
        next_assignment_seen = False
        truncation_seen = False

        for offset in range(exposure_roots):
            facts = transitions.get(start + offset)
            if facts is None:
                episode_truncation = not truncation_seen
                truncation_seen = True
                projected.append(ActionIntentionTemporalOffset(
                    offset=offset,
                    transition_observed=False,
                    elapsed_frames=None,
                    executed_action=None,
                    intended_action_executed=None,
                    action_retained=False if not action_retained else None,
                    action_end=False,
                    override=False,
                    override_reason=None,
                    control_dead_end=False,
                    hit=False,
                    at_risk=False,
                    observation_gap=False,
                    next_assignment=False,
                    episode_truncation=episode_truncation,
                    exposure_group_id=None,
                    exposure_step=None,
                    learning_eligible=None,
                    learning_exclusion_reasons=(),
                ))
                risk_open = False
                retention_known = False
                continue

            intended_executed = facts.executed_action == intended
            observation_gap = facts.elapsed_frames != 1
            different_assignment = (
                facts.exposure_group_id is not None
                and facts.exposure_group_id != group_id
            )
            next_assignment = different_assignment and not next_assignment_seen
            next_assignment_seen = next_assignment_seen or different_assignment

            action_end = False
            if retention_known and not observation_gap:
                if offset == 0 and not intended_executed:
                    action_retained = False
                elif action_retained and not intended_executed:
                    action_retained = False
                    action_end = True
                retained_value: bool | None = action_retained
            elif not action_retained:
                retained_value = False
            else:
                retained_value = None
                retention_known = False

            at_risk = bool(
                risk_open
                and not observation_gap
                and not next_assignment
                and (offset != 0 or intended_executed)
            )
            if facts.hit and factual_first_hit is None:
                factual_first_hit = offset

            projected.append(ActionIntentionTemporalOffset(
                offset=offset,
                transition_observed=True,
                elapsed_frames=facts.elapsed_frames,
                executed_action=facts.executed_action,
                intended_action_executed=intended_executed,
                action_retained=retained_value,
                action_end=action_end,
                override=facts.override_reason is not None,
                override_reason=facts.override_reason,
                control_dead_end=facts.control_dead_end,
                hit=facts.hit,
                at_risk=at_risk,
                observation_gap=observation_gap,
                next_assignment=next_assignment,
                episode_truncation=False,
                exposure_group_id=facts.exposure_group_id,
                exposure_step=facts.exposure_step,
                learning_eligible=facts.learning_eligible,
                learning_exclusion_reasons=facts.learning_exclusion_reasons,
            ))

            if observation_gap:
                risk_open = False
                retention_known = False
            if next_assignment or (offset == 0 and not intended_executed) or facts.hit:
                risk_open = False

        rows.append(ActionIntentionTemporalTargetRow(
            TEMPORAL_TARGET_SCHEMA,
            episode_id,
            group_id,
            start,
            intended,
            probability,
            tuple(projected),
            factual_first_hit,
        ))
    return tuple(rows)
