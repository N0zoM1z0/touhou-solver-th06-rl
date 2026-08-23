# Wine-only learner admission

This document owns the promotion mechanics. The research questions and
algorithm choices are in `RESEARCH_PROGRAM.md`; historical outcomes are in
`HISTORICAL_EVIDENCE.md`.

## Evidence loop

```text
original-Wine facts -> immutable causal view -> finite offline hypothesis
                    -> fresh confirmation -> immutable export
                    -> original-Wine evaluation
```

Original Japanese TH06 1.02h under Wine creates every trajectory, cost,
exploration outcome, replay-demonstration trajectory, canary result, and final
evaluation. Offline code never invents an unexecuted successor.

HIT does not stop collection. Bomb is forbidden. Menu/replay navigation is
separate from battle control.

## Required experiment freeze

Before fitting, commit:

- the corpus inventory and complete-episode split;
- the causal intervention or demonstration unit;
- feature, target, mediator, censoring, and derived-view schemas;
- a finite candidate family, seeds, stopping rule, and exact comparators;
- episode-level acceptance statistics and artifact identities;
- the claim that a pass would support and the actions it still would not
  authorize.

Already inspected episodes are development data forever. Promotion sample size
is planned at the complete-episode cluster level.

## Retired h12 temporal gate

The h12 treatment was the randomized intention plus its fixed
hold/revalidate/fallback executor. The primary estimand is its marginal
intention-to-treat HIT outcome.

The finite family must share one frozen bounded history/object encoder and
compare:

1. marginal HIT prediction only;
2. marginal HIT prediction plus factual action-end, dead-end, and offset-HIT
   auxiliary hazards;
3. an action-ablated state-only control.

Realized mediators remain label arrays unavailable at inference. Final-offset
events are handled as fixed-horizon censoring, not evidence of lifetime safety.
The action-retained stratum is diagnostic only.

L2r improved marginal state-danger prediction but failed the episode-stable
relative-action and frozen probability-bound criteria. That result ended h12
action ranking. This section preserves the causal interpretation; it is not an
active command or invitation to retune the model.

## Expert replay gate

External replay files are input programs, not authoritative trajectories.
Only passive playback in the original Wine environment creates an admitted
expert episode. Each replay must pass download digest, format header, game
version, full-route completion, zero-HIT, zero-Bomb, capture integrity, and the
fixed schema-v17 shared portable-physical/action playback differential declared
in `REPLAY_CORPUS.md`. Time-stopped samples are explicit observation gaps; raw
source/ECL/RNG equality is a forensic diagnostic, not an actor or admission
field.

Expert replay may support behavior cloning, sequence modelling, route-memory
priors, and no-hit occupancy. It has no randomized propensity, cannot label
unexecuted alternatives, and cannot by itself support OPE or value-learning
claims. Splits group complete replays by player, replay digest, shot type, and
embedded RNG identity where available.

The active finite gate is frozen in
`config/expert_replay_bc_gate_v1.json`. A feature artifact is eligible only
when it is derived from the earlier canonical run of a passing schema-v17/v3
two-playback pair. The physical-history GRU must beat frequency, action
transition, action-history, and current-physics controls in both all-root and
action-change NLL on every player-disjoint validation episode. A pass is a
supervised representation result only.

## Promotion order

1. supervised learnability on frozen development episodes;
2. wholly fresh complete-episode confirmation of one frozen specification;
3. immutable export, preprocessing parity, and bounded latency;
4. completed-root real-time input-delivery differential at normal speed;
5. limited original-Wine shadow/canary with zero Bomb and passing infra;
6. predeclared complete serial routes reporting HIT, NMNB, Bomb, latency, and
   infrastructure failure separately.

Offline metrics never replace original-Wine evaluation. A state-danger model
without relative action evidence remains a diagnostic model.

## Deferred methods

Value learning, conservative critics, survival objectives, ensembles, OPE,
active collection, learned future-event models, MPC, DAgger-style queries, and
exact-prefix branching require a new research question and prerequisite
evidence. Their presence in literature or Git history is not admission.

Predicted future events may later score shield-admissible actions. They never
become online safety certificates and never widen the observed-shield set.
