# Online/offline safety contract

This document owns component authority and safety invariants. It is not an
experiment ledger. Current questions live in `RESEARCH_PROGRAM.md`; concise
historical conclusions live in `HISTORICAL_EVIDENCE.md`.

## Claim boundary

The project is **capture-complete, not prediction-complete**.

The online shield certifies only:

> For the recorded player path and supported short-horizon kinematics of
> already-instantiated bullets, lasers, and enemy bodies, this action has no
> modeled overlap within the declared shield horizon.

It does not certify safety from a hazard absent at the captured root. TH06
update order permits a post-root birth to reach collision processing before the
next completed root. That is a recorded partial-observability boundary, not a
mandate for an ECL interpreter or online birth envelope.

The shield must expose its horizon, geometry margin, primitive set, and
empty-set/control-dead-end events. It may never label an unobserved future birth
safe. A learned scorer may remove or rank actions inside the shield set; it may
never add an action.

## Component ownership

Every defect must be assigned to exactly one component before complexity is
added.

### 1. Wine fact recorder

The recorder owns:

- suspension of the exact TH06 process and one coherent physical root;
- player, object, resource, lifecycle, HIT/Bomb, and timing facts;
- proposed, sampled, published, commanded, and witnessed input identity;
- complete behavior probabilities and randomized-intention provenance;
- exact publication to the owned PID and factual successor linkage;
- immutable shard, episode, and corpus provenance.

A physical HIT is an outcome and does not end collection. Bomb is forbidden.
Infrastructure, capture, storage, publication, or cleanup failure may end and
invalidate a run. Menu/dialogue control is separate from battle movement.

### 2. Observed-hazard shield

The shield owns fixed bounded geometry over instantiated physical objects only.
It must reproduce its recorded masks and may fail closed at an empty set. It
does not own future-pattern interpretation, a gameplay route, action value, or
the learned policy.

### 3. Offline learner/export

The learner owns derived causal views, portable representation, factual
prediction, and any later value method. It consumes executed Wine transitions
only. Alternative current actions may contribute same-root portable features
or a centered score, but never an invented successor, outcome, or reward.

An exported scorer must be immutable, bounded, latency-tested, and bit-exact
with offline preprocessing. Online inference cannot read future labels,
provenance-only fields, or raw engine/source identities.

## Online sequence

1. Suspend the exact game process.
2. Capture one coherent player/object/resource/input root.
3. Project instantiated hazards for the declared bounded horizon.
4. Compute the Bomb-free observed-shield-admissible actions.
5. Let the immutable policy rank or sample only those actions.
6. Revalidate the paused epoch, publish to the exact PID, and resume.
7. Capture and link the next factual root.

Coherent capture, process ownership, observed geometry, Bomb exclusion, input
witnessing, lifecycle, and linkage are correctness authority. Learned value,
confidence, source coverage, and predicted future behavior are not.

## Corpus and feature authority

Original Japanese TH06 1.02h under Wine is the only environment allowed to
create trajectories, costs, exploration outcomes, canary evidence, or final
evaluation. Source and extracted ECL are read-only forensic references.

Raw episodes retain dense physical facts independently of learner features.
Derived products may use portable physical observations and causal history.
Actor inputs must not include stage/boss/spell identity, ECL, RNG seed, source
address, absolute frame, run identity, split identity, propensity, assignment
metadata, future facts, or realized lifecycle outcomes.

Lifecycle, action-end, control-dead-end, override, and HIT-offset facts may be
factual offline labels or diagnostics. They remain forbidden actor inputs and
cannot alter reward. The only task cost is physical HIT count with `gamma = 1`
and terminal value zero at the complete physical episode terminal.

Splits and uncertainty statements use complete physical episodes. Adjacent
frames from one episode never cross train/development/test boundaries.

An external replay is an input program, not a trajectory authority. Only its
passive playback in original Japanese TH06 1.02h under Wine may create an
expert episode. Replay provenance is audit metadata and a forbidden actor
input. The controller publishes no battle movement during replay playback.

## Current learner authority

The immutable h12 corpus has broad randomized action support and a learnable
state-danger signal. Its 221 positives all follow a control dead end before the
last offset, while rows without dead end contain no positive. Fixed history and
a bounded current-root observed-object set improve factual risk representation,
but no model established stable centered action increment by complete episode.

The h12 treatment is the randomized intention plus its fixed executor.
Action-end, override, and dead end are post-assignment mediators. Results on the
action-retained stratum remain diagnostics and are not a causal admission veto.

Consequently:

- no learned candidate is frozen for fresh confirmation;
- no exporter, Wine shadow/canary, or gameplay claim is admitted;
- value learning, including IQL and CQL, is blocked before fit;
- more generic h12 history/object/model sweeps are not authorized;
- the preregistered factual temporal-target factorization is complete and
  rejected h12 action ranking after improving only state-danger prediction;
- the preregistered fresh schema-v17 pair for public expert replay `75505`
  passed its portable-physical/action gate;
- three frozen training replays are now pair-admitted; the fourth has only one
  complete post-fix Wine playback and remains outside learner data;
- the active boundary is completing serial cross-player/all-shot replay
  admission and then running the frozen whole-episode recurrent
  behavior-cloning learnability test.

This result does not weaken recorder, shield, corpus, or objective contracts.
It also does not prove that learning or useful action value failed; no learned
policy has yet run online. It bounds the current h12 target and action unit.

## Admission and promotion

Before any fit, freeze the corpus inventory, whole-episode split, causal cut,
feature and target schemas, candidate family, seeds, stopping rule, comparator,
acceptance statistic, and artifact paths. Already inspected development
episodes cannot become fresh confirmation.

Offline evidence may reject a model. It cannot by itself promote gameplay.
Promotion requires, in order:

1. a preregistered supervised representation/action gate on complete episodes;
2. wholly fresh complete-episode confirmation of the frozen specification;
3. immutable export and offline/online parity plus latency validation;
4. a limited original-Wine shadow/canary with zero Bomb and passing infra;
5. predeclared normal-speed complete serial routes reporting physical HIT count,
   NMNB completion rate, and infrastructure failures separately.

Parallel training-data collection requires a new unchanged-criterion
serial/concurrent differential. The current pool failed and remains disabled.
Final evaluation is single-instance normal-speed original Wine.

## Failure ownership

- Missing/incoherent root, corrupt shard, wrong linkage, Bomb, stale
  publication, or cleanup failure: **recorder/infra**.
- Recorded shield replay disagreement: **shield implementation**.
- Reproducible collision with an already-observed modeled hazard under a
  shield-admissible action: **shield counterexample candidate**.
- HIT involving a hazard first observed after the decision root:
  **unobserved-dynamics outcome**, not automatic infra failure.
- Poor prediction, unstable action attribution, or many HITs with passing
  contracts: **learner/policy outcome**.

Do not repair learner failure with stage-specific gameplay logic or weaken
capture and shield truthfulness to make a route finish.
