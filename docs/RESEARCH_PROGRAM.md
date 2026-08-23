# Research program and decision record

This document owns the current problem definition, research questions, and
algorithm decisions. `AGENTS.md` and `ONLINE_OFFLINE_SAFETY_CONTRACT.md` remain
the higher authorities for environment and safety. Historical experiment
evidence is indexed in `HISTORICAL_EVIDENCE.md`; it does not define the next
experiment by inertia.

## Corrected problem definition

The project is not primarily a short-horizon collision classifier. It is a
partially observed, long-horizon control problem in which a policy must use
portable physical history to infer enough latent pattern phase to complete a
natural-RNG TH06 Lunatic route without a physical HIT or Bomb.

The online system remains capture-complete, not prediction-complete:

- original Japanese TH06 1.02h under Wine is the only gameplay authority;
- the recorder owns coherent physical facts and input provenance;
- the shield rejects paths intersecting already-instantiated hazards only;
- learned prediction ranks or removes shield-admissible actions and never
  widens the shield certificate;
- source, ECL, stage, boss, spell, RNG, address, and run identity remain
  forbidden actor inputs.

The useful system foundation is retained. The rejected research assumption is
that a twelve-root fixed-direction HIT proxy must first yield an
episode-stable action score and then naturally lead to offline value learning.

## Goal hierarchy

Let `C` be the physical HIT count on one complete infrastructure-valid,
zero-Bomb route.

1. **Validity:** original Wine, coherent capture and action delivery, complete
   declared route, zero Bomb, and infrastructure failures reported separately.
2. **Engineering milestone:** produce at least one independently verified
   `C = 0` route. One success demonstrates existence, not a probability.
3. **Scientific goal:** estimate `P(C = 0)` on fresh, predeclared natural-RNG
   complete routes with episode-level uncertainty.
4. **Development surrogate:** reduce `E[C]` on complete routes. This supports
   only an expected-HIT claim. The inequality `P(C >= 1) <= E[C]` is vacuous at
   the current high-HIT baseline, so HIT reduction is not evidence of improved
   NMNB probability by itself.
5. **Diagnostics:** pre-first-HIT survival, control-dead-end timing, factual
   event prediction, calibration, and phase-stratified performance. These do
   not replace the task metric or create shaped reward.

Clearance, score, graze, power, damage, items, route progress, and source
identity are not task reward. Portable physical quantities may be observations
or factual auxiliary labels.

## Causal action question

The h12 collector did not assign a primitive one-frame action. At an accepted
root it randomized an intention inside the observed-shield set, attempted to
hold it, and then allowed the fixed executor to terminate or override it when
the observed set changed. The treatment is therefore the complete dynamic
intention regime.

```text
causal physical history + randomized intention
                    |
                    v
       intended execution ends / override
                    |
                    v
            control dead end
                    |
                    v
               physical HIT
```

The primary estimand is the intention-to-treat marginal outcome under that
executor, including paths mediated by action end, override, and dead end.
Conditioning on `action retained through outcome` conditions on a
post-treatment variable and is diagnostic only. It must not be used as a
causal admission veto.

Known assignment probabilities allow factual average intention effects to be
studied without a counterfactual simulator. Exact-prefix branching could lower
variance only after an independent Wine digest gate; it is not required for
identification and is not currently available.

## What the current h12 corpus actually supports

Across the frozen train and viewed development episodes there are 38,588
accepted h12 rows and 221 HIT positives. All 221 positives have a recorded
control dead end before the last offset. None of the 38,323 rows without a
dead end is positive. Forty-four dead ends first observed at the final offset
are labelled no-HIT inside the fixed window and provide no downstream evidence
beyond that horizon.

Consequently the present target is, on this corpus, almost exactly a timing
label for entry into a future control dead end. Prior models established useful
state-danger representation but did not establish an episode-stable relative
action effect. This is a target/action-unit boundary, not evidence that all
learning or all action value has failed.

The six repeatedly viewed development episodes are not confirmation evidence.
Rows within an episode are correlated; uncertainty and sample-size planning
operate on complete episodes.

## Resolved boundary and active research questions

### Resolved: factual temporal mediation

L2r tested a frozen bounded model with auxiliary action-end,
control-dead-end, and fixed-offset HIT hazards. It improved marginal HIT proper
score over an otherwise identical primary-only model, confirming useful
temporal state-danger structure. Its relative-action improvement over the
action-ablated model was weak across episodes, its bootstrap interval crossed
zero, and its frozen probability-saturation gate failed. The reused
development episodes were not confirmation evidence.

The resulting decision is to retire h12 action ranking and prohibit a
post-result sweep. Factual lifecycle targets remain valid diagnostics or
auxiliary labels. The concise evidence and immutable hashes are in
`decisions/2026-08-23-h12-temporal-mediator.md`.

### Resolved RQ1: Is replay playback a repeatable factual observation process?

Before learning from a public replay, can two independent normal-speed
playbacks in original Japanese TH06 1.02h under Wine complete with zero HIT and
Bomb, pass the v17 replay input/completed-root audit, and agree exactly on
shared portable-physical and witnessed-action roots under fixed coverage
bounds? A downloaded `.rpy` or metadata page alone is not gameplay evidence.
Exact whole-stream equality is not required because capture gaps are factual
and must not be imputed.

The first v16 pair is development evidence and failed its committed raw-root
gate on two time-stopped samples. BulletManager and Player freeze during time
stop while later-recorded source state can still change, so that clock cannot
witness a completed calc there. v17 omits those inactive roots as gaps and
positively defines the physical comparison; raw ECL/source/RNG facts remain
forensic and forbidden actor inputs. The replacement criterion was committed
before the fresh `silentselene-th06-75505` confirmation pair.

That fixed pair passed without changing the criterion. It shared 99.9802% of
the smaller root stream and 99.9663% of its action changes, with zero
portable-physical or action-witness mismatch across all six stages. Two raw
enemy-record mismatches were forensic only. Schema v17 is therefore admitted
as the current replay observation boundary; this does not assert raw source
determinism or admit legacy corpora.

Passing one loadout did not prove that every adapter field domain was correct.
Serial all-shot acquisition subsequently exposed two independent recorder
assumptions: the replay header stores a combined character/shot byte, and a
fired Marisa-B type-3 laser can have signed source height during orb
interpolation. Both attempts failed closed before learner admission. The
corrections recompose runtime loadout identity and preserve the finite signed
laser fact; they add no shot-specific policy behavior and do not normalize or
omit the source state. One complete post-fix Marisa-B playback has now passed
the original-Wine audit, but its reproducibility gate remains open until an
independent matching playback passes the unchanged differential.

### RQ2: Is expert control predictable from portable factual history?

With RQ1 passed, the question is whether a recurrent physical-event model can
predict expert actions across complete replay, player, shot-type, and source
groups. The first baseline uses whole-episode train/validation splits and
reports held-out action likelihood plus closed-loop relevant confusion and
lease-duration diagnostics. Replay is demonstration data, not randomized
action-effect evidence. The exact first gate is now frozen in
`config/expert_replay_bc_gate_v1.json`: all four SOC shot types train the
finite family, while two complete replays from player-disjoint Cactu and
KPnyanko are development validation.

Collection is evidence-gated rather than counted by downloaded files. The
tracked inventory currently admits paired canonical features for SOC Reimu-B,
Reimu-A, and Marisa-A. SOC Marisa-B has one complete post-fix Wine-verified
canonical candidate, but no paired differential or feature artifact; it
therefore remains the final unadmitted training episode before the two
player-disjoint development-validation episodes. No fit starts on the partial
split.

### RQ3: What portable history is needed to infer latent pattern phase?

Candidate history is derived from witnessed physical events: stable-slot
birth/death/age, motion changes, laser activation, enemy motion, items,
resources, damage, HITs, inputs, overrides, and shield-set changes. Stage,
spell, ECL, RNG, absolute frame, and source identity remain unavailable to the
actor. Stage or spell may be used only for offline stratification and error
analysis.

### RQ4: Is the action abstraction aligned with the control problem?

If fixed-direction intentions expose termination signal but no useful marginal
action effect, the next preregistered unit is a small generic closed-loop
option: relative waypoint or velocity, focus schedule, bounded duration, and
termination on observable physical events or shield revalidation. It must not
contain a named stage, boss, spell, coordinate route, or counterexample rule.

### RQ5: Does a frozen policy improve complete original-Wine routes?

Only after supervised learnability, wholly fresh confirmation, immutable
export parity, and a real-time control gate may a learned candidate enter a
Wine shadow/canary. Final claims come only from normal-speed, complete serial
routes.

## Data views

Raw facts are never deleted or relabelled. Derived products must declare one of
these views:

- **complete-hit-cost:** every physical HIT through the declared augmented
  complete-route collection protocol;
- **pre-first-HIT:** survival and no-hit occupancy diagnostics;
- **unpatched-equivalent:** roots before the original life-exhaustion branch
  would terminate the run;
- **patched-tail:** roots after the life-continuation patch has changed that
  branch; valid for recovery and complete-cost accounting, but not described
  as unmodified-game occupancy;
- **expert-replay:** original-Wine playback facts whose replay identity,
  completion, HIT count, Bomb count, version, and digest have been verified.

The same immutable episode may produce several views. View identity is part of
the derived schema and cannot be inferred inside a learner.

## Decision ledger

### Retain

- coherent paused-root Wine recorder and exact-PID input publication;
- dense algorithm-independent physical facts and immutable linkage;
- observed-hazard shield with its deliberately narrow certificate;
- known behavior probabilities and randomized-intention provenance;
- whole-episode splits, preregistration, fresh confirmation, and immutable
  export parity.

### Retire as active routes

- generic h12 encoder, width, seed, loss, calibration, and token-cap sweeps;
- treating the action-retained stratum as a causal gate;
- treating expected-HIT reduction as an NMNB-probability claim;
- treating Practice Stage 4 occupancy as the complete-route distribution;
- the automatic sequence `h12 classifier -> IQL -> CQL`;
- parallel Wine collection until a new unchanged-criterion differential gate
  passes.

### Reject under this project

- headless/source reconstruction as teacher, branch generator, trajectory
  source, reward authority, or final evaluator;
- ECL prediction, future-birth envelopes, or stage/spell route tables in the
  online shield;
- hard-coded stage, boss, spell, frame, RNG, coordinate, or counterexample
  gameplay logic;
- fabricated alternate-action successors;
- Bomb use or first-HIT termination in training, canary, or promotion data.

### Defer behind evidence

- IQL, CQL, survival critics, ensembles, OPE, active collection, learned
  future-event models, MPC, DAgger-style expert queries, and exact-prefix
  branching;
- online hierarchy beyond a finite generic option set;
- TH08 transfer until the TH06 protocol has a validated policy interface.

## Development and confirmation discipline

Broad but finite development is permitted only inside a committed experiment
family. It uses frozen Wine development data and reports episode-level paired
results. A family ends with a decision, not an optimizer sweep.

Promotion uses a separately frozen specification and wholly fresh complete
episodes. Sample size is chosen by preregistered episode-cluster simulation,
not by counting correlated rows. Already viewed episodes never become fresh by
renaming a split.

## Current sequence and stop rules

1. Acquire replay files only through the hash-pinned source manifest.
2. Preserve the passed `silentselene-th06-75505` v17 pair and its differential
   as the recorder boundary. Do not use the rejected v16 pair as learner data.
3. Extend passive capture serially across the exact preregistered players and
   all four training shot types.
   Every source must pass its fixed original-Wine replay admission procedure.
   Keep source identity as provenance and split groups, never as an actor
   feature. At this checkpoint `75507` has one complete candidate captured at
   `cc935fa`; pair it only from that exact clean commit, or collect a wholly
   fresh two-run replacement at one later commit. Do not compare captures with
   unequal repository identity.
4. Run the committed smallest recurrent behavior-cloning family. On every
   held-out expert episode, physical history must beat frequency, action
   transition, action-history, and current-physics controls in both overall and
   action-change proper loss. Do not tune after viewing validation.
5. Treat imitation success as representation learnability, not causal action
   value or online safety. A closed-loop Wine canary remains separately gated.
6. Reformulate the action unit as generic closed-loop options only if the
   expert evidence isolates an action-horizon mismatch.
7. Admit future-event prediction only after held-out factual event prediction;
   predictions remain policy scores and never safety certificates.
8. Admit value learning only after representation, action unit, support, and
   fresh confirmation are adequate for its stated estimand.

This file is revised when the problem definition changes. Numeric experiment
narration belongs in immutable results and the concise historical index, not
in the active research program.
