# Paired replay factual gate

## Rejected assumption

Two normal-speed passive recordings of the same original-Wine replay do not
capture exactly the same set of frames. In the first Stage 1--2 comparison,
20,554 roots were shared, three occurred only in the first run, and two only
in the second. Every shared physical trace field compared at that point was
identical. Exact whole-stream digest equality therefore measures host sampling
schedule as well as TH06 behavior and is not an attainable evidence contract.

This does not permit interpolation. A frame absent from a run remains an
explicit observation gap, and no successor or action is invented for it.

## v16/v2 gate (failed)

Each playback must first pass its own complete-route v16 audit, including zero
HIT, zero Bomb, no drops, replay-record input-phase witness, bit-exact player
successors, exact executable identity, and cleanup. The paired comparison then
aligns roots only by factual `(stage, game_frame)` and requires:

- the same source, manifest, code, executable, native recorder, Windows
  Python, Wine, and configured-game identities;
- distinct physical episode IDs and shared roots in all six stages;
- at least 99% shared-root coverage relative to the smaller captured stream;
- at least 98% shared action-change roots relative to the smaller run's
  observed action-change set;
- zero dense physical mismatches on every shared root;
- zero replay cursor/input/action mismatches on every shared root.

Capture retry counters, capture timing, and temporally reconstructed laser
velocity are not cross-run physical equality fields. Exact raw laser records
remain in the comparison. Whole-stream digest equality is retained only as a
diagnostic and is not a pass condition.

The thresholds were fixed before the first v16 complete pair. That pair passed
both coverage bounds and had zero action-witness mismatch, but the gate
correctly failed on two time-stopped raw-source roots. The accepted attribution
and stop decision are in `2026-08-23-v16-paired-replay-failure.md`.

The v16/v2 criterion is now historical. It must not be weakened or
retrospectively declared passing. Its replacement must first fix the
time-stopped capture boundary, define physical equality positively rather than
calling every forensic source field physical, and pass on a wholly fresh pair.

## v17/v3 replacement gate (preregistered)

The implementation is checkpointed at Git commit `86f72c0`; the comparator
SHA-256 is
`905be51d7ac7c297bb7aa84c378afe9215de0a8650f14828b56efb7c0a43ce4e`.
Before inspecting any v17 complete result, the fresh confirmation source is
fixed to `silentselene-th06-75505`, replay SHA-256
`854e42a63fb203593235cca1082ce32ed8290b5eeeada167238b747dddfc4b6d`.

Each run must independently pass current-schema audit, all-six-stage
completion, zero HIT/Bomb/drop, exact input witness, active successor parity,
and cleanup. Time-stopped roots are omitted and conserved as factual gaps. The
pair must retain the existing 99% shared-root and 98% shared-action-change
bounds, cover all six stages, and have zero mismatch in either the explicit
`portable-instantiated-physical-observation-v1` projection or replay action
witness.

Raw snapshot equality is now a non-gating forensic diagnostic. It may expose
RNG, ECL, source-record, address, or capture-derived differences, but none of
those fields may enter the actor. This change is a corrected estimand, not a
retrospective pass: the viewed `75508` pair remains failed development
evidence, and only the fresh fixed pair can open cross-player collection.

## Fixed v17/v3 result (passed)

The fresh `75505` pair passed the criterion unchanged. It shared 80,760 roots
(99.9802% of the smaller stream) and 8,891 action changes (99.9663%), covered
all six stages, and had zero portable-physical or action-witness mismatch.
Two non-gating forensic mismatches were both confined to raw enemy-source
records. The differential SHA-256 is
`5b28a66a9372c02fc732cdcddf84f9244dd16193ab32685334b6dd1acbbdb3c1`.
The evidence and implications are recorded in
`2026-08-23-v17-paired-replay-pass.md`.
