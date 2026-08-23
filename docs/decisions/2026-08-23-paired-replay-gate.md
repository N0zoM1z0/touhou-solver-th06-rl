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
