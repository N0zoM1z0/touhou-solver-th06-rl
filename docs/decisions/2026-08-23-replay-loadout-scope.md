# Replay loadout scope: combined header byte versus runtime fields

Status: recorder adapter defect fixed and original-Wine canary passed; fresh
complete Marisa pair required.

## Observation

The first original-Wine attempt for `silentselene-th06-75506` stopped before
creating a corpus root:

- artifact: `artifacts/wine-replay-silentselene-th06-75506-20260823T134335Z`;
- report SHA-256:
  `32d97daf33e64d6bb42e2d844b6602d91e4c5cc4b2da16c96bb2c7bcefec2732`;
- termination: `external-replay-header-scope-mismatch`;
- source header byte 6: `2` (`marisa-a`);
- zero trace rows, zero corpus runs, clean process cleanup, and restored replay
  slot.

This is recorder evidence only. It neither admits nor rejects the replay as an
expert episode.

## Diagnosis

The reconstructed TH06 reference shows the exact boundary. Replay creation
writes `character * 2 + shotType` to `ReplayData::shottypeChara`; replay load
sets `character = shottypeChara / 2` and `shotType = shottypeChara % 2`
(`../th06/src/ReplayManager.cpp`, read-only diagnostic source). The public
replay parser therefore correctly reports byte values `0..3`, while a live
snapshot deliberately stores two separate binary fields.

The recorder had compared the combined header value directly with only
`snapshot.shot_type`. Reimu values `0` and `1` could pass accidentally;
Marisa values `2` and `3` could never pass. The failure is a generic Wine fact
recorder adapter defect, not a learner, shield, replay-quality, or gameplay
failure.

## Decision

Keep the source manifest's raw `shot_type_byte` for byte-level provenance, but
name the controller contract `--expected-loadout-byte`. At the first witnessed
battle root compare it with

```text
snapshot.character * 2 + snapshot.shot_type
```

and continue storing `character` and `shot_type` separately in the portable
corpus metadata. All four mappings (`Reimu-A`, `Reimu-B`, `Marisa-A`,
`Marisa-B`) are covered by the focused pre-run test.

## Original-Wine canary

A clean-code 15-second diagnostic at commit `3fb7dc4` passed the corrected
scope boundary:

- artifact: `artifacts/wine-replay-silentselene-th06-75506-20260823T134736Z`;
- report SHA-256:
  `c4f9da179dca05bade5a5a7057e701ed68d1df5a3998824f4368ccb409a1207f`;
- 863 passive factual roots, all in Stage 1;
- recorded scope `difficulty=3, character=1, shot_type=0, stage=1`;
- zero HIT, Bomb, capture, cleanup, or residual-process failures;
- termination was the declared `external-replay-time-limit`.

The audit correctly rejects this intentionally incomplete route with
`stage-trajectory-incomplete`, `route-stage-coverage`, and
`episode-dataset-admission-failed`. It is diagnostic evidence only and is not
listed in the tracked admissions inventory.

## Next falsifier

Collect a fresh clean, complete serial pair for the preregistered `75506`
episode. Each member must independently pass the complete-route passive replay
audit, and their v3 paired differential must pass before feature derivation.
