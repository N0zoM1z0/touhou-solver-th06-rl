# Replay loadout scope: combined header byte versus runtime fields

Status: recorder adapter defect fixed; fresh Marisa capture required.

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

## Next falsifier

Run a short original-Wine Marisa-A diagnostic. It must pass the first factual
root with runtime `(character=1, shot_type=0)` and may stop only at the declared
diagnostic time limit. Then discard it from learning evidence and collect a
fresh clean, complete serial pair for the preregistered `75506` episode.
