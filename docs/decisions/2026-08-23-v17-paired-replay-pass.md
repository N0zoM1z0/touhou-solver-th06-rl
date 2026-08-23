# Decision: admit the v17 replay observation boundary

Date: 2026-08-23
Status: accepted research decision
Component: Wine fact recorder

## Fixed question and evidence

The replacement gate asked whether two wholly fresh normal-speed playbacks of
Silent Selene replay `silentselene-th06-75505` in original Japanese TH06 1.02h
under Wine could produce repeatable portable physical facts and witnessed
actions under schema v17. The replay SHA-256 was fixed as
`854e42a63fb203593235cca1082ce32ed8290b5eeeada167238b747dddfc4b6d`.
Both runs used repository commit `107b5f59721572564dc78ab51376c45a035fc05d`;
the preregistered comparator SHA-256 was
`905be51d7ac7c297bb7aa84c378afe9215de0a8650f14828b56efb7c0a43ce4e`.

The two physical episode IDs were `20260823T092032Z-144944000` and
`20260823T100127Z-620685000`. Their Wine report SHA-256 values were
`9238bd79f136c9cb1a3232425621372f96c80b504b4ea7eabe74b410e1095bf2`
and
`744edef717cbc995f7404790836b6f5eaa2bc81ba0ee5112d00e73a30af10e92`.
Each independently completed all six stages with zero HIT, zero Bomb, zero
integrity error, exact active player successors, and clean process and replay
slot release.

The differential artifact
`artifacts/replay-differential-75505-v17-20260823.json` has SHA-256
`5b28a66a9372c02fc732cdcddf84f9244dd16193ab32685334b6dd1acbbdb3c1`.
The unchanged v3 gate passed:

- 80,760 shared roots, or 99.9802% of the smaller stream;
- 8,891 shared action changes, or 99.9663% of the smaller change set;
- all six stages and every fixed environment identity agreed;
- zero portable-physical mismatch and zero action-witness mismatch.

The whole-stream digests differed, as expected for independently sampled root
sets. Two shared roots had non-gating forensic differences: Stage 2 frame
8,938 and Stage 3 frame 10,037. Exact recursive comparison attributed both
only to `raw_enemy_records.data`; every portable physical and action field
agreed. These source-manager bytes remain forensic and forbidden to the actor.

## Decision

- Admit schema v17 plus
  `portable-instantiated-physical-observation-v1` as the passive replay
  observation boundary for this fixed retail adapter and recorder build.
- Close the replay-repeatability question at this boundary. The result does
  not claim raw source-state determinism and does not retroactively admit v14
  through v16 corpora.
- Begin serial cross-player and all-shot replay acquisition through the
  hash-pinned manifest. Every episode still requires its complete original-Wine
  audit and the replay admission protocol; missing roots remain gaps.
- Preregister and run the smallest whole-episode behavior-cloning learnability
  test once the fixed split has nondegenerate replay and player groups.
- Do not infer causal action value, natural-RNG NMNB probability, online policy
  quality, or a broader shield certificate from this pass. Parallel collection,
  value learning, export, and Wine control remain separately gated.
