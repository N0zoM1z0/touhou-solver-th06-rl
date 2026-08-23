# touhou-solver-th06-rl

A Wine-grounded research agent for original Japanese TH06 1.02h. The
engineering milestone is a verified Lunatic no-miss, no-bomb route; the
scientific goal is its completion probability on fresh natural-RNG routes.

The system has three owned components:

1. a coherent original-Wine fact recorder and immutable episode corpus;
2. a bounded shield over already-instantiated physical hazards;
3. an offline learner/export path that can rank only shield-admissible actions.

The project is **capture-complete, not prediction-complete**. Unknown future
hazard births belong to learned causal history, never to an expanded online
safety claim. Stage, boss, spell, ECL, RNG, source address, and run identity are
forbidden actor inputs.

## Current state

- Serial Wine capture, complete-route accounting, and action/propensity
  linkage pass their gates. Parallel collection does not.
- Portable physical observations contain short-horizon state-danger signal.
- The preregistered h12 temporal factorization improved state-danger
  prediction but failed its overall bound and did not establish
  episode-stable relative action value. h12 action ranking is retired.
- No learned policy has run online. Export, Wine canary, and value learning are
  blocked.
- The first v16 replay pair is rejected development evidence: two
  time-stopped raw roots had no valid completed-calc witness. Its fresh v17
  replacement passed with 99.98% shared-root coverage and zero portable-
  physical or witnessed-action mismatch. Three of four frozen training
  sources are now pair-admitted. The fourth, Marisa-B, has one complete
  post-fix Wine playback but no paired differential or feature artifact. The
  active boundary is finishing serial cross-player/all-shot admission and then
  running the smallest whole-episode recurrent behavior-cloning learnability
  test. No fit has started.

Read [START_HERE.md](START_HERE.md), then
[docs/RESEARCH_PROGRAM.md](docs/RESEARCH_PROGRAM.md). Replay acquisition and
use are documented in [docs/REPLAY_CORPUS.md](docs/REPLAY_CORPUS.md).
Migration and backup boundaries are documented in
[docs/RESEARCH_ASSET_MIGRATION.md](docs/RESEARCH_ASSET_MIGRATION.md).
The h12 stop decision is recorded in
[docs/decisions/2026-08-23-h12-temporal-mediator.md](docs/decisions/2026-08-23-h12-temporal-mediator.md).

Run repository checks with:

```bash
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
```

The repo tracks source metadata, download/verification tools, and the canonical
paper. It never tracks game assets, replay files, corpora, Wine prefixes,
traces, logs, fitted models, or other generated artifacts.
