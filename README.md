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
- The h12 randomized-intention target is almost entirely mediated by future
  control dead end on the frozen corpus. It has not established stable relative
  action value.
- No learned policy has run online. Export, Wine canary, and value learning are
  blocked.
- The active experiment is one finite temporal mediator-factorization test.
- The next data program is reproducible acquisition and original-Wine
  verification of public expert NMNB replays for recurrent behavior cloning.

Read [START_HERE.md](START_HERE.md), then
[docs/RESEARCH_PROGRAM.md](docs/RESEARCH_PROGRAM.md). Replay acquisition and
use are documented in [docs/REPLAY_CORPUS.md](docs/REPLAY_CORPUS.md).

Run repository checks with:

```bash
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
```

The repo tracks source metadata, download/verification tools, and the canonical
paper. It never tracks game assets, replay files, corpora, Wine prefixes,
traces, logs, fitted models, or other generated artifacts.
