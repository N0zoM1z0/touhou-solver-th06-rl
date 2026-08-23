# touhou-solver-th06-rl

A Wine-only research agent for original Japanese TH06 1.02h, aiming at a
complete Lunatic no-miss, no-bomb route and a learning protocol that can later
transfer to TH08. Offline RL is a candidate, not a presupposed answer.

The system owns three components:

1. a coherent original-Wine fact recorder and immutable episode corpus;
2. a bounded shield over already-instantiated physical hazards;
3. an offline learner/export path whose immutable scorer may rank only the
   shield-admissible set.

The project is **capture-complete, not prediction-complete**. The recorder
captures original gameplay facts exactly. The shield makes no claim about
future hazard births. Unknown future dynamics belong to learning; stage,
boss, spell, ECL, RNG, source address, and run identity are forbidden actor
inputs.

## Current research state

- Serial original-Wine capture, complete-route HIT/Bomb accounting, causal
  decision rows, randomized h12 action-intention collection, and immutable
  corpus linkage have passed their gates.
- The shared-host serial/parallel differential failed exact factual equality;
  parallel evidence collection remains disabled.
- Physical h12 HIT risk is learnable from portable observations. Bounded
  current objects and short history improve state-danger representation.
- L2q-v2 nevertheless produced zero joint passes: action-relative improvement
  was not stable across complete development episodes and reversed while the
  assigned action remained executed. No learner has been authorized for fresh
  confirmation, export, a Wine canary, or value learning.
- The next boundary is not yet preregistered or running. It is one factual
  temporal-target experiment that separates action-end/control-dead-end and
  HIT-offset hazards while keeping realized future lifecycle facts as training
  labels only.

The latest formal decision is
`history-object-centered-family-failed-no-value-learning`; its result SHA-256
is `9f02b9f2aac9518e9460b0d4fd731095722c75658815623992d27bfd764b280c`.

## Where to read

- [START_HERE.md](START_HERE.md) — current checkpoint and allowed next work.
- [paper/main.tex](paper/main.tex) — complete research questions, experiment
  ledger, results, and rationale; [paper/main.pdf](paper/main.pdf) is canonical.
- [docs/ONLINE_OFFLINE_SAFETY_CONTRACT.md](docs/ONLINE_OFFLINE_SAFETY_CONTRACT.md)
  — component authority and non-negotiable online/offline boundary.
- [docs/IMMUTABLE_WINE_DATA_PLANE.md](docs/IMMUTABLE_WINE_DATA_PLANE.md) — raw
  episode and derived learner-data contract.
- [docs/WINE_ONLY_AUTONOMOUS_LEARNING.md](docs/WINE_ONLY_AUTONOMOUS_LEARNING.md)
  — current learner admission ladder, without the historical experiment log.
- [docs/PORTABLE_WINE_RUNTIME.md](docs/PORTABLE_WINE_RUNTIME.md) and
  [docs/WINE_RETAIL_VALIDATION.md](docs/WINE_RETAIL_VALIDATION.md) — runtime
  provisioning and original-retail execution.

Run the repository checks with:

```bash
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
```

No new collection, fit, export, or Wine policy run is authorized merely by
the presence of implementation code. Each experiment requires a committed
preregistration and an immutable result chain.
