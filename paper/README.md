# Research paper

The paper is maintained in LaTeX. From any directory, run:

```sh
./scripts/check_paper.sh
```

The canonical, tracked PDF is `paper/main.pdf`. Intermediate files stay under
the ignored `paper/build/` directory. `./scripts/clean_paper.sh` removes only
that generated directory and leaves the tracked PDF intact.

The document is a preregistered working draft: open experiments remain marked
open, and no result is promoted without an immutable Wine artifact.

`main.tex` is also the canonical algorithm decision record. It distinguishes
the NMNB goal metric from the initial expected-HIT optimization target, records
the causal decision-epoch learner unit, and gives every candidate representation,
algorithm, objective, and collection mechanism an explicit admission gate.
Speculative candidates are not active implementation merely because they are
listed in the paper.

L2o's bounded current-root family and L2p's fixed scalar-history family both
completed without an episode-stable joint action-evidence pass. L2q-v2 froze
the bounded observed-primitive addition to the fixed GRU-16 history,
including exact object-, action-, history-, and centering-ablation controls.
V1 halted before fitting when its zero-truncation guard rejected a 48-token
cap; v2 changes only that cap to 72 after a label-free all-root count audit.
It completed with object-representation gain but no episode-stable action gain.
The next unstarted boundary is a factual temporal target/mediator factorization;
online inference and value learning remain blocked.
