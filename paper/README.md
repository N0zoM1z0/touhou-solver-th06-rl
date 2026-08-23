# Research paper

The paper is maintained in LaTeX. From any directory, run:

```sh
./scripts/check_paper.sh
```

The canonical, tracked PDF is `paper/main.pdf`. Intermediate files stay under
the ignored `paper/build/` directory. `./scripts/clean_paper.sh` removes only
that generated directory and leaves the tracked PDF intact.

The paper is a concise synthesis of the evolving problem definition, research
questions, component boundaries, decisive evidence, and next falsifiable
solution. It is not an experiment log. The canonical live decision record is
`docs/RESEARCH_PROGRAM.md`; immutable settings and numeric results belong in
`experiments/` and ignored hash-bound artifacts.

The final h12 experiment, L2r, tested a factual temporal mediator
factorization. It strengthened state-danger prediction but did not establish
episode-stable relative action value and failed its frozen probability-bound
gate. h12 action ranking is therefore retired. The active boundary is paired
shared-root original-Wine verification of public expert replays under the v16
input-phase witness, followed only on success by a preregistered
complete-episode recurrent behavior-cloning baseline.
