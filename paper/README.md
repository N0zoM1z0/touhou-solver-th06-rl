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
gate. h12 action ranking is therefore retired. The first v16 replay pair found
a time-stop completed-root defect, so it is failed development evidence.
Schema v17 omits those inactive roots as explicit gaps. Its fresh fixed pair
passed shared portable-physical/action equality, so the next boundary is
the frozen cross-player, complete-episode recurrent behavior-cloning gate in
`config/expert_replay_bc_gate_v1.json` and its serial Wine acquisition. Three
of four frozen training sources are pair-admitted. A source-backed recorder
fix has passed one complete Marisa-B playback, but that episode remains outside
the learner inventory until its second playback and fixed differential pass.
No behavior-cloning fit has started.
