# Experiment work logs

Runtime experiment narration lives under the ignored `work_log/` directory.
Each experiment creates one directory named with its first UTC start time and
experiment identifier, for example:

```text
work_log/20260821T130000Z-l1-stage4-bc-v1/
  session.json
  events.jsonl
  analysis.md       # optional local synthesis
```

`session.json` binds the log to the repository commit, preregistration path and
hash, and immutable schedule. `events.jsonl` appends coarse experiment events:
episode attempts, admission or rejection, fit, online canary, and the final
decision. Per-process stdout, Wine traces, corpora, audits, fitted models, and
result ledgers remain in their declared ignored artifact locations.

Work logs are navigation and operational context, not scientific authority.
`analysis.md`, when present, is a local convenience summary under the same
ignored directory; it does not become a tracked result. Claims must be recorded
in immutable result artifacts and summarized in `HISTORICAL_EVIDENCE.md`.
Changes to the problem definition, estimand, or research sequence belong in
`RESEARCH_PROGRAM.md`; `paper/main.tex` synthesizes those questions rather than
duplicating the operational log. The complete directory is intentionally
ignored and must not be force-added.
