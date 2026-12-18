# Notes

Working notes for the project. The root [README](../README.md) is the short version; this folder is where detail lives.

| File | What it is |
| --- | --- |
| [`status.md`](status.md) | What has been done, what was decided, what's next. Update this first. |
| [`plan.md`](plan.md) | The research plan, evaluation protocol and open questions. |
| [`results/`](results/) | Results: Gihwan's baselines (copied as-is from Slack) and our own checks and stage results. |
| [`log.md`](log.md) | Dated log of discussions and decisions. Newest entry at the top. |
| [`specs/`](specs/) | Experiment specs: what to run, how to measure it, when it is done. |

## Conventions

- One topic per file. Date entries in `log.md` as `YYYY-MM-DD`.
- Say where a number came from (who ran it, which script or file). Results in `results/` are copies; the source of truth is the evaluation code that produced them.
- When a decision is firm enough to be hard to reverse, promote it to an ADR in `docs/adr/` and link it from `log.md`.
