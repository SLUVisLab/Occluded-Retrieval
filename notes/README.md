# Notes

Working notes for the project. The root [README](../README.md) is the short version; this folder is where detail lives.

| File | What it is |
| --- | --- |
| [`status.md`](status.md) | What has been done, what was decided, what's next. Update this first. |
| [`plan.md`](plan.md) | The research plan, evaluation protocol and open questions. |
| [`results/`](results/) | Results: the baselines author's baselines (copied as-is from Slack) and our own checks and stage results. |
| [`log.md`](log.md) | Dated log of discussions and decisions. Newest entry at the top. |
| [`specs/`](specs/) | Experiment specs: what to run, how to measure it, when it is done. |
| [`literature/`](literature/) | Literature reviews, each paper checked on its arXiv page. |

## Conventions

- One topic per file. Date entries in `log.md` as `YYYY-MM-DD`.
- Say where a number came from (who ran it, which script or file). Results in `results/` are copies; the source of truth is the evaluation code that produced them.
- **No real names** (the repo is public). People are named by GitHub username (`jmacd867`, `abby621`, `austin-carnahan`) or, without one, by role: *the baselines author*, *the WashU collaborator*. The handle-to-name map is in the gitignored `data/people.env`. Write usernames without `@`, so GitHub does not notify anyone.
- When a decision is firm enough to be hard to reverse, promote it to an ADR in `docs/adr/` and link it from `log.md`.
