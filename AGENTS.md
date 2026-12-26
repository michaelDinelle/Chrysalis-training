# Why Chrysalis exists

We want the best generalization from scratch for a fixed amount of compute and money. We measure progress by reducing final held-out bits per byte (BPB) across comparable experiments.

## Standing agreement

- Require explicit user approval before changing dashboard or playground UI. README, scoring and backend requests grant no UI permission. If scope is unclear, stop before editing and show the exact proposed diff and its purpose for approval. Check frontend diffs before and after, preserving unrelated edits.
- Work entirely on the rental in `/root/chrysalis` on `rental-only`. Keep source, inputs, training, scoring, dashboards, logs, weights and outputs there. Use SSH for control and private viewing. Never copy project files locally or expose credentials.
- Inspect the working tree, data manifests, real code, past results and relevant primary sources first. Resolve routine issues independently and verify results. Ask only for genuine blockers or consequential scope changes. Preserve user edits. Get authorization before spending, experimenting, changing the rental, committing or pushing. Allow for startup, evaluation and idle charges in the budget.
- Follow [program.md](program.md) for every trial. Test one evidence-based hypothesis against the accepted recipe. Initialize fresh with seed 0. No teachers, saved initial weights or extra training. Preserve kernels, dashboard and playground interfaces unless explicitly requested. Never hide outcomes through UI changes.
- Freeze hardware, timing, data, tokenizer, scoring and protocol for this series. Never tune against held-out examples. Keep fixtures in temporary isolated directories. Tests cannot establish a baseline.
- [results.tsv](results.tsv) is the sole append-only history. The first valid full stock trial establishes the baseline. Each valid attempt has exactly one final held-out score. Keep only a strict unrounded improvement. Preserve ties and worse scores. Failures and refusals never win or add graph points. The README plots final scores across experiments. Within-run loss is diagnostic only.
- Finish by verifying the row, decision, source, checkpoint and README view as described in [program.md](program.md). Report evidence, cost and remaining uncertainties. Stop when the authorized scope ends.
