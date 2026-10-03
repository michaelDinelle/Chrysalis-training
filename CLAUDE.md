# Notes for Claude

Read README.md and RECIPE.md first. The research notes in research/ are dated 2026-09-29. Re-verify anything time-sensitive, such as prices, tool versions and open issues.

## User

- Wants a state-of-the-art pretraining recipe built from the newest open-lab techniques, developed on one rented RTX 5090, then scaled to a large cluster once affordable.
- Hardware: binned M4 Max Mac Studio (14C CPU / 32C GPU, 36 GB), no Nvidia GPU. Rents 5090s on Vast.ai.
- Treats nanochat as an outdated baseline to beat, not something to build on.
- Prefers hand-written CUDA kernels. The evidence-based policy is in RECIPE.md §Kernels. Discuss changes to it; don't silently override it either way.
- Casual and direct; wants verdicts, not surveys.
- **The user owns budget and schedule.** Don't bring up cost or time, and don't push work to "later", a "next rental" or "the cluster phase". Build it now, in [ROADMAP.md](ROADMAP.md) order.
- **All compute runs on the rented GPU box, never the Mac.** That includes data prep, tokenizer training, tests and training. The Mac is only for editing and git.
  - Exception (the user's call, 2026-09-30): the inference stack runs on the Mac (MPS), including `serve.py`, the playground, `tests/test_generate.py` and CORE cross-checks, so it never touches a training run. Don't sync code to the box while a run or its final evaluation is using it.
  - Exception (the user's call, 2026-10-02): checkpoint scoring runs on the Mac too, so training has the whole GPU. The box only keeps every 1,000-step checkpoint (`rental/keep.sh`, started by `rental/launch.sh`); `eval/follow.py RUN` on the Mac copies each one, scores it and sends the scores back to the dashboard. `SCORER=box` restores scoring on the box.

## Working rules

- **Search before naming.** Find out what the current frontier is (release timelines, leaderboards, lab names) before naming models or techniques, because training data goes stale. Verify model names the user gives: "Qwen 4" was announced as in training on 2026-09-22, and the released preview was Qwen3.8-Flash-Next.
- **Primary sources.** Read tech reports, arXiv papers, model cards and repos. Cite URLs and mark anything unverified.
- **Benchmarks, not just loss.** Judge techniques on benchmarks too. Several labs found loss alone overstated or understated a gain (n-gram tables, NoPE, mHC variants).
- **Scale test.** A technique counts only if its compute multiplier holds across at least three ladder rungs.
- **Portable kernels.** Keep kernels portable across sm_120, sm_90 and sm_100. Use libraries first, Triton for custom kernels, and give every custom op a PyTorch reference and a numerics test.
- **Data licenses.** Use commercial-safe data only; no CC BY-NC sources.
- **Just fix it; commit only on approval.** When you notice something broken in this repo, fix it without asking first. Then show the result and wait for the user's yes before any commit or push (the user's call, 2026-10-01), so no trail of half-right commits builds up. Approval covers that one commit.
