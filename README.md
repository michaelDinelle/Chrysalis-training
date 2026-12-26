# Chrysalis

Train a language model from scratch on one RTX 5090. Each experiment gets five timed minutes to improve final held-out loss.

![Final validation bits per byte across experiments, lower is better](progress.svg)

Each dot is one completed comparable experiment in [results.tsv](results.tsv). Green marks a new record. Blue includes ties and worse results. Gaps indicate unscored attempts. The staircase tracks the best final BPB. The runner regenerates this image after each attempt. Rebuild it with `python3 progress.py`.

## Start on the rental

Read the [team agreement](AGENTS.md) and [trial procedure](program.md). In `/root/chrysalis`, run `.venv/bin/python run.py verify` to check the frozen inputs and locate the champion. Only run training with an authorized budget.

- **First trial** — `.venv/bin/python run.py run "Stock teacher-free baseline"`
- **Next trial** — `.venv/bin/python run.py prepare`, edit the draft, then `.venv/bin/python run.py run "Your hypothesis"`
- **Monitor** — [private dashboard](http://127.0.0.1:8686/) through the SSH tunnel. Training traces are diagnostics. The playground lists the accepted checkpoint once one exists.

[Input provenance](RECONSTRUCTION.md) describes the reconstructed corpus. Historical GitHub results use a separate protocol. This workflow adapts the [autoresearch experiment loop](https://github.com/karpathy/autoresearch/blob/master/program.md) and [timing reference](https://github.com/karpathy/autoresearch/blob/master/train.py).
