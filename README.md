# Chrysalis

Train a language model from scratch on one RTX 5090. Each experiment gets five timed minutes to improve final held-out loss.

![Chrysalis experiment history with validation loss and five diagnostic benchmarks](progress.svg)

**Only lower final validation bits per byte wins.** Green marks accepted trials and the staircase tracks the best surviving winner. Amber marks ties and worse scores. The five diagnostic charts use independent scales and show their latest scores in blue. MMLU measures bits per byte on the correct answers to 1,000 questions. CORE averages accuracy across 22 tasks after adjusting each for chance. Zero is chance and one is perfect.

Read left to right by experiment number. Each panel shows its latest available measurement. Missing scores leave gaps. The runner and confirmed deletions rebuild this view from [results.tsv](results.tsv). To regenerate it from a checkout without weights or training data, run `python3 progress.py`.

## Start on the rental

Read the [team agreement](AGENTS.md) and [trial procedure](program.md). In `/root/chrysalis`, run `.venv/bin/python run.py verify` to check input layout and row sizes and locate the champion. Only run training with an authorized budget.

On a fresh Ubuntu 24.04 rental with Python 3.12 and a CUDA 13 driver, `bash box.sh` installs dependencies and prepares missing inputs. It downloads real data and consumes rental time. Run it only with a setup budget. It never starts training. Dashboard deletions update the rental record and graph. GitHub shows the last separately published snapshot. Run `python3 series.py` to inspect history without weights. Resuming an existing series requires its rental artifacts and original GPU. A new, empty series starts with the stock recipe.

- **First trial** — `.venv/bin/python run.py run "Stock teacher-free baseline"`
- **Next trial** — `.venv/bin/python run.py prepare`, edit the draft, then `.venv/bin/python run.py run "Your hypothesis"`
- **Monitor** — [private dashboard](http://127.0.0.1:8686/) through the SSH tunnel. Training traces are diagnostics. The playground lists the accepted checkpoint once one exists.

[Input provenance](RECONSTRUCTION.md) describes the reconstructed corpus. Historical GitHub results use a separate protocol. This workflow adapts the [autoresearch experiment loop](https://github.com/karpathy/autoresearch/blob/master/program.md) and [timing reference](https://github.com/karpathy/autoresearch/blob/master/train.py).
