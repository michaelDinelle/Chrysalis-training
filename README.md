# Chrysalis

Each model trains from scratch on **one RTX 5090 for five timed minutes** after 11 warm-up updates. The update that crosses the limit finishes. Only lower **final validation bits per byte** wins.

![Validation loss and five diagnostics by model revision, with the matched nanochat reference dotted across all six panels](progress.svg)

The first point is the Chrysalis baseline. Each later point is a published champion. The dotted lines show one [nanochat d6](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) run at the same budget. The [results table](results.tsv) holds its six measurements in a separate reference row. It never enters the champion race.

Both models use the same 20 packed training pools, 65,536-token vocabulary, seed 0, timed data mix, eight-token bags in the first minute and full evaluation suite. [The comparison code](compare.py) adapts d6 to these inputs while retaining nanochat’s transformer blocks and optimizer. The shared vocabulary brings d6 to 136.4M parameters. Training time is fixed, so updates and tokens consumed vary. Token counts include warm-up and count all eight tokens per bag. Setup, saving and evaluation are outside the five-minute clock.

[CORE](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md) follows nanochat’s full evaluation across 91,037 questions in 22 tasks. It averages chance-adjusted task accuracy. Higher is better. The other five charts measure bits per byte. Lower is better.

## Where things live

| Job | Code |
| --- | --- |
| Rebuild the inputs | [box.sh](box.sh) installs dependencies. [prep](prep) reads the pinned sources and packs them with [tokenizer](tokenizer). |
| Train the champion recipe | [chrysalis](chrysalis) contains the model, optimizer, CUDA kernels, data loader, tokenizer and schedule. [train.py](train.py) runs the updates. |
| Compare a trial | [run.py](run.py) handles one trial. [score.py](score.py) evaluates its final checkpoint. |
| Record and display results | [series.py](series.py) writes [results.tsv](results.tsv) and refreshes the [README graph](progress.py). The [dashboard](dashboard) and [playground](playground) use the same history. |
| Check the workflow | [Trials](tests/test_trials.py) cover promotion, fallback and deletion. [Scores](tests/test_scores.py) cover evaluation and retry. [History](tests/test_history.py) checks the dashboard and graph against the table. |

## On the rental

Run `.venv/bin/python run.py verify` to check the inputs, champion source and checkpoint. For a new trial, prepare a draft with `.venv/bin/python run.py prepare`. Only a win changes the tracked recipe.

A checkout includes the recipe and results. Weights, packed data and logs stay on the rental. Run `python3 series.py` to read the record or `python3 progress.py` to regenerate the graph without those artifacts. GitHub shows the last published snapshot.

### Recreate a commit's recipe

Use a fresh directory on an authorized rental with Ubuntu 24.04, Python 3.12 and a CUDA 13 driver. Export the commit without the live history so a repeat cannot alter the original series. Setup downloads data. Training uses 11 warm-up updates and five timed minutes, followed by evaluation. Step count and scores can vary.

```bash
replay=$(mktemp -d)
git archive HEAD | tar -x -C "$replay" --exclude=results.tsv --exclude=progress.svg
cd "$replay"
bash box.sh
.venv/bin/python run.py verify
.venv/bin/python run.py run "Reproduce the tracked recipe"
```

To view a rental privately, start `bash dashboard.sh` and forward [port 8686](http://127.0.0.1:8686/) over SSH. Run `dashboard/bun run playground/src/server.ts` for the [playground](http://127.0.0.1:8688/).

Inspired by [Karpathy’s autoresearch loop](https://github.com/karpathy/autoresearch/blob/master/program.md).
