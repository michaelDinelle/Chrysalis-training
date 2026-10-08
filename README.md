# Chrysalis

A language model trained from random initialization on one rented RTX 5090: a hybrid of Gated DeltaNet and gated
attention with a mixture of experts, built from the open labs' newest techniques and meant to scale out unchanged.
`chrysalis/model.py` and `train.py` are the whole recipe.

There is one model. The code at the last commit is the champion, and `champion.json` holds its scores.

## How it runs

- **The box only trains.** `train.py` takes no settings. Steps, tokens, data mix, teacher, schedule and a checkpoint
  at each quarter of the run are all in the code.
- **The Mac does the rest.** `.venv/bin/python run.py` runs the working tree as a challenger:
  - it syncs the code to the box and starts training;
  - it pulls the log and each checkpoint, and scores the checkpoint with `score.py` on Metal;
  - it serves the dashboard at http://localhost:8686 and gives the verdict.
- **The scores** are the loss on the correct answers of CORE (DCLM's 22 tasks); bits per byte on the MMLU, GSM8K, MATH
  and HumanEval reference answers; and bits per byte on held-out rows of every training source.
- **Becoming champion.** A challenger has to beat the champion on all six scores and on wall-clock. Otherwise its
  files are deleted, and its training code goes back to the champion's.

## Setup

```bash
./box.sh root@HOST PORT
```

## Playground

```bash
bun run playground/src/server.ts
```

It opens at http://localhost:8688 and serves every checkpoint in `runs/` with `serve.py` on Metal.
