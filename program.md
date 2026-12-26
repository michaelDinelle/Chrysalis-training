# One trial at a time

Read [AGENTS.md](AGENTS.md). Work from `/root/chrysalis` on the rental. Start every session with these read-only checks.

```sh
git status --short --branch
.venv/bin/python run.py verify
tail -n 10 results.tsv
```

Verify checks file presence and packed input sizes and identifies the latest accepted row, validating its source and checkpoint. Inspect any existing candidate and unresolved run directory before proceeding. Check GPU availability, remaining authorized trials, hourly price and stop deadline. Never launch unattended batches.

## First authorized trial

With no champion and no candidate, run the stock recipe once.

```sh
.venv/bin/python run.py run "Stock teacher-free baseline"
```

## Subsequent authorized trials

Use the record and diagnostics to choose one change with a predicted effect. Prepare a fresh copy of the last accepted source once.

```sh
.venv/bin/python run.py prepare
```

Edit only `candidate/model.py` or `candidate/optim.py`. Preserve public interfaces, literal configuration fields, data boundaries, seed, training objective and evaluation semantics. Review the diff against `runs/$(cat candidate/parent)/chrysalis/`. Replace the description below with the actual hypothesis.

```sh
.venv/bin/python run.py run "One change and why it should reduce final BPB"
```

The controller consumes the draft into a unique run directory. It never resets the tree. The next prepare starts from the newest keep. A discard or failure retains small source and diagnostic files and drops its weights. If a draft survives a refusal, inspect it before reusing it. Never overwrite another person's draft.

## Timing and scoring

On the same physical RTX 5090, each update processes 262,144 positions. CUDA synchronization brackets updates. Initialization and updates 0–10 including initial compilation are excluded. These updates affect the model. During warm-up the context window grows per microbatch on the original 760-update ramp, then continues by elapsed time to full context at 60%. The next update starts a continuous 300-second clock including later compilation and host overhead. Finish the first update crossing the boundary. The final count varies. Bag training ends at 20%, decay begins at 55% and metadata-free training begins at 85%. Prefix targets taper off by 66.7%. Each source wraps in its own frozen training pool if exhausted.

Save the terminal averaged model once. Score all 32 fixed validation rows per source, masking metadata and padding, and average BPB equally over the 20 sources. Scoring and checkpoint writing are outside training time. Wall seconds, estimated FLOPs, positions/s and estimated CAD at USD × 1.4339 are informational. Set HOURLY_USD to the actual rental rate if it changes. Controller timeouts are 1,800 seconds for training and 600 for validation and 2,400 for diagnostics. Budget for verification and storage as well.

## Complete evaluation before the next trial

Every valid trial runs the full [six-metric suite](AGENTS.md) outside the training clock. Final validation BPB alone determines keep or discard. The same final weights then supply five diagnostics. CORE averages chance-adjusted accuracy over the original 22 tasks. Score all alternatives for choice tasks and require exact matches for language modeling tasks. For MMLU, tokenize all choices to locate the shared prefix and score only the gold continuation. CUDA evaluates complete prompts independently, without the original shared Metal prefix cache. HumanEval scores reference text without executing it.

The controller atomically fills diagnostic columns in the same results.tsv row. diag_s and diag_cad accumulate separately from wall_s and cad. A pending or incomplete report blocks the next trial. Check the error and the run's diagnostics.log. With the existing evaluation budget, retry only the missing suite using the run ID printed by verify.

    .venv/bin/python run.py diagnose <run-id>

This checks the source paths, shared inputs, step, token count and nonempty weights. It never trains or appends a trial. Discards release weights only after all metrics are recorded. Use run.py verify to check [input layout](RECONSTRUCTION.md) and the accepted checkpoint.

## Definition of done

Run verify again, check all six values against the dashboard using `python3 -m unittest tests.test_benchmarks`, inspect the appended row and confirm the README graph agrees. Rebuild with `python3 progress.py` if needed. The dashboard and playground use the same history. A keep must resolve to its recorded run's source and final weights. To reproduce a champion's evaluation with authorization and an idle GPU, enter its verified `runs/<run>` directory and run `../../.venv/bin/python -B score.py`. This reads the saved final checkpoint and prints the score without appending a trial. A fresh timed training repeat may complete a different number of updates.

For a failure inspect train.log, score.log and log.jsonl in that attempt, plus the controller error. Never promote partial output, manually edit history, bypass a failed check or retry beyond budget. If the controller was killed before append, preserve the directory and reconcile the interruption before proceeding. Report the outcome and remaining budget. Repeat only while authorized.
