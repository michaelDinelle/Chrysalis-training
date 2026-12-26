# One trial at a time

Read [AGENTS.md](AGENTS.md). Work from `/root/chrysalis` on the rental. Start every session with these read-only checks.

```sh
git status --short --branch
.venv/bin/python run.py verify
tail -n 10 results.tsv
```

Verify checks the protected files and shared inputs and identifies the latest accepted row, validating its source and checkpoint. Inspect any existing candidate and unresolved run directory before proceeding. Check GPU availability, remaining authorized trials, hourly price and stop deadline. Never launch unattended batches.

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

Save the terminal averaged model once. Score all 32 fixed validation rows per source, masking metadata and padding, and average BPB equally over the 20 sources. Scoring and checkpoint writing are outside training time. Wall seconds, estimated FLOPs, positions/s and estimated CAD at USD × 1.4339 are informational. Set HOURLY_USD to the actual rental rate if it changes. Controller timeouts are 1,800 seconds for training and 600 for scoring. Budget for verification and storage as well.

## Definition of done

Run verify again, inspect the appended row and confirm the README graph agrees. Rebuild with `python3 progress.py` if needed. The dashboard and playground use the same history. A keep must resolve to its recorded run's source and final weights. To reproduce a champion's evaluation with authorization and an idle GPU, enter its verified `runs/<run>` directory and run `../../.venv/bin/python -B score.py`. This reads the saved final checkpoint and prints the score without appending a trial. A fresh timed training repeat may complete a different number of updates.

For a failure inspect train.log, score.log and log.jsonl in that attempt, plus the controller error. Never promote partial output, edit history, bypass a hash mismatch or retry beyond budget. If the controller was killed before append, preserve the directory and reconcile the interruption before proceeding. Report the outcome and remaining budget. Repeat only while authorized.
