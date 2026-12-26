# Chrysalis

Lower final held-out bits per byte (BPB) at the same compute budget. Each published model revision must reproduce its champion from scratch. Keep the tree small. For each file, identify the behavior it enables or protects. Remove dead paths and put small helpers beside their callers.

## One published model revision, one point

Keep the original baseline and exactly one final champion per published model improvement. A research session may try many candidates. Intermediate winners, losses, ties and failures are temporary. Documentation, cleanup and other commits that ship no new champion add zero points.

Before publishing, preserve all previously published points and their checkpoints. After evaluation, use `delete_run.delete_run` to remove only this session’s temporary rows and run directories, including superseded checkpoints. Set the new winner’s parent to the previous published champion with `series.write_rows`. If nothing improved, keep the published history unchanged. Verify the remaining checkpoints, dashboard, `results.tsv` and all six SVG panels agree before committing the final recipe and results together. Never hide a row only in the graph.

## Working agreement

- Work on the rental in `/root/chrysalis` on `rental-only`. Keep all project files, inputs, weights, logs, scoring and services there. Use SSH for control and private viewing. Keep credentials off the rental.
- Check the working tree, actual implementation, data, prior results and relevant primary research before an experiment. Preserve user edits. Get authorization before spending, experimenting, changing the rental, committing or pushing. Check the GPU, price and stop deadline. Include startup, evaluation, storage and idle time in cost estimates. No unattended batches.
- Ask for explicit approval before changing dashboard or playground UI. Show the exact diff and purpose first if scope is unclear. Check both interfaces before and after. Preserve CUDA math and public interfaces unless asked. Inventory downstream consumers before deleting behavior. A ranking change never authorizes dropping evaluations.
- Use one hypothesis per trial. Keep the physical RTX 5090, data, tokenizer, timing, objective and evaluation fixed within this series. Start fresh at seed 0 without teachers or saved initial weights. Never tune on held-out examples. Keep test fixtures isolated from real runs.

## Run one authorized trial

1. Check `git status -sb`, `.venv/bin/python run.py verify` and `tail results.tsv`. Inspect any existing draft or interrupted attempt before proceeding. Set `HOURLY_USD` if the rate changed.
2. With a champion, run `.venv/bin/python run.py prepare` once. Change only `candidate/model.py` or `candidate/optim.py`. Review the diff against `chrysalis/`. With an empty series, skip preparation and use the unmodified tracked recipe.
3. Run `.venv/bin/python run.py run "Hypothesis and expected effect"`. The runner consumes the draft, trains once, saves the terminal average and evaluates those weights. Complete all six measurements before another trial.
4. For pending or incomplete diagnostics, inspect the attempt's logs and retry only `.venv/bin/python run.py diagnose RUN_ID` within budget. Never invent a score. Reconcile a missing row after interruption before proceeding. Retain the checkpoint through evaluation. A completed discard releases its weights.
5. Verify again. Check the row, decision, tracked recipe, checkpoint, six dashboard values and README graph. Run `.venv/bin/python -B -m unittest discover -s tests` with the dashboard up. Review the full diff before publishing. Report the result, cost and uncertainties, then stop at the authorized limit.

## What counts

`results.tsv` is the only run history. The first valid trial establishes the baseline. Only a strict improvement in unrounded final validation BPB wins. During research, trial rows are provisional until the publication cleanup above. Training curves are diagnostic. A confirmed deletion removes the row and its files and clears direct parent links. A change of champion updates the tracked model and optimizer from the winning source. GitHub reflects the last published commit.

Each update covers 262,144 positions. The first 11 updates affect the weights and use the original context ramp. The continuous 300-second clock starts afterward and includes later compilation and host overhead. Finish the update crossing the limit. The number of steps can vary. Keep the schedule in `chrysalis/recipe.py` and `train.py`. Checkpoint writing, validation and diagnostics are outside the clock. Report both `wall_s` and `diag_s` and sum `cad` and `diag_cad` for estimated run cost.

Validation averages BPB equally across 20 sources, scoring all 32 rows per source with padding and metadata masked. Match [nanochat’s full CORE protocol](https://github.com/karpathy/nanochat/blob/master/nanochat/core_eval.py) on all 91,037 questions. Shuffle each task with seed 1337, draw ordered examples separately for each question with seed 1234 plus its shuffled index, and exclude the question itself. Average the 22 chance-adjusted task accuracies equally. Never cap tasks, shorten prompts or reuse fixed demonstrations to save time. MMLU scores the gold continuation, GSM8K and MATH score solutions, and HumanEval scores reference code without executing it. These four report BPB. All five diagnostics belong to the same row and never decide a win.

## External reference (nanochat, sometimes called NanoGPT here)

Use the one `status=reference` row in `results.tsv`. The dotted line in each of the six charts comes from that row. Keep it outside the revision count, champion selection, deletion of Chrysalis runs, training cost and playground. A new champion, graph rebuild, code checkout or missing row never authorizes a paid run.

**Match training data and evaluation before comparing scores.** A run on nanochat’s default ClimbMix corpus is invalid for this series, even with identical hardware, training time and tests.

- Use the same `data/train` files for all 20 sources, the same 65,536-token `tokenizer/`, seed 0 and the shared `Rows` loader. Follow `chrysalis/recipe.py` for source weights and timed phases. Match 2,048 positions per row, eight-token bags in the first phase, metadata and padding masks, document boundaries, context ramp and 262,144 positions per update. Never download a substitute corpus or train another tokenizer for this comparison.
- Use one idle RTX 5090. Start both models from scratch. Apply 11 untimed updates, run the continuous 300-second clock and finish the crossing update. Fixed time allows different row counts. Report actual steps and tokens including warm-up and the bag multiplier. Verify coverage by replaying the seeded sampler from the logged phase lengths. Disclose repeats or missing rows. Never claim the ordered sequences were identical without checking them. Describe d6 as adapted to the shared inputs. It retains the nanochat blocks and optimizer, so the result compares training recipes.
- Evaluate the final weights on the same 640 validation rows and all five diagnostics specified above. Never substitute a subset or use CORE alone. Time the whole evaluation including startup. Target under 120 seconds. If the data, tokenizer, clock, hardware or scoring differ, withhold the comparison. Verify that all six dotted lines agree with the sole reference row and both the champion and model history are unchanged.

- Reuse the record by default. Only re-record if the comparison became invalid or the user explicitly requests it. Explain why and get fresh approval for one paid action. Never start it from setup, tests, the dashboard, rendering, the training loop or a scheduled job.
- For an evaluator correction, prefer `.venv/bin/python -B compare.py --rescore` on the original rental with its saved weights. This command must stop if the weights are missing. Apply the same scoring correction to all retained checkpoints.
- For a necessary fresh comparison, check the matching GPU and rate, data separation, clock, budget and complete evaluation first. Preserve any existing `.cache/nanochat-d6` directory before an approved replacement. From the rental terminal run `.venv/bin/python -B compare.py --once`. Confirm with `RUN ONCE` only for the approved action. Never pipe input, fake a terminal, retry training automatically or pick the best of repeats.
- Get separate approval before publishing.

## Rebuilding inputs

This teacher-free series uses a reconstruction of the historical mix. The earlier ranked corpus and original repacker were unavailable. Historical scores belong to a separate series. Keep the pinned 12 revisions and 43 shard paths in `prep/sources.py`, including the public synthetic sources. The first shard supplies validation. Single-shard sources reserve a prefix. Deduplicate within each pool and filter overlap against the evaluation suite. Pack directly at 2,049 tokens or eight times that for bags. The 760-update reference in `prep/build.py` sizes the pools with 4% headroom. Verification checks layout and row sizes only.
