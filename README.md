# Chrysalis

Chrysalis measures how much a language model learns in an hour on one RTX 5090. Lower held-out validation bits per byte (BPB) wins. Each model starts from scratch with seed 0.

![Four training budgets across published revisions, the scaling comparison and five diagnostic histories](progress.svg)

The [results table](results.tsv) drives the chart, dashboard, record holders and playground. The four colors track checkpoints from a single run at 5, 15, 30 and 60 minutes. The scaling panel plots elapsed training time for the current and previous overall champions and the adapted [nanochat d6](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) reference.

The lowest unrounded 60-minute BPB determines the overall champion. Each shorter budget has its own record. Any verified model that sets a record keeps its revision, even when another model beats it later. Ties keep the incumbent. The historical standalone five-minute measurements remain in the table under their original IDs. They used their own cooldown and are excluded from the hour curves.

## What is measured

Eleven warm-up updates change the weights. The clock starts with update 12 and includes data movement, routing, optimization and synchronization. Each snapshot uses the first completed update that crosses its target. Snapshot I/O and scoring are timed separately. No intermediate cooldown interrupts the trajectory. A position can represent a group of tokens early in training. Counts include warm-up, padding and repeated input slots.

Each checkpoint gets the full suite. Validation averages the bits per byte of 20 sources, with 32 held-out rows per source. CORE reports chance-adjusted accuracy across 91,037 questions in 22 tasks. MMLU scores the correct answer. GSM8K, MATH and HumanEval score reference continuations. These four text losses use BPB. Only validation BPB selects records.

The one-hour **V2 stabilized** replay preserves the V2 architecture and update cadence. The five-minute peak learning rates produced nonfinite gradients in repeated long attempts. The matched replay scales each peak by √(300/3600) and uses the limiting zero derivative when the router’s softplus underflows to zero. The standalone V2 score keeps its original recipe.

## Reproduction

Use a full Git checkout on the rental with Ubuntu 24.04 x86-64 and a CUDA 13 driver. A checkout carries sources, recipes, the tokenizer and scores. Weights, packs and telemetry live on the rental. The default setup provisions the pinned validation inputs, legacy packs and build tools. The larger V4 stream is a separate, explicit preparation step. `bash box.sh --references` also provisions the original PyTorch environments for the historical engines. Neither command starts a training run.

```bash
bash box.sh
make stream
make verify
```

### Fresh data for V4

`make stream` retrieves revision-pinned upstream shards on the rental, filters and packs them in bounded batches, then verifies at least 20 billion eligible text targets across 20 sources. Allow room for the packed files and a protected copy. After an interruption the same command reuses completed sources. No setup command trains a model.

The [stream builder](prep/stream.blood) keeps the original 640 validation rows and checks their inputs and labels against the frozen scorer. It rejects exact held-out segments and contiguous 64-token validation matches, filters evaluation text, and checks packed text segments for exact duplicates across the corpus. Similar paraphrases can still occur. V4 streams from local read-only mappings with sequential lookahead. A source that runs out ends the trial with an error.

The historical cohort used `data/train` and allowed row reuse. Its recorded scores and weights stay intact. New trials use `data/v4` under `fresh-60-v4`. The chart and playground stay on the prior cohort until its full comparison set is remeasured and admitted together. Never compare scores across those protocols as a model improvement.

The native engine uses a [Blood controller](main.blood) and [CUDA kernels](native). [The recipe](recipe.env) and [recipe identity](identity) identify this revision. [The shared runner](control/trial.blood) takes an explicit engine name and a fresh UTC run ID of the form `YYYYMMDDTHHMMSSZ-xxxxxx`, where the suffix is six lowercase hexadecimal digits.

From the checkout root, run one authorized trial in an interactive terminal with `HOURLY_USD` set to the actual hourly rate. Pass the full path to the chosen, built revision as the last argument for native engines. The archival engines use the original source pinned in Git.

| Engine | Recipe |
| --- | --- |
| `historical-v1` | Chrysalis V1 at `370a366` |
| `historical-v2` | V2 stabilized, from `87dce62` with the corrections above |
| `nanochat-d6` | The matched d6 adapter at `4880eff`, for explicit reference runs only |
| `v3` | The frozen sparse recurrent model in this checkout |
| `adaptive` | The hierarchical research model when its source is selected |

Use `./lab run ENGINE RUN_ID [NATIVE_SOURCE]` for one fresh hour. For an evaluation retry on the original rental, use `./lab eval RUN_ID`. The desktop only needs a private SSH connection. Start `bash dashboard.sh` on the rental for [the dashboard](http://127.0.0.1:8686/) and `bash dashboard.sh playground` for [the playground](http://127.0.0.1:8688/). The playground reports that the GPU is busy during training and evaluation.

## Live interfaces

`make app` builds the native Blood services and the WebAssembly client. [Blood’s browser host](https://github.com/anomalyco/blood/tree/f3fc22cb0beab5bef698feaf274a7d472deb61af/pkg/ui/web) draws the charts. Browser bindings handle input, accessibility, networking and graphics. Both services bind to loopback. The dashboard reads measured scores from the same [results reader](control/results.blood) as the graph and playground. The live clock is an estimate between trainer samples.

`./lab audit` verifies retained files and measurements on the rental. `./lab graph` prints the current SVG. The playground loads weights only when someone requests a completion.

## Scaling

[The NCCL launcher](launch.sh) partitions each 262,144-position batch across 1, 2, 4, 8 or 16 ranks. Multi-node runs require shared inputs, output and a private rendezvous directory. Build for each host with the appropriate CUDA target. `make SM=103` cross-compiles for B300. The adaptive hardware controller requires one GPU. The published measurements apply only to the matched single-5090 cohort.
