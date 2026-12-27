<p align="center"><img src="dashboard/logo.svg" alt="Chrysalis butterfly" width="96" /></p>

<h1 align="center">Chrysalis 1</h1>

<p align="center"><strong>A small language model trained from scratch on a single RTX 5090.</strong><br/>
Blood · CUDA · Sparse experts · WebAssembly</p>

## Benchmarks

<!-- chrysalis:comparison -->

The public comparison is pending. Development runs stay separate.

<!-- /chrysalis:comparison -->

<details>
<summary>How to read the comparison</summary>

The rose bars show the frozen Chrysalis model. Purple shows the [reported Superintelligence 1 v1.1.0 results](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/benchmarks/v1.1.0_results.json). The other bars give context from [its three figures](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/README.md#benchmarks). These figures come from different training and evaluation setups. They are not controlled speed or compute comparisons.

We use the eight public splits in [the data recipe](post/data.sql). The six multiple-choice tasks follow the [evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks) prompt and scoring conventions with zero demonstrations. Each choice gets a full-vocabulary log likelihood. ARC-Challenge and HellaSwag divide by the choice length in characters. WinoGrande scores the common sentence ending after each substituted subject. Both raw and normalized counts are retained wherever the reference lists both. The comparison uses the same metric for each model in each row.

The math rows use one greedy response. Eight additional samples at temperature 0.85 give the voting and pass rates. Majority voting picks the most frequent parsed answer, breaking ties by first appearance. Pass @ 8 measures whether **any** of the eight answers was correct. Each completion has a 512-token limit. A deterministic parser checks the final answer, with no external solver, generated code execution or answer selection using a test label. The [GSM8K](https://huggingface.co/plasmova/Superintelligence-1/blob/70e467888ffab559bf556237a2fb77a65d3230b5/.eval_results/gsm8k.yaml) and [MATH-500](https://huggingface.co/plasmova/Superintelligence-1/blob/70e467888ffab559bf556237a2fb77a65d3230b5/.eval_results/math_500.yaml) release notes identify greedy scores. The author does not supply a complete executable recipe for these math results, so exact prompt, parser and voting parity is unverified.

The reference also lists GPT-3 175B at 5.2% and MobileLLM-R1 140M Base at 4.6% on competition math, OPT-125M at 31.3%, GPT-2 124M at 31.1% and Pythia 160M at 30.2% on HellaSwag, and Pythia 70M at 53.2% on PIQA. Those historical numbers are shown as reported.

</details>

## Release architecture

The [Iris recipe](post/base.env) uses 16 independent 256-wide layers and 4 heads, with 72,441,224 stored parameters and 11,590,784 active in the blocks. That second count excludes lookups, the copy mechanism and the full vocabulary projection. Each token routes to 2 of 8 experts in every block. Alternating recurrent and attention layers share a continuous residual stream. [Learned gates](native/iris.cuh) control each head and mix the first attention layer’s values into later ones. Training uses NVFP4 for wide QKV projections, with BF16 expert arithmetic, backward and evaluation.

The release starts from scratch on a separately screened copy of the source pools. It uses 76,293 batches of 262,144 positions, or **19,999,752,192 individual positions**. Each position has a full-vocabulary prediction. Text targets exclude padding, control symbols and masked labels. This is a token budget, separate from the timed research runs below.

## Pretraining research

Chrysalis measures how much a language model learns in an hour on one RTX 5090. Lower held-out validation bits per byte (BPB) wins. Each model starts from scratch with seed 0.

![Four training budgets across published revisions, the scaling comparison and five diagnostic histories](progress.svg)

The [results table](results.tsv) drives the chart, dashboard, record holders and playground. The four colors track checkpoints from a single run at 5, 15, 30 and 60 minutes. The scaling panel plots elapsed training time for the current and previous overall champions and the adapted [nanochat d6](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) reference.

The lowest unrounded 60-minute BPB determines the overall champion. Each shorter budget has its own record. Any verified model that sets a record keeps its revision, even when another model beats it later. Ties keep the incumbent. The historical standalone five-minute measurements remain in the table under their original IDs. They used their own cooldown and are excluded from the hour curves.

**Data disclosure.** An additional check against the eight public tasks found short matching questions in the research corpus, sometimes with multiple answer choices nearby. Treat its task diagnostics as exploratory. The 20-source loss holdout is separate. No weights from these trials initialize the public candidate. The [release filter](post/screen.blood) removes entire matching document segments in a copy, leaves the originals intact and checks the copy again. It checks normalized 13-word windows, shorter public questions of at least three words and exact 10-token prompt prefixes. For one- and two-word prompts, the filter requires a matching choice in the same segment. It checks every choice without consulting the answer key. Isolated common words, paraphrases and fragments can remain.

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

The historical cohort used `data/train` and allowed row reuse. Its recorded scores and weights stay intact. New trials use `data/v4` under `fresh-60-v4`. The active cohort contains the completed fresh-data rebaseline. Never compare scores across those protocols as a model improvement.

The native engine uses a [Blood controller](main.blood) and [CUDA kernels](native). [The recipe](recipe.env) and [recipe identity](identity) identify this revision. [The shared runner](control/trial.blood) takes an explicit engine name and a fresh UTC run ID of the form `YYYYMMDDTHHMMSSZ-xxxxxx`, where the suffix is six lowercase hexadecimal digits.

From the checkout root, run one authorized trial in an interactive terminal with `HOURLY_USD` set to the actual hourly rate. Pass the full path to the chosen, built revision as the last argument for native engines. The archival engines use the original source pinned in Git.

| Engine | Recipe |
| --- | --- |
| `historical-v1` | Chrysalis V1 at `370a366` |
| `historical-v2` | V2 stabilized, from `87dce62` with the corrections above |
| `nanochat-d6` | The matched d6 adapter at `4880eff`, for explicit reference runs only |
| `v3` | The frozen sparse recurrent model in this checkout |
| `adaptive` | The hierarchical research model when its source is selected |

Use `./lab run ENGINE RUN_ID [NATIVE_SOURCE]` for one fresh hour. For an evaluation retry on the original rental, use `./lab eval RUN_ID`. The desktop only needs a private SSH connection. Run `bash dashboard.sh` on the rental and open the [private dashboard](http://127.0.0.1:8686/) through the SSH tunnel. Its Playground tab shares the same server and GPU lease.

## Post-training

The [corpus run](post/base.blood) uses each selected packed row once. Its source transitions are fixed by the available rows. The first pool is read as single tokens. It saves optimizer state, data cursors and weights every 2,000 batches. The [supervised pass](post/train.blood) trains on responses and their end markers. Packed documents have independent causal boundaries. The [reinforcement pass](post/rollout.blood) samples eight completions per training question, verifies the final answer, and assigns each completion its reward minus the mean of its seven peers. Only groups with different rewards supply a policy gradient. The training code has no access to official answers through the rollout input.

[Preparation](post/fetch.sh) pins public inputs, converts Parquet locally with the DuckDB CLI and uses the same Blood tokenizer and exclusion checks. Data includes GSM8K and MATH training solutions, MetaMathQA variants linked to source questions, Orca Math, SmolTalk, SQuAD, ARC training examples and CommonsenseQA. These include synthetic solutions. Zero demonstrations describes evaluation prompting. It does not mean the task was absent from training. We partition original math questions before admitting variants and exclude matching held-out questions and passages. Near duplicates and paraphrases can remain.

The optional practice phase adds [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) by Toshniwal et al. and [QASC](https://huggingface.co/datasets/allenai/qasc) by Khot et al. Both dataset cards specify CC BY 4.0. We filter the first training shard of the one-million-example OpenMath subset for compact, consistent worked solutions and turn the QASC training split into short questions with or without supporting facts. These examples pass through the same overlap filter as the rest of supervised training. A matching final answer does not validate every reasoning step.

Each step below is an independent operation on the rental. Setup and the web app do not launch any of them.

| Operation | Explicit command |
| --- | --- |
| Prepare inputs | `bash post/fetch.sh` |
| Screen each release pool and check the result | `bash post/screen.sh` |
| Start release pretraining | `bash post/run.sh base scratch iris16` |
| Resume an interrupted base from the latest saved cursor | `bash post/run.sh resume BASE_ID iris16` |
| Compare packed and interactive scores | `bash post/run.sh check BASE_ID parity` |
| Supervised fine-tuning | `bash post/run.sh sft BASE_ID broad` |
| Concise reasoning pass | `bash post/run.sh sft SFT_ID concise` |
| Additional practice | `bash post/run.sh sft SFT_ID practice` |
| Held-out development check | `bash post/run.sh dev MODEL_ID greedy` |
| Verifiable reinforcement learning | `bash post/run.sh rl SFT_ID loo8` |
| Score the frozen model once | `bash post/run.sh bench MODEL_ID frozen` |

Use the emitted run ID at each handoff. Allow space for both a pristine and a screened set of training files and for recovery checkpoints. Only the final public evaluation populates the comparison above. A development result cannot fill an official score. Post-training rows in `results.tsv` never enter the four pretraining series or select their champion.

## Live evaluations

In Overview, the release card follows one stage at a time. Its plots use actual reports from the worker. Switch between elapsed minutes, optimizer updates and positions, or drag to zoom. The recovery checkpoint indicator comes from the saved sampler. No dashboard request schedules evaluation or loads a model.

During supervised learning and reinforcement learning, the worker evaluates the current weights after the first whole batch crossing 25%, 50%, 75% and 100% of the stage's examples. These are in-memory checks at fixed weights. The optimizer waits, and the displayed cost includes grading. The latest partial counts have their own progress indicator. Only complete checks become points. The charts show the parent at zero when its full development result is available on the same split.

* The fixed development set has 224 GSM8K and 181 MATH training-split questions held out before augmentation. The six multiple-choice splits contain 4,941 examples. Development checks use greedy generation, and never majority voting.
* [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) tracks full-vocabulary token loss and top-1 accuracy on its raw validation split with a 131,072-position budget. This follows the [reference's evaluation budget](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/data.py#L467-L487) with boundary masking and the Chrysalis tokenizer. Treat this as a language diagnostic. It was added after pretraining started, and token losses from different tokenizers cannot be ranked directly.
* The public tasks and the existing six-metric suite run against frozen weights. Their scores never feed the optimizer. A repeated training ID in `results.tsv` with status `dev-point` names a measurement of that stage, with the exact sample count and evaluation time. It never creates a second architecture.

The [MiMo RL portal](https://mimo.xiaomi.com/rl/) informed the split between training traces, the rollout feed and measured outcomes. A relative reward update needs both successes and failures within a prompt. Overview shows that fraction along with generation time, response length, clipping at the token limit, parse rate and entropy of the full policy distribution.

## Live interfaces

`make app` builds a single native Blood server, a WebAssembly client and the isolated GPU workers. [Blood’s browser host](https://github.com/anomalyco/blood/tree/f3fc22cb0beab5bef698feaf274a7d472deb61af/pkg/ui/web) draws the charts. Browser bindings handle input, accessibility, networking and graphics. The server binds to loopback. Overview combines the pretraining and post-training cards. The dashboard reads measured scores from the same [results reader](control/results.blood) as the graph and playground. The live clock is an estimate between trainer samples.

`./lab audit` verifies retained files and measurements on the rental. `./lab graph` prints the current SVG. The playground loads weights only when someone requests a completion.

## Scaling

[The NCCL launcher](launch.sh) partitions each 262,144-position batch across 1, 2, 4, 8 or 16 ranks. Multi-node runs require shared inputs, output and a private rendezvous directory. Build for each host with the appropriate CUDA target. `make SM=103` cross-compiles for B300. The adaptive hardware controller requires one GPU. The published measurements apply only to the matched single-5090 cohort.
