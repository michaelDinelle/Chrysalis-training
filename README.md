<p align="center"><img src="dashboard/logo.svg" width="119" alt="Chrysalis butterfly"></p>
<h1 align="center">Chrysalis 1</h1>
<p align="center">A 390.73M-parameter sparse language model trained from scratch on 20B tokens with one RTX 5090.<br>
<strong>Blood</strong> · CUDA · Sparse experts · WebAssembly</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#training-curves">Training curves</a> ·
  <a href="LICENSE">Apache 2.0</a> ·
  <a href="#for-agents">For agents</a>
</p>

<p align="center">
  <a href="https://x.com/michaeldinelle">X</a> ·
  <a href="https://ko-fi.com/michaeldinelle">Ko-fi</a>
</p>

## Benchmarks

Rose shows **Chrysalis 1**. Violet shows [Superintelligence 1 v1.1.0](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/benchmarks/v1.1.0_results.json) as reported by its authors. Hardware and tokenizers differ, so these scores compare accuracy only.

![GSM8K, one greedy answer per question](post/math.svg)

![ARC-Challenge and MATH-500](post/science.svg)

![SciQ, ARC-Easy and WinoGrande](post/general.svg)

<!-- chrysalis:ue -->

### UncheatableEval · October 2026

![Chrysalis V1 and Prime Intellect’s reference models at their estimated pretraining compute](post/compute.svg)

Chrysalis scored all 2,000 public code files. [Prime Intellect](https://www.primeintellect.ai/pretraining) scored a filtered subset of 894, so the losses are not directly comparable. The blue curve tracks INTELLECT-5-mini.

**Public set** · 7,500 documents · Lower BPB is better.

| Checkpoint | Overall BPB ↓ | Code BPB ↓ |
|---|---:|---:|
| Chrysalis V1 · 391M parameters · base | 1.186931 | 1.058691 |
| Chrysalis V4.1 · post-trained | 1.209053 | 1.086782 |
<!-- /chrysalis:ue -->

## Training curves

Each model trained for one hour on a single RTX 5090. Lower validation BPB is better.

![Validation BPB and five diagnostics at four measured training horizons](progress.svg)

Some historical training data overlapped with public benchmark questions. Treat those diagnostics as exploratory. The release used separately screened data.

---

**More from Michael** · [Chrysalis Inference](https://github.com/michaelDinelle/chrysalis-inference) for local inference and chat · [OaK](https://github.com/michaelDinelle/AlbertaPlanOaK) for continual learning

<a name="for-agents"></a>

<details>
<summary><strong>For agents</strong></summary>

### Public regression tests

Run `make regression` with Blood 0.0.23 on the PATH. This CPU-only check exercises the actual prompt generators and graders without model weights, a GPU or downloads. It checks 512 instruction requests and 768 capability requests per split, covering both splits. It tests the harness. A model score requires a checkpoint and the full evaluation environment.

The existing [instruction](post/instruction.blood), [capability](post/capability.blood) and [dialogue](post/review.blood) evaluations are public regression specifications. The historical `dev`, `confirm` and `audit` identifiers remain stable. The dashboard labels `confirm` as **Regression B**. Historical selection commands reproduce the original decisions. These cases cannot establish performance on unseen instructions. Keep them out of training, prompt tuning and rewards. Future claims require new, independent cases kept outside this repository. Raw replies, private inputs, reviewer keys and weights are excluded.

New V1 pretraining, SFT and RL runs score UncheatableEval alongside the other scheduled checkpoint evaluations. The dashboard plots the measured points along the selected run’s parent chain. The README shows final checkpoints. For a retained final checkpoint missing these scores, `bash post/run.sh ue RUN_ID` first verifies its validation BPB. It scores the [public October 2026 test split](https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10/tree/87a300906c15c2433c5285035042dabdcbec0725) as raw UTF-8 content, resetting context with BOS every document and every 4,000 target tokens. Each category contributes total bits divided by total bytes. Overall averages all 15 categories equally. Code averages the four GitHub code categories, excluding Markdown. These diagnostics do not affect selection. Compare only with the same corpus and scoring protocol.

The [reference chart](https://www.primeintellect.ai/pretraining) supplies the 82 raw INTELLECT-5-mini checkpoints and 15 peers. The right panel zooms into that chart’s original range. Chrysalis has one measured base checkpoint. We estimate its compute using six times [26,677,770 active matrix parameters](https://github.com/michaelDinelle/Chrysalis-training/blob/370a366/chrysalis/model.py#L725-L739) times the recorded updates times 262,144 model positions per update. An eight-token bag counts as one position. This approximation includes the full vocabulary projection even during shortlisting and excludes attention interactions. The 1× reference is 3.6B active parameters over 5.5T tokens. Post-training scores appear only in the table.

### License and data

The original code and documentation use [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for dependencies. Data and weights have separate terms. The [input recipe](prep/sources.blood) references a [reshuffled ClimbMix dataset](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle). NVIDIA lists [Nemotron-ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix) under CC BY-NC 4.0. Review upstream rights before commercial use or weight distribution.

### Operating guide

Read [AGENTS.md](AGENTS.md) for the research plan and operating rules. [results.tsv](results.tsv) drives the charts and dashboard. Regenerate the figures and score tables with `./lab render` and verify them with `./lab audit`.

[Back to the charts](#benchmarks) · [Setup](#setup) · [Release commands](#release-commands) · [Dashboard](#dashboard-and-playground)

The release, the one-hour comparisons and the post-training studies have different budgets and selection rules. Use the section for the result you want to reproduce.

<!-- chrysalis:comparison -->

### Exact scores, independent rerun and checkpoint

The charts use published comparison scores. The table also includes our run of Superintelligence 1 (SI 1) on the same 19,514 questions. The gap is Chrysalis minus our SI 1 measurement, in percentage points.

| Task | Metric | Chrysalis 1 | SI 1 rerun | Gap | SI 1 published |
| --- | --- | ---: | ---: | ---: | ---: |
| GSM8K | Greedy | 20.32% | 18.65% | +1.67 pp | 18.95% |
| MATH-500 | Greedy | 7.40% | 4.00% | +3.40 pp | 4.00% |
| ARC-Challenge | Length-normalized | 27.30% | 27.47% | -0.17 pp | 27.30% |
| SciQ | Raw | 89.40% | 79.60% | +9.80 pp | 79.40% |
| ARC-Easy | Raw | 53.66% | 47.39% | +6.27 pp | 47.52% |
| WinoGrande | Raw | 51.07% | 50.36% | +0.71 pp | 50.91% |
| HellaSwag | Length-normalized | 33.39% | 31.81% | +1.58 pp | 31.79% |
| PIQA | Raw | 63.28% | 59.09% | +4.19 pp | 58.71% |

| Multiple attempts | Chrysalis 1 | SI 1 rerun | SI 1 published |
| --- | ---: | ---: | ---: |
| GSM8K majority @ 8 | 22.21% | 22.67% | 23.58% |
| MATH-500 majority @ 4 | 6.40% | 4.20% | 6.80% |
| MATH-500 majority @ 8 | 5.80% | 5.00% | 7.20% |
| MATH-500 pass @ 8 | 22.80% | 17.80% | 19.00% |

[Exact counts](results.tsv) · Evaluation `20261228T012103Z-65a6fa` · Frozen checkpoint `20261228T010938Z-410b48`

The frozen model follows `base v1-text` → `sft mixed` → `rl long8` → `rl focused8`.

Pretraining used **20B eligible targets** across 20478689280 raw slots and 8982364160 model positions. Grouped targets share positions. The token budget alone does not establish equal training compute.

### Earlier frozen comparisons

Each comparison uses one checkpoint on all eight tasks. The development curves and public tests use separate splits.

**1 h control** · Evaluation `20261227T115856Z-e5acfd` · Checkpoint `20261227T115306Z-8ec9a3`

| Task | Chrysalis 1 | SI 1 rerun | Gap |
| --- | ---: | ---: | ---: |
| GSM8K | 8.79% | 18.65% | -9.86 pp |
| MATH-500 | 3.00% | 4.00% | -1.00 pp |
| ARC-Challenge | 24.66% | 27.47% | -2.82 pp |
| SciQ | 89.30% | 79.60% | +9.70 pp |
| ARC-Easy | 52.69% | 47.39% | +5.30 pp |
| WinoGrande | 50.83% | 50.36% | +0.47 pp |
| HellaSwag | 31.07% | 31.81% | -0.74 pp |
| PIQA | 61.48% | 59.09% | +2.39 pp |

| Additional samples | Chrysalis 1 | SI 1 rerun |
| --- | ---: | ---: |
| GSM8K majority @ 8 | 7.81% | 22.67% |
| MATH-500 majority @ 4 | 4.40% | 4.20% |
| MATH-500 majority @ 8 | 5.60% | 5.00% |
| MATH-500 pass @ 8 | 16.20% | 17.80% |

<!-- /chrysalis:comparison -->

[How we graded the models](#what-the-comparison-controls) · [Original comparison figures](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/README.md#benchmarks)

<!-- chrysalis:studies -->
### Screened one-hour controls

Held-out validation BPB from each continuous run. Different clocks and token exposure limit the comparison. These controls have no effect on the historical rankings.

| Run | 5 min | 15 min | 30 min | 60 min |
|---|---:|---:|---:|---:|
| V1 · 20261227T101308Z-db8d12 | 1.81341 | 0.96458 | 0.83275 | 0.67641 |
| sparse-base · 20261228T214025Z-ec127b | 1.12348 | 0.95901 | 0.89880 | 0.73909 |
<!-- /chrysalis:studies -->

[Run history](results.tsv) · [Recipes and scoring](#clock-scoring-and-historical-recipes) · [nanochat reference](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)

### Architecture

Chrysalis starts by grouping eight tokens into each model position, then switches to individual tokens. Six recurrent blocks mix local information. Blocks four and eight use full attention.

| V1 base | Configuration |
| --- | --- |
| Backbone | 8 blocks · width 256 · up to 2,048 positions |
| Routing | Every second block uses 3 of 128 experts plus a shared expert |
| Active block parameters | 9.83M per position, excluding lookups, copying and vocabulary projection |
| Optimizers | Muon and AdamW |

[Model code](model/model.cuh) · [Training recipe](post/base.env) · [Data screening](#data-screening-and-evaluation-boundaries) · [Post-training](#supervised-learning-and-reinforcement-learning)

### What the comparison controls

Both models answer the same [eight public splits](post/data.sql) without demonstrations. They share the [answer parser](post/grading.blood), [voting rules](post/rollout.blood) and [multiple-choice grader](post/choice.blood). We freeze the Chrysalis checkpoint before grading public answers. The training process never sees the other model’s predictions.

| | Chrysalis 1 | Superintelligence 1 rerun |
| --- | --- | --- |
| Checkpoint | One frozen release | Authors’ [F16 weights](https://huggingface.co/plasmova/Superintelligence-1-GGUF/tree/4d083ae48965e014b7b140615ef62cb32f1201ad) |
| Parameters | 390,734,174 | 72,903,699 |
| Pretraining | Screened V1, 1 h for the control and 20B eligible text targets for production | [20B tokens reported](https://github.com/CyberTofue/Superintelligence-1/tree/078be52ccd99e4c573dd8d702293bd53bb841727) |
| Inference | Native CUDA on an RTX 5090 | Authors’ [llama.cpp fork](https://github.com/CyberTofue/llama.cpp/tree/05b0251a47c0bfb660ed71246c789eb80cdaadfa) on CPU |
| Math input | Question and answer prefix | [Medium-effort chat](https://huggingface.co/plasmova/Superintelligence-1/tree/70e467888ffab559bf556237a2fb77a65d3230b5) with the authors’ [boxed-answer instruction](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/sft.py) |

**Math.** Each question gets one greedy response and eight independent samples at temperature 0.85, with up to 512 new tokens per response. The grader accepts a final `####` line or a boxed answer. Voting counts parsed answers and breaks ties by first appearance. Pass @ 8 counts whether any of eight samples was correct. No tools, code execution or test-label reranking are used. The deterministic parser can miss equivalent expressions.

**Multiple choice.** The six tasks use zero-shot [lm-eval conventions](https://github.com/EleutherAI/lm-evaluation-harness/tree/65a25f43a712bceced763bcb2a1e31e16936253f/lm_eval/tasks). Both engines receive the same contexts and completions. Raw accuracy uses full-vocabulary conditional log likelihood. ARC-Challenge and HellaSwag normalize by choice length in characters. WinoGrande scores the common ending after each substituted subject. The table retains both scoring conventions where applicable.

**Limits.** The native tokenizers, math wrappers, architectures, data, numerical precision and hardware differ. This comparison measures task accuracy. It cannot establish a training-efficiency or inference-speed advantage. The published [GSM8K](https://huggingface.co/plasmova/Superintelligence-1/blob/70e467888ffab559bf556237a2fb77a65d3230b5/.eval_results/gsm8k.yaml) and [MATH-500](https://huggingface.co/plasmova/Superintelligence-1/blob/70e467888ffab559bf556237a2fb77a65d3230b5/.eval_results/math_500.yaml) notes give headline numbers but omit a complete executable grading recipe. The other models in the charts are historical reports.

The original comparison also lists GPT-3 175B at 5.2% and MobileLLM-R1 140M Base at 4.6% on competition math, OPT-125M at 31.3%, GPT-2 124M at 31.1% and Pythia 160M at 30.2% on HellaSwag, and Pythia 70M at 53.2% on PIQA.

### Data screening and evaluation boundaries

The [stream builder](prep/stream.blood) checks duplicate packed segments, excludes exact 64-token matches against validation and preserves the 640 held-out rows. The release starts from scratch on a separately [screened view](post/screen.blood) of all 20 source pools. Its [reader](post/base.blood) consumes each selected packed row once. A source running out is an error.

The filter checks normalized 13-word windows, complete shorter public questions of at least three words, and 10-token prompt prefixes. One- and two-word questions require a co-occurring choice. All choices participate without consulting the answer key. The initial screen removed 85,948 segments. Having enough text in aggregate did not guarantee enough for each phase and source. We extended 55 of 72 streams from their pinned sources and removed 13,602 further segments. The [rehearsal](model/stream.cuh) follows the real sampler and counts actual mask-eligible text labels.

The reader applies exclusions to private memory mappings, leaving all source bytes unchanged. Independent scans of all 72 screened streams and their extensions found no further matches under those checks. Matching text can be ordinary prose. Tests can miss paraphrases, very short fragments or material split across boundaries. These checks cover the eight public tasks. WikiText-103 is an additional language diagnostic outside that claim.

We split original math questions into supervised, reward and development sets before admitting variants. We screen the supervised examples and training reward prompts too. Evaluation uses zero demonstrations, although training includes examples from some benchmark training splits. All development and public predictions stay separate from training inputs.

### Supervised learning and reinforcement learning

[Supervised fine-tuning](post/train.blood) scores only responses and end markers. Packed documents have independent causal boundaries. [Reinforcement learning](post/rollout.blood) samples eight responses per training question. Each response receives its verified reward minus the mean reward of its seven peers. Groups with equal rewards supply no policy gradient.

The [pinned preparation script](post/fetch.sh) uses GSM8K and MATH training solutions, MetaMathQA variants, Orca Math, SmolTalk, SQuAD, ARC and CommonsenseQA. The supervised material includes synthetic solutions. The optional practice recipe adds filtered [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) by Toshniwal et al. and [QASC](https://huggingface.co/datasets/allenai/qasc) by Khot et al., both under CC BY 4.0. We select compact worked solutions whose final answer agrees with the supplied answer and turn QASC training examples into short questions. This checks the answer without guaranteeing every reasoning step. Practice uses the first shard of `train_1M`. Transfer draws additional questions from the other two shards, removing duplicates across all three. It mixes them with a pass over the source solutions, conversation and QA examples, and science questions. The balanced variant keeps practice's examples, order and learning rate. It weights each response token by the inverse square root of the response length, with a floor of six tokens in the denominator. Each batch is normalized by its total weight.

Two additional supervised experiments address conversation and choice behavior. `joint` includes the extra worked solutions, masked follow-up turns and screened continuations from unused source rows. `rank` uses labeled training alternatives from ARC, CommonsenseQA and QASC with a token-averaged log-likelihood ranking loss and a positive term on the correct continuation. It also retains math and conversation examples. All alternatives are screened before the answer index is used.

`loo8` allows 256 response tokens. `long8` allows 512. A follow-up `focused8` round resamples mixed-reward training prompts plus an equally sized random set of previously unanswered prompts when available. The policy samples fresh responses. Truncations and contradictory answers earn no reward. The parent log-ratio is a measured diagnostic. The public answer parser stays fixed.

The checkpoint grid also shows the original 22-task CORE, MMLU, GSM8K, MATH and HumanEval reference BPBs. These diagnostics use the research evaluator on fixed weights. They do not enter candidate selection. Missing results remain blank. The public comparison uses generated answers and the multiple-choice grader described above.

Each supervised and reinforcement stage pauses for read-only development checks at the first complete batch crossing 25%, 50%, 75% and 100% of the examples. The diagnostic set contains 224 GSM8K and 181 MATH training questions reserved before augmentation, plus 4,941 multiple-choice items. Development uses greedy decoding. [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) measures next-token accuracy and loss over a [131,072-position budget](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/data.py#L467-L487) with boundary masking. Token losses depend on tokenization.

For the release trained on 20B tokens, the candidate is one complete checkpoint selected by the mean of eight final **development** accuracies with equal weight per task. Ties keep the earlier model. Public evaluation follows that choice once. The separate one-hour research ranking uses validation BPB alone.

### Clock, scoring and historical recipes

The clock starts after 11 learned warm-up updates. Data transfer, routing, optimization and synchronization count. The first update crossing 5, 15, 30 and 60 minutes yields each snapshot. Snapshot I/O and scoring time are recorded separately. No intermediate cooldown changes the trajectory. Raw positions include warm-up, padding and repeated slots. Early grouped positions can represent multiple tokens.

Each checkpoint is scored on 32 frozen rows per source. BPB is averaged equally over 20 sources. The other five diagnostics are CORE chance-adjusted accuracy across 91,037 questions in 22 tasks, MMLU correct-answer BPB, and reference-continuation BPB for GSM8K, MATH and HumanEval. These text losses do not measure generated-answer accuracy. They never choose a pretraining record.

The older `data/train` cohort allowed row reuse. The fresh `data/v4` cohort uses a protected input copy. The original five-minute endpoints had their own cooldowns and remain separate from the hour trajectories. Never rank across cohorts. Every historical record setter retains its revision.

| Engine | Recipe |
| --- | --- |
| `historical-v1` | Chrysalis V1 at `370a366` |
| `historical-v2` | V2 stabilized, based on `87dce62` |
| `nanochat-d6` | Matched reference adapter at `4880eff` |
| `v3` | [Sparse recurrent recipe](recipe.env) |
| `adaptive` | Hierarchical model with a selected source revision |

**V2 stabilized** keeps the original architecture and update cadence. Repeated long trials with the five-minute learning rates produced nonfinite gradients. The hour recipe scales the peak rates by √(300/3600) and uses the limiting zero derivative for router softplus underflow. The original endpoint keeps its original recipe.

### Setup

Use a full checkout on the GPU host with Ubuntu 24.04 x86-64 and a CUDA 13 driver. The repository carries code, recipes, the tokenizer and results. Training packs and checkpoints stay on the host.

```bash
bash box.sh
make stream
make verify
```

Setup prepares pinned inputs and compiles the [Blood controller](main.blood) and [CUDA kernels](native). The stream builder resumes completed sources. Allow space for original and protected packs plus checkpoints. The [build](model/fla.sh) uses pinned FLA and Triton ahead of time and uses PyTorch headers for seed compatibility. The V1 worker runs Blood and CUDA without a Python or PyTorch runtime. No setup command starts training.

### Screened studies

Use `make study-build` for the optional architecture controls. On the rental, `bash control/study.sh ID RECIPE 300` starts exactly one screened development run with a fresh UTC run ID. The five-minute recipe `first-control` preserves V1. The names `first-tokens`, `first-prefix` and `first-plain` remove grouping, auxiliary prefix loss, or both. `dense-base` and `sparse-base` are conventional controls. A 3,600-second conventional run saves four checkpoints for the same six-metric evaluator. These studies have their own screened input mapping and remain outside the historical leaderboard. Each completed run enters [results.tsv](results.tsv) before the runner exits. Filter `status` by `study` for unranked trials, `check` for evaluation jobs or `probe` for frozen interventions. A blank checkpoint field means no saved weight is claimed for that row. `./lab audit` checks the table against the original evidence. `./lab reconcile check` previews recovery and `./lab reconcile write` records missing verified results without training or rescoring.

### V4 post-training on the frozen V1 base

Use the existing screened V1 checkpoint on the rental. The V4 prefix ends after a complete optimizer update. The controller keeps the complete mixed data order and original learning-rate clock. The four evaluation marks track progress through the shorter stage. The last weights are a first-class parent for RL.

| Operation | Command |
| --- | --- |
| Inspect the exact training plan on CPU | `./lab sft-plan BASE_ID v4-mixed-u1503` |
| Train and save the prefix | `bash post/run.sh sft BASE_ID v4-mixed-u1503` |
| Verify the saved weights | `bash post/run.sh validate SFT_ID final` |
| Run the matched policy stage | `bash post/run.sh rl SFT_ID long8` |
| Reallocate fresh draws from training outcomes | `bash post/run.sh rl RL_ID focused8` |
| Inspect the retention-constrained development candidate | `./lab candidate BASE_ID v4` |
| Check transfer after selection | `bash post/run.sh check MODEL_ID transfer` |

The base in this campaign is `20261227T173012Z-95b8eb`. Use the run ID returned by each stage. Each command is independent. For learning-rate controls use `v4-half-u1503` or `v4-quarter-u1503`. The `v4-cover-u1503` treatment replaces some replay examples with length-matched examples from previously absent domains. It preserves packed positions, response weights and instruction examples. `v4-coverhalf-u1503` also halves the learning rate.

V4 selection requires all four complete evaluations and a terminal validation BPB of at most 0.645. Among eligible candidates, the highest equal-task mean of the eight development accuracies wins, with ties retaining the earlier candidate. CORE and the reference BPBs are diagnostics. The existing public release, its one-time freeze and the one-hour research ranking remain separate.

The optional transfer check uses 128 deterministic examples per family. Arithmetic and equivalent word problems use the math prompt and a 256-token limit. Copy, recall, correction and JSON tasks use chat formatting and a 64-token limit. All use greedy decoding and require a complete response. The raw transcript stays on the rental. These are functional checks on six templates. They do not establish general instruction ability or participate in selection.

### V4.1 · Can the model change its answer when the instruction changes?

The control is the saved V4 mixed checkpoint `20261228T020734Z-3523db` at update 1,503. Each supervised arm starts from the same screened V1 base trained on 20B tokens with the original per-update learning-rate clock. The data treatments change packing density. Compare the actual input positions and supervised targets as well as update counts.

| Comparison | Recipe | Change |
| --- | --- | --- |
| Conversation cleanup | `v41-clean-u1503` | Replace repeated first exchanges and malformed replies with screened follow-ups. |
| Paired requests | `v41-pairs-u1503` | Vary the requested behavior while holding facts fixed. |
| Contrastive training | `v41-contrast-u1503` | Keep the positive examples fixed and contrast the two answers at the first token where they differ, including a possible stop. |
| Retention | `v41-retain-u1503` and `v41-combine-u1503` | Halve the learning rate for the paired and contrastive arms respectively. |
| Replay coverage | `v41-wide-u1503` | Preserve the half-rate contrastive schedule while covering all 20 source pools. |
| Grounded conversation | `v41-ground-u1503` | Ask two different questions about one screened training passage. |
| Signal strength | `v41-emphasis-u1503` | Triple the weight of paired responses in the half-rate supervised arm. |
| Answer comparison | `v41-calibrate-u1503` | Add one screened multiple-choice training group per 24 mixed examples to the same half-rate arm. |
| Policy allocation | `v41-fixed` and `v41-adaptive` | Branch independently from one supervised checkpoint. Compare four draws each with allocations of eight, two and two per triple using only past training outcomes. |

Run `./lab prepare-requests` after preparing the original supervised inputs. Use `./lab sft-plan BASE_ID RECIPE` for CPU accounting. On the rental, explicitly launch one stage with `bash post/run.sh sft BASE_ID RECIPE` or `bash post/run.sh rl SFT_ID RECIPE`. Use the same parent from `./lab policy-parent` for both policy arms. If no supervised arm qualifies, the policy study uses the strongest pair count within 0.635 BPB, falling back to 0.645. That fallback confers no promotion. Both policy arms train on screened math and independent instruction practice. The instruction verifier requires a complete, correct response in the requested form. Math uses the existing answer verifier. A group with identical rewards contributes no gradient.

Run `bash post/run.sh check MODEL_ID dev` once for the control and each completed arm. Check the table first. Repeating a recorded check is refused. Each split has 256 situations across eight families. Both requests in a pair must pass. The controller regrades the saved response tokens and stores the counts in the owning model’s development records in [results.tsv](results.tsv). Use `./lab paired-report MODEL_ID` to inspect gains and losses by task. The bootstrap resamples whole families and measures sensitivity to their mix. It cannot quantify seed variation.

`./lab candidate BASE_ID v41` requires four complete evaluations, final validation BPB ≤0.645, an eight-task development mean at least as high as the control’s and a strict gain in complete pairs. The highest pair count wins. Ties go to higher development mean, then earlier entry. Without an eligible improvement the control remains selected. After locking the decision, run `bash post/run.sh check MODEL_ID confirm` for the qualifying finalist and the control to open separate task families. This closes the campaign to further fitting. These controlled tests do not measure general conversational quality. The public comparison and pretraining records are unaffected.

### V5 · Measuring transfer

**V4.1 remains the regression control.** We score paired requests alongside retention and generation quality. Extra correct first attempts can still leave a model unable to answer both sides of a changed request. Run `./lab v5-report` to see the measured results, the development decision and confirmation status. The comparison above describes the frozen Chrysalis 1 release.

The fixed regression control is V4.1 `20261228T055319Z-946419`. The [experiment table](results.tsv) records four full checkpoint checks and a separate transfer measurement for each completed treatment.

[Transfer tasks](post/capability.blood) cover grounding, constraints, dialogue, reasoning, code and simulated tools. Each split has 384 paired situations across 12 families. The primary score counts requests completed on the first greedy attempt out of 768. A pair succeeds only when both requests pass. Coverage with two extra samples is a separate diagnostic. Code scores require the correct behavior for all 65 inputs in a bounded integer expression language. Tool tasks allow one scoped simulated read and test the answer after the observation. These measures do not establish repository-level coding ability or human preference.

The [curriculum](post/curriculum.blood) combines procedurally generated practice, the existing screened QA and training sources, unused continuation data, and reviewed English replies from the [OpenAssistant/oasst1 training split](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) under [Apache 2.0](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/fdf72ae0827c1cda404aff25b6603abec9e3399b/LICENSE). Run `bash post/prepare-v5.sh` to regenerate and compare the practice packs and `./lab screen-transfer` for an exact token overlap check. The scan covers the packed inputs and training requests created at runtime. It cannot exclude paraphrases.

| Inspection | Command |
| --- | --- |
| Read development results and paired family uncertainty | `./lab v5-report` |
| Replay all development responses and compare original versus swapped answer likelihoods | `bash post/run.sh contrast5 RUN_ID` |
| Inspect verified reward groups and attributed time | `./lab v5-policy RUN_ID` |
| Check the development choice | `./lab candidate BASE_ID v5` |
| Replay the historical regression decision on split B | `./lab candidate BASE_ID v5-confirmed` |
| Verify retained data, results and evidence | `./lab audit` |
| Measure warm inference on fixed inputs on an idle GPU | `bash post/workspace.sh time RUN_ID` |

A challenger must improve total first attempts and complete pairs, improve first attempts in at least four areas, stay within the [registered family and retention limits](post/decision.blood), and qualify on a second seed before evaluating split B. Recording that split closes the historical campaign to fitting. [Results](results.tsv) keep each observation attached to its owner. The dashboard reads that table. No inspection command starts training.

[Paired training](post/assignment.blood) compares independent preferences with a joint assignment. Every situation supplies two distinct requests and two different answers. Both treatments score the same four sequences with the same masks. The joint margin measures how strongly the correct assignment is preferred to swapping the answers.

The optional `contrast5` check first requires a byte-for-byte replay of all 2,304 development attempts. On 256 pairs with distinct canonical answers it compares the likelihood of both answers under both requests, including the stop token. This tests whether a model can distinguish the answers when both are supplied for scoring. These comparisons never award task credit or influence model selection.

For a separate qualitative review, `bash post/prepare-review.sh` screens prompt-only [OpenAssistant validation data](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b/data). After fitting, `bash post/run.sh blind5 MODEL_ID` captures ungraded generations for each of two frozen models. `./lab blind-pairs CANDIDATE_ID SEED` pairs that candidate with V4.1. Give the reviewer only the anonymous text and keep the answer key separate. These outputs have no role in model ranking.

The [compact variants](post/worker/workspace.cuh) either train a small residual over a frozen model or update selected V1 parameters in place. The [worker](post/worker/workspace.cuh) defines the exact trainable tensors for each profile. Some treatments update the readout or the last experts. Both require the verified library, the captured foundation and the small checkpoint together. The same forward pass is used for inference and scoring. The native baseline stays available unchanged. Build on the verified V1 checkout with `bash post/workspace.sh tests` and explicitly verify the generated module against its frozen parent using `bash post/workspace.sh verify 20261228T051416Z-f5b4fc`. Timing uses 41 measured next-token calls after six warm-ups on synthetic inputs, reporting initialization separately. This check measures throughput only.

### Release commands

Run each step explicitly in an interactive terminal. Pass the emitted run ID to the next operation.

| Operation | Explicit command |
| --- | --- |
| Prepare inputs and verify an independent rebuild | `bash post/fetch.sh` |
| Recheck the protected supervised, reward and evaluation splits | `bash post/production.sh check-post` |
| Screen each release pool and check the result | `bash post/screen.sh` |
| Replay the four original V1 checkpoints on this host | `make verify-v1` |
| Prepare and independently screen extended source reserves | `make production-data` |
| Rehearse the full 20B-token schedule without model updates | `make dry-run` |
| Recount text bytes and labels independently | `make verify-exposure` |
| Test isolated base and post-training recovery using generated inputs | `make verify-continuity` |
| Start one continuous V1 run on screened inputs | `bash post/run.sh base scratch v1 20000000000` |
| Resume an interrupted stage from its committed state | `bash post/run.sh resume RUN_ID` |
| Check a saved result against the live measurement | `bash post/run.sh validate MODEL_ID final` or replace `final` with a mark in millions, e.g. `250m` |
| Replay a saved final checkpoint and compare its recorded evidence without writing any scores | `bash post/run.sh replay MODEL_ID` |
| Fill missing measurements on an already saved checkpoint | `bash post/run.sh measure MODEL_ID 100m` or the corresponding snapshot key |
| Compare packed and interactive scores | `bash post/run.sh check BASE_ID parity` |
| Supervised fine-tuning | `bash post/run.sh sft BASE_ID broad` |
| Concise reasoning pass | `bash post/run.sh sft SFT_ID concise` |
| Additional practice | `bash post/run.sh sft SFT_ID practice` |
| Answer-length ablation | `bash post/run.sh sft BASE_ID balanced` |
| Balanced plus screened, unconsumed continuations | `bash post/run.sh sft BASE_ID mixed` |
| Joint supervised mixture | `bash post/run.sh sft BASE_ID joint` |
| Supervised alternative ranking | `bash post/run.sh sft SFT_ID rank` |
| Additional supervised problems | `bash post/run.sh sft SFT_ID transfer` |
| Held-out development check | `bash post/run.sh dev MODEL_ID greedy` |
| Verifiable reinforcement learning | `bash post/run.sh rl SFT_ID loo8` |
| Longer response limit or adaptive training prompt allocation | `bash post/run.sh rl SFT_ID long8` or `bash post/run.sh rl RL_ID focused8` |
| Prepare the fixed external reference on CPU | `bash post/peer.sh` |
| Select one complete checkpoint on development results | `./lab candidate BASE_ID` |
| Score the frozen model once | `bash post/run.sh bench MODEL_ID frozen` |

After verifying an SFT or RL checkpoint with `validate` and `./lab audit`, `./lab retire-post RUN_ID` can free the completed stage’s rolling restart buffers. It preserves the final weights, measurements and answers. Base training snapshots and interrupted stages are ineligible.

The optional [reference adapter](post/peer.cpp) builds the pinned CPU inference library with CMake and a C++17 compiler. Its input contains only prompts and options. It stores ungraded outputs on the host. Finish this step before the frozen evaluation to include the same-grader comparison. The public evaluation replays raw answers and option likelihoods before accepting results. In `results.tsv`, `val-point`, `dev-point` and `peer` rows belong to their stage. These rows do not create revisions.

The replay needs the archived fresh-data V1 weights, per-horizon scores and original evaluation pack on the host. It compares six measurements at all four checkpoints and binds the pass to the exact native library. A rebuild that changes the library requires another replay. Keep the replay and rehearsal receipts with the screened inputs. Rehearsal checks the actual target masks through the last partial update. Production counts eligible text in warm-up and all later phases. The controller checks each update against the rehearsed schedule and refuses to wrap an exhausted source.

Validation measures the full 640-row holdout at the end of warm-up, every 256 updates and at each target crossing. The **100M, 250M, 500M, 1B, 2B, 4B, 8B, 12B, 16B and 20B** observations come from a single trajectory. They include eight development tasks. A crossing belongs to the first complete update that reaches it. The last update masks surplus labels to finish at exactly 20B. A recovery transaction saves the sampler, optimizer, weights, averaging state and observation boundary before each milestone. Resume with unchanged inputs only.

The archived one-hour control uses `bash post/run.sh base scratch v1 3600`. Its observations use seconds, with `300`, `900`, `1800` and `final` as replay keys. The research chart compares one-hour runs only.

### One-hour experiments and scaling

Use `bash box.sh --references` to provision the historical reference engines. Set `HOURLY_USD` to the actual quoted rate. In an interactive terminal, run `./lab run ENGINE RUN_ID [NATIVE_SOURCE]` with a fresh UTC ID of the form `YYYYMMDDTHHMMSSZ-xxxxxx`. The last six characters are lowercase hexadecimal. Native engines take the absolute path of the built revision. Retry incomplete scoring with `./lab eval RUN_ID`. Re-record nanochat only for an explicitly requested matched comparison.

The V1 release worker runs on a single 5090. For the separate native scaling experiments, the [NCCL launcher](launch.sh) supports 1, 2, 4, 8 or 16 ranks with 262,144 global positions per batch. Multi-node jobs need shared inputs, outputs and a private rendezvous directory. `make SM=103` cross-compiles for B300. The adaptive hardware controller requires one GPU. The reported measurements cover a single 5090.

### Dashboard and playground

Run `bash dashboard.sh` on the host and use a private SSH tunnel to [open the dashboard](http://127.0.0.1:8686/). One Blood server serves the [WebAssembly interface](https://github.com/anomalyco/blood/tree/f3fc22cb0beab5bef698feaf274a7d472deb61af/pkg/ui/web) and the playground. Opening the dashboard never launches an evaluation or loads a model. The playground defaults to V4.1. Select the V1 base trained on 20B tokens to compare against it. Historical scores remain in [results.tsv](results.tsv) after their weights are retired.

**REPL** keeps a conversation in the current tab. Enter sends, Shift+Enter inserts a line, ↑/↓ recall inputs and Esc stops generation. Use `/undo`, `/retry`, `/clear` or `/help`. Compare runs the same request in sequence with independent answers for each checkpoint. The REPL remembers up to 64 previous exchanges. Incomplete turns stay visible but are excluded from context. When the 4,096-token window fills, the worker reports how many older turns it omitted. Reloading clears the transcript.

The opening context is a visible, optional prompt supplied by the playground. With it enabled, the first generated token must be a text token. Focused sampling is intended for short replies. Use **Ask** for the original single turn, **Solve** for the question/answer format or **Continue** for raw completions. The same sampling controls and token inspector are available in all modes.

**Keep warm** holds the selected model and its GPU lease for up to 30 seconds between solo REPL requests. Use **Release GPU** before training, scoring or a nonstreaming API call. The [worker](dashboard/worker) lives with the dashboard and runs in an isolated process. The HTTP listener never loads CUDA.

**Follow** tracks the active stage. Use the same selector to pin a stage or inspect a saved comparison. The [MiMo RL portal](https://mimo.xiaomi.com/rl/) inspired the separation of live traces, rollouts and measured evaluations. Overview keeps live training loss, a fixed validation sample and the complete validation set distinct. Development probes stream between full checks. Incomplete checks show coverage without adding a final score. Costs include grading, and the live clock estimates time between trainer samples.

Run `./lab audit` to check retained evidence, weights and README projections. `./lab graph` prints the training SVG.

</details>
