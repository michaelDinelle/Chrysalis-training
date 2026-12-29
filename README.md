<p align="center"><img src="dashboard/logo.svg" width="119" alt="Chrysalis butterfly"></p>
<h1 align="center">Chrysalis 1</h1>
<p align="center">A 390.73M-parameter sparse language model trained from scratch on 20B text targets with one RTX 5090.<br>
<strong>Blood</strong> · CUDA · Sparse experts · WebAssembly</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#training-curves">Training curves</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#playground">Playground</a> ·
  <a href="REPRODUCE.md">Reproduce</a> ·
  <a href="#for-agents">For agents</a>
</p>

<p align="center">
  <a href="https://github.com/michaelDinelle">Michael Dinelle</a> ·
  <a href="https://x.com/michaeldinelle">X</a> ·
  <a href="https://huggingface.co/michaelDinelle">Hugging Face</a> ·
  <a href="https://www.linkedin.com/in/michael-dinelle-1335243aa">LinkedIn</a> ·
  <a href="https://ko-fi.com/michaeldinelle">Ko-fi</a>
</p>

## Benchmarks

Rose shows **Chrysalis 1**. Violet shows [Superintelligence 1 v1.1.0](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/benchmarks/v1.1.0_results.json) as reported by its authors. Our independent rerun used the same 19,514 questions. Hardware and tokenizers differed, so the scores compare accuracy only.

<!-- chrysalis:comparison -->

![GSM8K, one greedy answer per question](post/math.svg)

![ARC-Challenge and MATH-500](post/science.svg)

![SciQ, ARC-Easy and WinoGrande](post/general.svg)

<details>
<summary><strong>Exact scores, independent rerun and checkpoint</strong></summary>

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

</details>

<details>
<summary><strong>Earlier frozen comparisons</strong></summary>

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

</details>

<!-- /chrysalis:comparison -->

[How we graded the models](REPRODUCE.md#what-the-comparison-controls) · [Original comparison figures](https://github.com/CyberTofue/Superintelligence-1/blob/078be52ccd99e4c573dd8d702293bd53bb841727/README.md#benchmarks)

## Training curves

Each model trained from scratch for one hour on a single RTX 5090. The curves show checkpoints at **5, 15, 30 and 60 minutes**. Lower validation bits per byte (BPB) wins at each horizon. The 20B release is a separate run.

![Validation BPB and five diagnostics at four measured training horizons](progress.svg)

**Reading the diagnostics.** Some public questions appeared in the historical training data. Treat those benchmark scores as exploratory. We checked the validation holdout separately and screened the release data before training.

<details>
<summary><strong>Screened controls and timing</strong></summary>

<!-- chrysalis:studies -->
### Screened one-hour controls

Held-out validation BPB from each continuous run. Different clocks and token exposure limit the comparison. These controls have no effect on the historical rankings.

| Run | 5 min | 15 min | 30 min | 60 min |
|---|---:|---:|---:|---:|
| V1 · 20261227T101308Z-db8d12 | 1.81341 | 0.96458 | 0.83275 | 0.67641 |
| sparse-base · 20261228T214025Z-ec127b | 1.12348 | 0.95901 | 0.89880 | 0.73909 |
<!-- /chrysalis:studies -->

The clock starts after 11 learned warm-up updates. Data transfer, routing, optimization and synchronization count. The first update crossing 5, 15, 30 and 60 minutes yields each snapshot. Snapshot I/O and scoring time are recorded separately. No intermediate cooldown changes the trajectory. Raw positions include warm-up, padding and repeated slots. Early grouped positions can represent multiple tokens.

</details>

[Run history](results.tsv) · [Recipes and scoring](REPRODUCE.md#clock-scoring-and-historical-recipes) · [nanochat reference](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)

## Architecture

Chrysalis starts by grouping eight tokens into each model position, then switches to individual tokens. Six recurrent blocks mix local information. Blocks four and eight use full attention.

| V1 base | Configuration |
| --- | --- |
| Backbone | 8 blocks · width 256 · up to 2,048 positions |
| Routing | Every second block uses 3 of 128 experts plus a shared expert |
| Active block parameters | 9.83M per position, excluding lookups, copying and vocabulary projection |
| Optimizers | Muon and AdamW |

[Model code](v1/model.cuh) · [Training recipe](post/base.env) · [Data screening](REPRODUCE.md#data-screening-and-evaluation-boundaries) · [Post-training](REPRODUCE.md#supervised-learning-and-reinforcement-learning)

## Playground

With the weights on the GPU host, run `bash dashboard.sh` and open the [dashboard](http://127.0.0.1:8686/) through a private SSH tunnel. The REPL defaults to V4.1. Select the V1 base to compare replies side by side. [Playground controls](REPRODUCE.md#dashboard-and-playground)

## For agents

Read [AGENTS.md](AGENTS.md) for the research plan and operating rules. Use the [reproduction guide](REPRODUCE.md#setup) for commands. [results.tsv](results.tsv) drives the charts and dashboard. Regenerate the figures and score tables with `./lab render` and verify them with `./lab audit`.

---

**More from Michael** · [Chrysalis Inference](https://github.com/michaelDinelle/chrysalis-inference) for local inference and chat · [OaK](https://github.com/michaelDinelle/AlbertaPlanOaK) for continual learning
