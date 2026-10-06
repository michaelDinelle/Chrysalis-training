# Project Chrysalis

A state-of-the-art LLM pretraining stack built from the open labs' September 2026 techniques. Development runs on a single rented RTX 5090. The architecture and harness are built to scale out to H100/B200 clusters.

**Status (2026-10-02):**
- **Chrysalis 4 now trains 22% faster, losslessly:** rerun on the new code, the same recipe took 4.00 GPU-hours instead
  of 5.12 and ended at validation loss 2.0260 against 2.0264 (18–25% faster in every phase, 4 GB less peak memory).
  Checkpoints are scored on the Mac with a new eval suite (CORE with each task's few-shot examples cached, MMLU, GSM8K,
  MATH and HumanEval bits per byte, passkey) in about a minute each. See
  [research/12-lossless-speedups.md](research/12-lossless-speedups.md).
- **Chrysalis 4 beats Chrysalis 2 at equal compute, and its architecture is locked for the next runs:** validation loss
  2.026 against 2.102 (2.166 against 2.186 without the code source), CORE 0.154 (GPT-3 Small, est.: 0.148), answer loss
  2.787 against 2.884. Same size, steps and compute as Chrysalis 2. It adds MoME at the MoME paper's settings and
  token superposition done right: bags of 8 for 20% of steps, with the memory training through the bags. With the
  scorer fix that followed, it runs at Chrysalis 2's speed. The diagnosis, research, screens and result are in
  [research/11-chrysalis-4.md](research/11-chrysalis-4.md); logs in [results/2026-10-02_chrysalis-4](results/2026-10-02_chrysalis-4/);
  weights on the Mac in `checkpoints/chrysalis-4`.
- **Chrysalis 2 matches GPT-3 Small:** CORE 0.149 (GPT-3 Small, est.: 0.148; GPT-2 Small: 0.114), answer loss 2.884,
  validation loss 2.102. Same size and tokens as the first run (646M total, 94M active, 1.9B tokens) on 12% less compute
  (1.55e18 FLOPs, ~1/150 of GPT-3 Small's), about 5 hours on one RTX 5090. It adds three levers that won the screens
  ([results/2026-10-01_screens](results/2026-10-01_screens/report.txt)): MoME memory instead of Engram, depth growth
  (8 -> 12 layers at half-way) and learning rate 0.004. Scores and logs:
  [results/2026-10-01_chrysalis-2](results/2026-10-01_chrysalis-2/); weights on the Mac in `checkpoints/chrysalis-2`.
- The architecture, kernels and training harness are built and tested on the 5090. The training data (5.4B tokens)
  is decontaminated against the 22 CORE tasks.
- First full run: Chrysalis 635M (95M active), 7,238 steps (1.9B tokens) in 5.9 hours on one RTX 5090, for $5.19 of
  GPU time. CORE 0.130 on 500 examples per task (GPT-2 Small: 0.114), validation loss 2.141. Its weights at nine
  steps (2,000 to 7,238) are on the Mac in `checkpoints/chrysalis-1`, with the run's logs in `logs/`. An extension to
  10,000 steps, branched from step 5,000, was stopped at step 7,023 and discarded.

## Goal

- Beat nanochat's best leaderboard entry (CORE 0.2690, 8×H100, 1.80 h, March 2026) at equal or lower compute.
- Build an architecture that keeps scaling far past that.
- Only keep techniques whose gains hold across a ladder of model sizes.

## Architecture (`--arch chrysalis`)

Every piece has a precedent in a September 2026 frontier model.

| Part | Choice | Precedent |
|---|---|---|
| Token mixing | 3 × Gated DeltaNet linear attention per 1 × full attention | Qwen3.8-Next (Qwen4 preview): +3.9 average points vs all-full attention. Kimi K3 and GLM-5.3-Flash use the same 3:1 layout with KDA (a flag here) |
| Full attention | GQA-2, RoPE on half the dims, QK-norm, sigmoid output gate, softmax sink, document-masked varlen flash | Qwen, Kimi, MiMo, DeepSeek |
| Feed-forward | Fine-grained MoE: 32 experts (top-3) + 1 shared expert, first layer dense. Active compute equals the dense MLP | DeepSeek V4, Kimi K3, Qwen, GLM |
| MoE routing | √softplus scores + iterated Quantile Balancing, no auxiliary loss | DeepSeek V4 (scores), Kimi K3 (balancing) |
| Residual stream | Block Attention Residuals | Kimi K3 |
| Memory | Engram hashed 2/3-gram tables with a context gate | DeepSeek V4.1; the Qwen4 preview's n-gram embedding |
| Norms | Zero-centred RMSNorm + GatedNorm | Qwen3.8-Next |
| Optimizer | Muon split per head / per expert (DeepSeek V4 settings, bf16 momentum) + AdamW for embeddings, router, gates and tables | DeepSeek, Kimi, GLM, Qwen |

**Sizing on one 32 GB GPU:** rungs A–C use 32 experts. D uses 16 and E uses 8, with smaller Engram tables. On a cluster, expert parallelism removes this limit.

## Kernels and systems

- **Fused LM head + loss** ([kernels/linear_ce.py](kernels/linear_ce.py)): head matmul, softcap and cross-entropy without materializing the logits; the head's weight gradient accumulates in fp32 inside the matmul.
- **MoE grouped matmul** ([kernels/grouped_gemm.py](kernels/grouped_gemm.py)): every expert's matmul in one Triton launch, no padding and no host sync. FP8 (e4m3, tensorwise) or bf16. Large expert layers add their weight gradient into the stored fp32 gradient in place.
- **Quantile Balancing** ([kernels/moe_balance.py](kernels/moe_balance.py)): the router's balancing step as two small kernels, bit-identical to the PyTorch version.
- **Fused Attention Residuals** ([kernels/depth_attn.py](kernels/depth_attn.py)): one pass over the earlier layers' outputs serves both of a block's queries; exact to 1e-6. It took Chrysalis from 80 to 71 ms per 16k-token micro-batch at 512×8.
- **FP8 GEMMs** via torchao, compiled blocks, and document-masked varlen attention everywhere.
- **Harness** ([chrysalis/ckpt.py](chrysalis/ckpt.py), [train.py](train.py)):
  - Checkpoints in safetensors, written asynchronously and atomically.
  - Exact resume: the first resumed step's loss is bitwise equal to the uninterrupted run. A resume trains with the
    run's own saved settings; a conflicting flag is refused.
  - Extending a run is one flag, `--steps N`. A run that already began its learning-rate decay is archived whole in
    `runs/archive/<name>-<old steps>` and continues from the last full state before its decay (`ckpt/pre_decay`,
    kept for good), so the decay happens once, at the end: the first new step is bitwise equal to a run planned that
    long from the start. (Resuming the decayed state instead would mean re-warming the learning rate, which cost most
    of the decay's gain here: +0.18 validation loss, measured.)
  - With `--keep-decay`, a run in the middle of its decay keeps the decay done so far: the rest of it is stretched to
    the new end and the learning rate goes on from where it is, without a jump. A resume with no flags always continues
    the run's own schedule exactly, wherever it is.
  - Saves on SIGTERM for preemption.
  - A prefetching loader whose checkpointed position is exact.
  - Non-finite gradient steps are skipped.
- **Tests:** [tests/](tests/) checks zero cross-document gradient, kernels against fp32 references, MoE dispatch and balancing, and exact resume.

## Monitoring

A live dashboard on one page, laid out like Xiaomi's public MiMo-V2.6 RL dashboard
([mimo.xiaomi.com/rl](https://mimo.xiaomi.com/rl/)), top to bottom:

- **Notices:** trainer events, each benchmark result with what it cost the trainer, alerts (non-finite loss, loss
  spikes, slowdowns that no benchmark explains, skipped updates), and hand-written notes.
- **A card per run:** a status dot, the run's plain name (architecture and size), progress, ETA in your time zone,
  latest validation loss and CORE, tokens, throughput and GPU cost.
- **Benchmarks:** CORE and its answer loss over training, with GPT-2 (measured) and GPT-3 (estimated) reference lines
  from nanochat.
- **Training:** train and validation loss (overall and per source), learning rate, gradient norm and MoE load.
  Axes can be step, tokens or time, on a linear or log scale, with smoothing and drag-to-zoom. Every main run is
  overlaid.
- **Throughput and hardware:** tokens per second, MFU, GPU utilization, power, clock, temperature and memory.
- **Batch composition:** each step's mix by category or source across the whole schedule, with tokens drawn and
  epochs per pool.
- **Setup:** each run's configuration in plain words, with the raw config folded away.

Every chart has labelled axes. The dashboard re-reads each run's files on every refresh: the logs are the only
source of truth, so a run that was rolled back, branched or extended shows exactly what its log says.

Main runs are the top-level folders in `runs/`. Experiments grouped as `runs/<group>/<name>` stay off the page, and
moving a finished run into `runs/archive/` retires it. Checkpoints are scored while the run trains, on the same GPU,
by an evaluator started next to `train.py`. It caps its own memory (5.3 GiB measured) and appends to
`runs/<run>/evals.jsonl`. It also keeps the weights of every checkpoint it scores in `runs/<run>/scored/step_N/`
(hard links), because the trainer keeps only its last three checkpoints:

```bash
python eval/core.py runs/<run> --watch 1000 --max-per-task 500   # every 1000 steps; ~5-7 min each at ~70% training speed
```

On the box, one command starts, resumes or extends a run, with the scorer alongside (it also scores the final
checkpoint, whatever its step):

```bash
rental/launch.sh chrysalis-2 --rung B          # start
rental/launch.sh chrysalis-2                   # resume, with the run's own settings
rental/launch.sh chrysalis-2 --steps 12000     # extend to 12,000 steps
rental/launch.sh chrysalis-2 --steps 12000 --keep-decay   # extend mid-decay, keeping the decay done so far
```

[monitor/](monitor/) is a Bun + React + TypeScript app:

- `src/server.ts` (Bun.serve) reads the run logs and samples nvidia-smi on the GPU box. It never touches training.
- `src/web/` is the React front end, bundled by Bun.
- `bun test` covers log parsing, alerts, benchmarks, ETA and the data mix.

It binds to localhost and is reached through an SSH tunnel:

```bash
monitor/open.sh PORT root@HOST    # syncs, (re)starts it on the box, tunnels; http://localhost:8686, LAN too
```

Hand-written notices go in `runs/<run>/notices.jsonl` as `{"time": <unix seconds>, "text": "..."}`.

## Inference

One model definition generates on CUDA, on a Mac (MPS) or on a CPU. Without Triton and FLA, `chrysalis/model.py`
runs PyTorch paths (`kernels/reference.py`):

- The gated delta rule runs chunked for prompts and as a recurrence while decoding.
- Attention and the experts run in plain PyTorch.

A `Cache` holds each layer's decoding state, so a new token costs one step rather than a pass over the whole
context:

- the attention layers' keys and values
- the linear-attention layers' delta-rule state and convolution window
- Engram's most recent tokens

- **Checked:**
  - Decoding reproduces the full forward pass, and packed documents stay apart (`tests/test_generate.py`).
  - On the Mac, the step-2,000 checkpoint re-scored five CORE tasks within 0.003 answer loss of the box's CUDA
    kernels. Accuracy was equal, or within 2 of 500 examples on near-ties.
- **Speed on the M4 Max (635M model, 95M active):**

  | | first token | prompt | decoding |
  |---|---|---|---|
  | 7-token prompt | 27 ms | | 495 tokens/s |
  | 1,710-token prompt | 415 ms | 4,100 tokens/s | 491 tokens/s |

  A Mac is dispatch-bound: eager PyTorch launches ~9,000 GPU operations per token. So every step is compiled with
  fixed shapes:
  - a decoding step and the sampler together, as one graph;
  - prompts in chunks of 256 tokens, then 64 for the tail, the last one padded.

  Sampling runs on the GPU, so the GPU queues each step before the CPU reads the token before it. The CPU never
  stalls the GPU: 6.9 ms per token when each token was read before the next step, 3.3 ms after.

  Metal kernels ([kernels/metal.py](kernels/metal.py)) then replace the parts with the most dispatches per token:
  - the MoE, reading only the chosen experts' weights, in place;
  - full attention over only the keys so far, split across threadgroups;
  - the Gated DeltaNet step.

  That takes decoding from 300 to 495 tokens/s. Each is checked against the PyTorch path it replaces
  ([tests/test_metal.py](tests/test_metal.py)).
- **Sampling** runs on the GPU as one chain: presence/frequency and DRY penalties, top-nσ, temperature, top-k, top-p,
  min-p and η, then a Gumbel-max draw, with a loop stop. Two presets, chosen by measurement
  ([research/09](research/09-sampling.md), [results](results/2026-09-30_sampling/report.txt)):

  | 64 held-out passages, final checkpoint | model NLL | repetition | diversity | stuck in a forced loop |
  |---|---|---|---|---|
  | human continuation | 3.20 | 0.007 | 0.90 | |
  | **faithful**: top-p 0.98 | 3.23 | 0.006 | 0.92 | 31% |
  | **creative**: temperature 1.5, top-nσ 2, DRY 0.8 | 3.23 | 0.001 | 0.95 | 2% |
  | the old default: temperature 0.8, top-p 0.95, top-k 50 | 1.71 | 0.096 | 0.64 | 69% |
  | η 0.002 (the published GPT-2 Small optimum) | 2.59 | 0.013 | 0.87 | 42% |
- **Server:** `serve.py` serves every checkpoint under `checkpoints/<run>/step_N/`:
  - OpenAI-style `/v1/completions`, streamed as server-sent events with logprobs and the top alternatives; every
    sampler setting, or a preset
  - `/v1/models`
  
  One worker owns the GPU and advances every active request one token at a time.
- **Playground:** `playground/` (Bun, React, TypeScript) lets you:
  - pick a checkpoint, and optionally a second one to compare side by side
  - start from probe prompts, pick a sampling preset or set every filter and penalty
  - see each token shaded by the model's confidence, with the alternatives it considered on hover

```bash
playground/pull.sh PORT root@HOST     # copies scored checkpoints from the box (only reads there)
cd playground && bun install && bun run start   # also starts serve.py; open http://localhost:8688
```

The Mac needs a venv once:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch==2.14.0 safetensors tokenizers numpy pyyaml jinja2
```

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-09-29 | PyTorch stack (not MLX) | Same code runs on the 5090 and on CUDA clusters |
| 2026-09-29 | Develop on a rented RTX 5090 | ~20× the M4 Max for training; same CUDA stack as the clusters |
| 2026-09-29 | Commercial-safe data only; no ClimbMix | ClimbMix is CC BY-NC ([research/07](research/07-data-and-license-decision.md)) |
| 2026-09-30 | No Nemotron-CC (contact-info gate); Essential-Web HQ filter, Ultra-FineWeb-L3 and Nemotron-Specialized instead | Ungated, commercial-safe |
| 2026-09-30 | Libraries first. Custom Triton kernels where the profiler shows a library falling short: the fused LM head + loss, and the MoE grouped matmul, because cuBLAS batched GEMM on sm_120 only gets WMMA kernels | [research/06](research/06-rtx5090-kernels.md); bench/profile_step.py |
| 2026-09-30 | Chrysalis is cheaper per result on the 5090: given the same 10 GPU-minutes at 512×8, it reaches validation loss 2.790 vs 2.869 for the plain transformer (answer loss 4.159 vs 4.178, CORE 0.064 vs 0.047) while processing 143M vs 229M tokens | [results/2026-09-30_equal_gpu_time](results/2026-09-30_equal_gpu_time/report.txt), experiments/equal_gpu_time.sh |
| 2026-09-30 | Chrysalis is ready to scale: it reaches a tuned plain transformer's loss with 1.79× / 1.58× / 1.73× less compute at 384×6 / 512×8 / 640×10, and its lead on benchmark answer loss grows with size (+0.08 / +0.20 / +0.57) | [results/2026-09-30_speedrun15](results/2026-09-30_speedrun15/report.txt), pre-registered rule in experiments/speedrun15_report.py |
| 2026-09-30 | Learning rate calibrated once at rung A (0.008), then transferred via Muon's RMS-matched updates. No per-rung sweeps | [experiments/a_lr_sweep.sh](experiments/a_lr_sweep.sh) |
| 2026-09-30 | Inference and the playground run on the Mac (MPS) from the same model code, with PyTorch paths for every CUDA kernel. The training box's GPU stays with training | The user's call; the Mac path matches the box's CORE scores (Inference, above) |
| 2026-09-30 | Hand-written Metal kernels for decoding on a Mac (the kernel policy's one extension, RECIPE.md §Kernels) | Decoding there is bound by GPU dispatches, which Triton can't help with on Apple GPUs: 300 -> 495 tokens/s |
| 2026-09-30 | Sampling defaults: temperature 1 with top-p 0.98 (faithful); temperature 1.5, top-nσ 2 and DRY (creative). Not η 0.002 or min-p | Closest to human text on model NLL, repetition and diversity over 64 held-out passages, on the final checkpoint ([research/09](research/09-sampling.md)); MAUVE still to run |

## Layout

- [ROADMAP.md](ROADMAP.md): build order and status. [RECIPE.md](RECIPE.md): the size ladder and plan.
- [chrysalis/](chrysalis/): model, optimizer, data loader, checkpoints, [generate.py](chrysalis/generate.py) (decoding and sampling).
- [serve.py](serve.py) (inference server), [playground/](playground/) (its web front end), [monitor/](monitor/) (training dashboard).
- [kernels/](kernels/) (Triton for CUDA, [metal.py](kernels/metal.py) for decoding on a Mac), [tests/](tests/), [bench/](bench/), [eval/core.py](eval/core.py) (CORE, validated against GPT-2's reference scores), [eval/sampling.py](eval/sampling.py) (sampler quality), [prep/data.py](prep/data.py).
- [research/](research/): dated research notes with sources. [rental/](rental/): Vast.ai scripts.
- [CLAUDE.md](CLAUDE.md): context for Claude Code sessions in this repo.
