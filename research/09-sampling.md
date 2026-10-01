# Sampling for a base model: what the literature supports, and what we measured

The literature read was done on 2026-09-30 from primary sources (papers, and the samplers' source code). The
measurements are ours, from `eval/sampling.py` on the Chrysalis 635M (95M active) run's final checkpoint, with the
step-3,250 and step-5,000 checkpoints for the trend.

**Bottom line:**
- Sample at temperature 1 with one truncation. Lower temperatures and stacked cuts make base models repetitive.
- Which truncation and how much depends on the model, so it's measured, not copied: the published η = 0.002 (best
  for GPT-2 Small) cuts too much for this model. **Top-p 0.98 is the closest to human text on the final
  checkpoint** (measured below; at step 3,250, 0.95 and 0.98 were equally close).
- DRY is the one repetition control that ends loops without banning legitimate reuse of single words. Here it took
  forced loops from 31-42% to 0-2% at unchanged perplexity, but it also pushes away from legitimate verbatim repeats
  (code, names, tables). It belongs in the creative preset, not the faithful one, which relies on the loop stop.

## Literature

- **Temperature.** Holtzman et al. found temperatures below 0.9 "severely increase repetition"; top-k 40 at T = 0.7
  looped in 8.9% of generations and nucleus 0.95 alone in 0.36% [3]. On seven base models, T = 1.0 beat every lower
  temperature on MAUVE and matched human diversity [4].
- **min-p** [1] keeps tokens with p ≥ m · p_max after temperature; the paper recommends m = 0.05–0.1.
  - Schaeffer et al. [2] found the human-evaluation data had been omitted; only 1 of 12 comparisons survives a
    Bonferroni correction, and with an equal tuning budget per sampler it is no better than top-p. The adoption claims
    were retracted. No rebuttal found.
  - On 13 instruct models, no truncation sampler beat plain temperature at T ≤ 1 [5] (unreviewed, September 2026).
- **top-nσ** [6] (ACL 2025) keeps tokens with logit ≥ max − n · std(logits). Its kept set provably doesn't change with
  temperature. n = 1.0 is roughly min-p 0.1; it degrades at n ≥ 2 (instruct models). On Llama-3-Instruct, accuracy
  stays flat from T = 0.7 to 4.0 while top-p's falls to 0. No evaluation on base models was found.
- **η-sampling** [7] cuts tokens below min(η, √η · e^−entropy), so a confident step cuts more. η = 0.002 was the
  MAUVE-best value for GPT-2 Small, and the best value shrinks as the model grows.
- **Forced loops** [7]: repeat a prefix's last 3 tokens 5 times and count completions with mean NLL < 1. At equal
  MAUVE, GPT-2 Small stays stuck 54% of the time under top-p, 37% under η and 28% under ε.
- **Repetition penalties:**
  - OpenAI presence/frequency [8]: logit −= c · α_freq + [c > 0] · α_pres, with c counting sampled tokens. The docs
    call 0.1–1 mild; values up to 2 degrade output.
  - CTRL [9] divides the logit of every seen token by θ ≈ 1.2, tuned for greedy decoding. HF and vLLM count prompt
    tokens too, so it penalizes names copied from the prompt. Not implemented.
  - DRY [10] subtracts multiplier · base^(n − allowed) from a token that would extend an n-token verbatim repeat.
    Recommended 0.8 / 1.75 / 2 with sequence breakers `\n : " *`. llama.cpp ships the same values, off by default,
    with a 64-token window [11]. The only evidence is chat anecdotes.
  - N-gram blocking comes from beam-search summarization [12] and bans legitimate repeats. Not implemented.
- **Order** differs between stacks, and it matters for min-p and top-p (they act after temperature in vLLM and HF,
  before it in llama.cpp and MLX: min-p m in one equals m^T in the other):
  - vLLM: penalties → T → min-p → top-k → top-p [13]
  - SGLang: penalties → T → top-k → top-p → min-p [14]
  - HF: penalties → T → top-H → top-k → top-p → min-p → typical → ε → η [15]
  - llama.cpp: penalties → DRY → top-nσ → top-k → typical → top-p → min-p → XTC → T [11]
  - MLX-LM: penalties → top-p → min-p → XTC → top-k → T [16]
- **Adoption:** all five stacks have temperature, top-k, top-p and min-p. vLLM adds a loop stop
  (`repetition_detection`, off by default) [13]; HF adds typical, ε, η and top-H [23]; llama.cpp adds DRY, top-nσ, XTC,
  typical, Mirostat and dynamic temperature; MLX-LM adds XTC [22] (an instruct-only preprint by its author).
- **Evaluation** [4, 7, 17–20]: held-out prefixes continued for 256 tokens; MAUVE against the true continuations with
  GPT-2 Large features (only compare equal sample counts; GPT-2 Small on WebText: 0.589 pure sampling, 0.878 top-p 0.9)
  [17]; seq-rep-4 and diversity = Π(1 − rep-n) for n = 2..4 against human text [18, 19]; the loop rate on natural
  prefixes [3] and the forced-loop test [7].
- **Digit strings** (our inference, not from a source): the tokenizer gives every digit its own token, so each digit
  is a near-flat 10-way choice that no truncation removes. That's model quality, not sampling.

## What Chrysalis implements (chrysalis/generate.py)

Chain: fp32 logits → presence/frequency and DRY → top-nσ → temperature → top-k → top-p → min-p → η → draw. Every
filter keeps the most likely token. It runs on the GPU, in the decoding step's compiled graph, with a Gumbel-max draw.
A loop stop ends the text when a phrase repeats 3 times in a row over 24+ tokens (Holtzman's loop [3], made strict
enough not to fire on digit runs or lists).

## Measured: Chrysalis 635M (95M active), final checkpoint (step 7,238)

`eval/sampling.py`: 64 distinct held-out passages (SQuAD Wikipedia paragraphs and CoQA stories, from the CORE
bundle), 48-token prompts, 128-token continuations; one seed per passage, shared by every setting. NLL is the model's
own mean per-token NLL of the text, which human text sets the target for [3]. Repetition is seq-rep-4 [18]; diversity
is Π(1 − rep-n) [19]; loops is the share whose last 64 tokens have seq-rep-4 > 0.5; stuck is Hewitt's forced-loop
test [7]. Full output, all three checkpoints: [results/2026-09-30_sampling](../results/2026-09-30_sampling/report.txt).
Temperature 1 unless given.

| Sampler | NLL | repetition | diversity | loops | stuck |
|---|---|---|---|---|---|
| **human continuation** | **3.20** | **0.007** | **0.90** | **0%** | |
| greedy | 0.53 | 0.689 | 0.07 | 77% | 98% |
| pure sampling | 3.50 | 0.006 | 0.93 | 0% | 17% |
| temperature 0.8, top-p 0.95, top-k 50 (the old default) | 1.71 | 0.096 | 0.64 | 2% | 69% |
| top-p 0.9 | 2.63 | 0.016 | 0.87 | 0% | 50% |
| top-p 0.95 | 3.00 | 0.008 | 0.90 | 0% | 42% |
| top-p 0.97 | 3.13 | 0.006 | 0.91 | 0% | 36% |
| **top-p 0.98 (faithful)** | 3.23 | 0.006 | 0.92 | 0% | 31% |
| min-p 0.1 | 1.56 | 0.112 | 0.61 | 3% | 69% |
| η 0.0003 | 2.99 | 0.007 | 0.91 | 0% | 31% |
| η 0.0006 | 2.85 | 0.009 | 0.89 | 0% | 34% |
| η 0.002 | 2.59 | 0.013 | 0.87 | 0% | 42% |
| top-nσ 1 | 1.61 | 0.113 | 0.60 | 2% | 67% |
| top-p 0.95, DRY 0.8 | 3.00 | 0.003 | 0.93 | 0% | 2% |
| top-p 0.98, DRY 0.8 | 3.26 | 0.003 | 0.93 | 0% | 0% |
| temperature 1.2, top-p 0.98, DRY 0.8 | 5.99 | 0.000 | 0.99 | 0% | 0% |
| temperature 1.5, top-nσ 1, DRY 0.8 | 1.98 | 0.012 | 0.83 | 0% | 6% |
| temperature 1.5, top-nσ 1.5, DRY 0.8 | 2.62 | 0.004 | 0.92 | 0% | 2% |
| **temperature 1.5, top-nσ 2, DRY 0.8 (creative)** | 3.23 | 0.001 | 0.95 | 0% | 2% |

Across training, NLL minus human text's:

| | step 3,250 | step 5,000 | step 7,238 (final) |
|---|---|---|---|
| human text's NLL | 3.48 | 3.44 | 3.20 |
| pure sampling | +0.47 | +0.28 | +0.31 |
| top-p 0.95 | −0.10 | −0.23 | −0.19 |
| top-p 0.98 | +0.10 | +0.13 | +0.04 |
| creative | −0.14 | −0.15 | +0.03 |

- **Faithful = top-p 0.98.** On the final model it is the closest to human text: NLL +0.04, human repetition, and
  fewer forced loops than any lighter cut that doesn't use DRY. At step 3,250, 0.95 and 0.98 were equally close; the
  default follows the model people use.
  - η, the published winner, truncates too much here: even η = 0.0003 sits 0.2 nats below human text. (Our guess at
    why, untested: η's threshold is absolute, and this model spreads its tail over 65,536 tokens to GPT-2's 50,257,
    so a fixed cut removes more of it.)
  - min-p 0.1 and top-nσ 1 at temperature 1 cut far too much and loop, as does the old default.
- **Creative = temperature 1.5, top-nσ 2, DRY 0.8.** Human-level NLL at every checkpoint, more diverse than human
  text, almost never stuck. The research-default n = 1 cut so hard at this model's logit spread that the text was
  blander than faithful (NLL 1.98); temperature 1.2 with top-p instead lets the tail in (NLL 6.0).
- **DRY** took forced loops from 31-42% to 0-2% at unchanged NLL, but it also pushes away from legitimate verbatim
  repeats, so the faithful preset relies on the loop stop instead.
- **Not measured yet:** MAUVE, which needs GPT-2 Large's features (a 3.2 GB download); and larger models, where η's
  best value moved in [7].

## Sources

1. https://arxiv.org/abs/2407.01082 (min-p)
2. https://arxiv.org/abs/2506.13681 (Schaeffer et al., a critique of min-p)
3. https://arxiv.org/abs/1904.09751 (Holtzman et al., nucleus sampling)
4. https://aclanthology.org/2025.coling-main.668/
5. https://arxiv.org/abs/2609.15476 (September 2026, unreviewed)
6. https://aclanthology.org/2025.acl-long.528/ (top-nσ)
7. https://arxiv.org/abs/2210.15191 (Hewitt et al., η-sampling)
8. https://developers.openai.com/api/docs/guides/advanced-usage
9. https://arxiv.org/abs/1909.05858 (CTRL)
10. https://github.com/oobabooga/text-generation-webui/pull/5677 (DRY)
11. https://github.com/ggml-org/llama.cpp/blob/master/common/common.h (and PRs 9702, 11223, 17927)
12. https://arxiv.org/abs/1705.04304
13. https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/sampler.py (and PR 35451, issue 45023)
14. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/sampler.py
15. https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py
16. https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/sample_utils.py
17. https://arxiv.org/abs/2102.01454 (MAUVE)
18. https://arxiv.org/abs/1908.04319 (Welleck et al., seq-rep-n)
19. https://arxiv.org/abs/2202.06417 (Su et al., diversity)
20. https://arxiv.org/abs/2210.14140
21. https://arxiv.org/abs/1510.03055 (distinct-n; not re-read)
22. https://arxiv.org/abs/2608.22758 (XTC)
23. https://arxiv.org/abs/2509.02510 (top-H)
24. https://arxiv.org/abs/2509.23234 (p-less)
