# Fresh baseline provenance

Historical reference c7a5620. The original corpus, selection scores, code split, repacker and teacher launch scripts were unavailable. This run is a reconstruction. It does not establish a speed or quality change against the historical run.

The input readers and 13-word overlap filter come from 24d3f5d4 prep/data.py. The filter covers all CORE and suite files, ignoring boilerplate present in over 50 rows. The 12 immutable Hugging Face revisions and 43 consumed shard paths are in [prep/data.py](prep/data.py). These are the exact prefixes selected by sorting eligible names, shuffling each list with seed 0, taking the first 100, and separating Python files from other code. The first shuffled file is held out per source. Single-file sources use a held-out prefix and exclude seen documents from training. Filtering rejects documents outside 41–199999 characters and duplicates within each pool. Each source has 32 validation rows, all scored.

This pass streams real shards. No historical MiniPLM or BETR ranking is available. UltraData-Code py shards feed code_py. Other languages feed code in shuffled order. IFM/Math-Reasoning math-thinking-qwen supplies worked math for tpt in place of freshly generated DeepSeek thoughts. The packer logs the shard names it reads. Data is packed directly at 2,049 tokens or eight times that width for bags. This replaces splitting historical 4K rows. The original best-fit packing, source metadata and compressibility ordering are adapted for direct streaming. Seed 0 and the historical 760-update schedule determined pool sizing with 4% headroom. The active timed series reuses the frozen pools.

The new series starts from random initialization. Offline labels, label sampling and distillation are absent. The 20 original named pools include public synthetic text sources where specified in the corpus mix. No pretrained weights are loaded. The historical GitHub reference stays outside this series.

## Preflight

Run .venv/bin/python run.py verify on the rental. It checks expected files, packed row sizes and the accepted checkpoint's step and token count. It cannot establish byte identity. Keep the same inputs and hardware for the series.
