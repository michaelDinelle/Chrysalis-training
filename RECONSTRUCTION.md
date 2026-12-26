# Fresh baseline provenance

Historical reference c7a5620. The original corpus, selection scores, code split, repacker and teacher launch scripts were unavailable. This run is a reconstruction. It does not establish a speed or quality change against the historical run.

The input readers and 13-word overlap filter come from 24d3f5d4 prep/data.py. The filter covers all CORE and suite files, ignoring boilerplate present in over 50 rows. catalog.json records Hugging Face revisions and seed-0 shuffled paths. sources.json records files actually read. The first shuffled file is held out per source. Single-file sources use a held-out prefix and exclude seen documents from training. Filtering rejects documents outside 41–199999 characters and duplicates within each pool. Each source has 32 validation rows, all scored.

This pass streams real shards. No historical MiniPLM or BETR ranking is available. UltraData-Code py shards feed code_py. Other languages feed code in shuffled order. IFM/Math-Reasoning math-thinking-qwen supplies worked math for tpt in place of freshly generated DeepSeek thoughts. Use the manifest to check the actual shards reached. Data is packed directly at 2,049 tokens or eight times that width for bags. This replaces splitting historical 4K rows. The original best-fit packing, source metadata and compressibility ordering are adapted for direct streaming. Seed 0 and the historical 760-update schedule determined pool sizing with 4% headroom. The active timed series reuses the frozen pools.

The new series starts from random initialization. Offline labels, label sampling and distillation are absent. The 20 original named pools include public synthetic text sources where specified in the corpus mix. No pretrained weights are loaded. The historical GitHub reference stays outside this series.

fixed.sha256 covers the tokenizer, 92 prepared binary files and evaluation bundle. data.sha256 covers only the prepared files. The catalog and source manifests record revisions and shards. For future comparisons, reuse these exact binaries. See [program.md](program.md) for the timing and validation contract.
