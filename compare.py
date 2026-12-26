"""One explicit, time-matched nanochat d6 reference on the current Chrysalis inputs."""
import fcntl
import json
import os
import subprocess
import sys
import time

from chrysalis.recipe import BAG, BATCH, COLD, MIXES, SECONDS, phase
from series import ROOT, COLUMNS, history, write_rows

REVISION = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"
SEQ, ROWS = 2048, 16
ACCUM = BATCH // (SEQ * ROWS)
ARGS = [f"--device-batch-size={ROWS}", f"--total-batch-size={BATCH}", f"--max-seq-len={SEQ}",
        "--depth=6", "--window-pattern=L", "--eval-every=-1", "--core-metric-every=-1",
        "--sample-every=-1", "--save-every=-1"]


def training_batches():
    """Use the original packed rows, RNG, phase cursors, bag boundaries and target masks."""
    from chrysalis.data import Prefetcher, Rows
    return Prefetcher(Rows(ROOT / "data/train", [(0, p, w) for p, w in MIXES.items()],
                           SEQ, ROWS, seed=0, bag=BAG))


def queue_step(loader, step, progress):
    # Same context ramp as train.py, including its untimed microbatch clock.
    ph = phase(progress)
    ramp, start, cold = 0.6, 8, COLD / 760
    t = cold + (ramp - cold) * progress / ramp
    window = None if progress >= ramp else int(start + (SEQ - start) * t / ramp)
    if step < COLD:
        window = lambda b: int(start + (SEQ - start) * b / ACCUM / (ramp * 760))
    loader.begin(ACCUM, ph, MIXES[ph], window, 0)
    return ph


def packed_loss(model, original, batch):
    """Pool all d6 input tables over visible tokens and score every unmasked bag target."""
    from chrysalis.kernels.linear_ce import linear_softcap_ce
    x, y, seq, _ = batch

    def embed(table):
        if x.ndim == 1:
            out = table(x)
        else:
            valid = (x >= 0).unsqueeze(-1)
            out = (table(x.clamp_min(0)) * valid).sum(1) / valid.sum(1).clamp_min(1)
        return out.view(ROWS, SEQ, -1)

    values = {k: embed(v) for k, v in original.value_embeds.items()}
    h = model(seq.pos.view(ROWS, SEQ), packed=(seq.cu32, embed(original.transformer.wte), values))
    # Full d6 vocabulary, BF16 projection and native tanh cap. No copy head or sampled softmax.
    return linear_softcap_ce(h.flatten(0, 1), original.lm_head.weight, y, 15.0)


def replace_once(source, replacements):
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"unexpected nanochat source at {old!r}")
        source = source.replace(old, new)
    return source


def packed_gpt(source):
    """Add a training-only packed input path to a private copy of the pinned GPT.

    idx is now the per-document rotary position when packed. Keep the original
    forward path for evaluation and the same weights, blocks and optimizer.
    """
    return replace_once(source, {
        "loss_reduction='mean'):": "loss_reduction='mean', packed=None):",
        "        x = self.transformer.wte(idx)": """        if packed is None:
            x = self.transformer.wte(idx)
        else:
            cu, x, values = packed
            cos_sin = self.cos[0, idx], self.sin[0, idx], cu""",
        "\n            x = torch.cat([x[:, :1],": """
            if packed is not None:
                gate = gate * (idx[:, 1:] != 0).unsqueeze(-1)
            x = torch.cat([x[:, :1],""",
        "ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None":
            """ve = (self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
                  ) if packed is None else values.get(str(i))""",
        "        cos, sin = cos_sin\n": "        cos, sin = cos_sin[:2]\n",
        "            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)":
            """            if len(cos_sin) == 3:
                from torch.nn.attention.varlen import varlen_attn
                cu = cos_sin[2]
                y = varlen_attn(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                cu, cu, T, T, window_size=(-1, 0))
            else:
                y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)""",
        "        softcap = 15 #": "        if packed is not None:\n            return x\n        softcap = 15 #",
    })


def timed_trainer(source):
    """Run Karpathy's optimizer and schedules on the shared loader and training clock."""
    start = source.index("dataloader_resume_state_dict =")
    end = source.index("\n\n", start)
    source = source[:start] + """train_loader = training_batches()
dataloader_state_dict = dict(seed=0, phases={})
""" + source[end:]
    return replace_once(source, {
        "tokenizer = get_tokenizer()\ntoken_bytes = get_token_bytes(device=device)": """from compare import ROOT, ACCUM, training_batches, queue_step, packed_loss
from chrysalis.tok import load
torch.manual_seed(0)
tokenizer = load(ROOT / "tokenizer")""",
        "# Go!\nwhile True:": """from chrysalis.recipe import Clock, COLD, SECONDS
assert grad_accum_steps == ACCUM and not resuming
clock = Clock(synchronize)
while True:""",
        "torch.compile(model, dynamic=False)": "torch.compile(model, dynamic=None)",
        "    last_step = step == num_iterations": "    last_step = clock.elapsed >= SECONDS",
        "    synchronize()\n    t0 = time.time()": """    progress = clock.begin()
    if clock.elapsed:
        num_iterations = COLD + math.ceil((step - COLD) * SECONDS / clock.elapsed)
    ph = queue_step(train_loader, step, progress)
    phases = dataloader_state_dict["phases"]
    phases[ph] = phases.get(ph, 0) + 1
    t0 = time.time()""",
        "        loss = model(x, y)": "        loss = packed_loss(model, orig_model, train_loader.batch())",
        "        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward": "",
        "    synchronize()\n    t1 = time.time()": """    clock.finish()
    if not math.isfinite(train_loss_f):
        raise ValueError("non-finite training loss")
    t1 = time.time()""",
        '    epoch = f"{dataloader_state_dict[\'epoch\']} pq: {dataloader_state_dict[\'pq_idx\']} rg: {dataloader_state_dict[\'rg_idx\']}"':
            '    epoch = ph',
        "total_training_time += dt": "total_training_time = clock.elapsed",
        "    if last_step:\n        break": """    if last_step:
        assert step == clock.steps and clock.previous < SECONDS <= clock.elapsed
        print("Measured", step, "updates", phases, clock.elapsed, "seconds")
        break""",
    })


class Nanochat:
    max_targets = 4096

    def __init__(self, model, bos):
        self.model, self.bos = model, bos

    def score_packed(self, pack, *, track_hits):
        """Right-pad independent prompts. Project only rows needed to score answers."""
        import numpy as np
        import torch

        width = max(map(len, pack.tokens))
        ids = np.full((len(pack.tokens), width), self.bos, dtype=np.int64)
        for pad, seq in zip(ids, pack.tokens):
            pad[:len(seq)] = seq
        cu = np.asarray(pack.cu)
        doc = np.searchsorted(cu[1:], pack.rows, side="right")
        row = torch.from_numpy(doc * width + pack.rows - cu[doc]).cuda()
        target = torch.from_numpy(np.asarray(pack.targets, dtype=np.int64)).cuda()

        def select(_, inputs):
            return (inputs[0].flatten(0, 1).index_select(0, row).unsqueeze(0),)

        with self.model.lm_head.register_forward_pre_hook(select):
            logits = self.model(torch.from_numpy(ids).cuda())[0]
        if track_hits:
            return logits.argmax(-1) == target
        return torch.nn.functional.cross_entropy(logits, target, reduction="none")


def check_training(meta):
    state = meta["dataloader_state_dict"]
    phases, cfg = state.get("phases", {}), meta["model_config"]
    seconds, steps = meta["loop_state"]["total_training_time"], meta["step"]
    if (state.get("seed") != 0 or list(phases) != list(MIXES) or min(phases.values()) <= 0
            or sum(phases.values()) != steps or phases["bag"] <= COLD
            or int(seconds) != SECONDS or meta["total_batch_size"] != BATCH
            or cfg["vocab_size"] != 65536 or cfg["n_layer"] != 6 or cfg["sequence_len"] != SEQ):
        raise ValueError("wrong data, model or training clock")
    return BATCH * (steps + phases["bag"] * (BAG - 1))


def evaluate():
    import torch
    from nanochat import checkpoint_manager
    import score
    from chrysalis.data import BOS

    tok = score.load_tokenizer(score.TOKENIZER)
    checkpoint_manager.get_tokenizer = lambda: tok
    with torch.inference_mode():
        model, _, meta = checkpoint_manager.load_model("base", torch.device("cuda"), phase="eval", model_tag="d6")
        meta["tokens_seen"] = check_training(meta)
        seconds, steps = meta["loop_state"]["total_training_time"], meta["step"]
        adapter = Nanochat(model, BOS)
        val_bpb = score.validation(adapter, tok)
        result = score.measure(tok, lambda: (adapter, meta))
        params = sum(p.numel() for p in model.parameters())
    return dict(run="nanochat-d6", status="reference", gpu=torch.cuda.get_device_name(),
                seconds=seconds, steps=steps, tokens=meta["tokens_seen"], val_bpb=val_bpb,
                positions_s=round((steps-COLD)*BATCH/seconds), diag_state="complete",
                source="compare.py", geometry=f"6L × 384d · 3H · dense · {params/1e6:.1f}M",
                description=f"Karpathy nanochat d6 · Chrysalis 20 pools and tokenizer · seed 0 · {COLD} warm-up updates + {SECONDS} s timed",
                **{field: result["bench"][key] for field, key in COLUMNS.items()})


def reproduce(work):
    src, deps = work / "src", work / "deps"
    src.mkdir()
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(work), PYTHONPATH=f"{deps}:{src}:{ROOT}",
               WANDB_MODE="disabled", OMP_NUM_THREADS="4", RAYON_NUM_THREADS="10",
               TORCHINDUCTOR_COMPILE_THREADS="4", PYTHONDONTWRITEBYTECODE="1")

    def run(*cmd):
        subprocess.run(cmd, cwd=src, env=env, check=True)

    def fetch(url, path):
        run("curl", "-fsSL", "--retry", "3", "--max-time", "120", url, "-o", path)

    fetch(f"https://codeload.github.com/karpathy/nanochat/tar.gz/{REVISION}", work / "src.tar.gz")
    run("tar", "-xzf", work / "src.tar.gz", "--strip-components=1", "--no-same-owner")
    uv = [ROOT / ".venv/bin/uv", "pip", "install", "--no-cache", "--python", sys.executable, "--target", deps]
    run(*uv, "--no-deps", "rustbpe==0.1.0", "tiktoken==0.11.0", "pyarrow==21.0.0", "psutil==7.1.0")
    run(*uv, "requests==2.32.5", "wandb==0.21.3")

    gpt = src / "nanochat/gpt.py"
    gpt.write_text(packed_gpt(gpt.read_text()))
    trainer = timed_trainer((src / "scripts/base_train.py").read_text())
    (src / "scripts/clocked.py").write_text(trainer)
    run("timeout", "950", sys.executable, "-Bu", "-m", "scripts.clocked", *ARGS)


def main():
    if sys.argv[1:] not in (["--once"], ["--rescore"]) or not sys.stdin.isatty():
        raise SystemExit("Manual comparison only. Requires --once or --rescore and interactive confirmation.")
    import run
    os.chdir(ROOT)
    work = ROOT / ".cache/nanochat-d6"
    train = sys.argv[1] == "--once"
    if train and work.exists():
        raise SystemExit("Existing nanochat cache. Use --rescore for saved weights.")
    if not train and not (work / "base_checkpoints/d6").is_dir():
        raise SystemExit("No saved comparison. Stopping without training.")
    with (ROOT / "logs/trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = run.verify()
        gpu = run.device()
        if (not current or current["gpu"] != gpu or int(float(current["seconds"])) != SECONDS
                or run.pending(ROOT) or (ROOT / "candidate").exists()):
            raise SystemExit("Need a matching GPU, a scored champion and no draft or pending evaluation.")
        action = f"prepare, train for {SECONDS}s and evaluate" if train else "evaluate saved weights"
        if input(f"Paid {gpu} · {action} · replace nanochat reference? Type RUN ONCE: ") != "RUN ONCE":
            raise SystemExit("Cancelled")
        if train:
            work.mkdir(parents=True)
            reproduce(work)
        os.environ.update(NANOCHAT_BASE_DIR=str(work), WANDB_MODE="disabled", RAYON_NUM_THREADS="10",
                          OMP_NUM_THREADS="4", PYTORCH_ALLOC_CONF="expandable_segments:True")
        sys.path[:0] = [str(work / "deps"), str(work / "src")]
        start = time.monotonic()
        row = evaluate()
        row["diag_s"] = round(time.monotonic() - start, 3)
        if row["gpu"] != gpu:
            raise ValueError("wrong evaluation device")
        write_rows(ROOT, history(), reference=row)
        print(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
