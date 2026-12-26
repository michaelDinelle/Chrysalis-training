"""Explicit, standalone nanochat comparison. Never called by the Chrysalis runner."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import sys
import time

from chrysalis.recipe import BATCH, COLD, SECONDS
from prep.sources import REVISIONS
from series import ROOT, COLUMNS, history, write_rows

REVISION = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"
CLIMBMIX = "karpathy/climbmix-400b-shuffle"
ARGS = "--depth=6 --device-batch-size=8 --window-pattern=L --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --save-every=-1".split()


def timed_trainer(source):
    """Only adapt the step horizon. The native optimizer and schedules stay upstream."""
    replacements = {
        "# Go!\nwhile True:": """from chrysalis.recipe import Clock, COLD, SECONDS
clock = Clock(synchronize)
while True:""",
        "last_step = step == num_iterations": "last_step = clock.elapsed >= SECONDS",
        "    synchronize()\n    t0 = time.time()": """    clock.begin()
    if clock.elapsed:
        # Estimate the endpoint for nanochat's native step-indexed schedules.
        num_iterations = COLD + math.ceil((step - COLD) * SECONDS / clock.elapsed)
    t0 = time.time()""",
        "    synchronize()\n    t1 = time.time()": """    clock.finish()
    if not math.isfinite(train_loss_f):
        raise ValueError("non-finite training loss")
    t1 = time.time()""",
        "total_training_time += dt": "total_training_time = clock.elapsed",
        "    if last_step:\n        break": """    if last_step:
        assert step == clock.steps and clock.previous < SECONDS <= clock.elapsed
        print("Measured", step, "updates", step * total_batch_size, "tokens", clock.elapsed, "seconds")
        break""",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"unexpected nanochat source at {old!r}")
        source = source.replace(old, new)
    return source


class Tokens:
    """Re-tokenize the same bytes, including row cuts through UTF-8 characters."""
    def __init__(self, tokenizer, source):
        import numpy as np
        from tokenizers.pre_tokenizers import ByteLevel

        self.enc, self.bos = tokenizer.enc, tokenizer.get_bos_token_id()
        self.nbytes = np.array([len(self.enc.decode_single_token_bytes(i)) for i in range(self.enc.n_vocab)])
        self.nbytes[self.bos] = 0
        # Invert the ByteLevel character map without a lossy Unicode decode.
        alphabet = set(map(ord, ByteLevel.alphabet()))
        raw = set(range(256))
        unmap = dict(zip(sorted(alphabet - raw), sorted(raw - alphabet), strict=True))
        self.parts = [source.id_to_token(i).translate(unmap).encode("latin1")
                      for i in range(source.get_vocab_size())]

    def validation_row(self, row):
        import numpy as np
        from chrysalis.data import BOS, PAD
        ids = row[row != PAD]
        if ids[0] != BOS or not np.array_equal(ids, row[:len(ids)]) or np.any((ids != BOS) & (ids < 16)):
            raise ValueError("expected untagged validation text with trailing padding")
        out = []
        for doc in np.split(ids, np.flatnonzero(ids[1:] == BOS) + 1):
            data = b"".join(self.parts[i] for i in doc[1:])
            body = self.enc._encode_bytes(data)
            if self.enc.decode_bytes(body) != data:
                raise ValueError("validation byte mismatch")
            out.append(self.bos)
            out.extend(body)
        a = np.array(out, dtype=np.int64)
        return a[:-1], a[1:], np.flatnonzero(a[:-1] == self.bos)

    def token_to_id(self, name):
        return self.enc.encode_single_token(name)

    def encode_np(self, texts):
        import numpy as np
        ids = [[self.bos, *s] for s in self.enc.encode_ordinary_batch(texts)]
        return np.concatenate([np.asarray(t, np.uint16) for t in ids]), np.array(list(map(len, ids)))

    def encode(self, text):
        from chrysalis.tok import Encoded
        body = self.enc.encode_ordinary(text)
        decoded, starts = self.enc.decode_with_offsets(body)
        if decoded != text:
            raise ValueError("continuation byte mismatch")
        return Encoded([self.bos, *body], [(0, 0), *zip(starts, starts[1:] + [len(text)])])

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def decode(self, ids):
        return self.enc.decode(ids)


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


def evaluate():
    import torch
    from nanochat.checkpoint_manager import load_model
    import score

    with torch.inference_mode():
        model, tok, meta = load_model("base", torch.device("cuda"), phase="eval", model_tag="d6")
        seconds, steps = meta["loop_state"]["total_training_time"], meta["step"]
        if (int(seconds) != SECONDS or steps <= COLD or meta["total_batch_size"] != BATCH
                or meta["dataloader_state_dict"]["epoch"] != 1):
            raise ValueError("mismatched budget, batch size or repeated data")
        tokens = Tokens(tok, score.load_tokenizer(score.TOKENIZER))
        adapter = Nanochat(model, tokens.bos)
        val_bpb = score.validation(adapter, tokens, tokens.validation_row)
        meta["tokens_seen"] = BATCH * steps
        result = score.measure(tokens, lambda: (adapter, meta))
    return dict(run="nanochat-d6", status="reference", gpu=torch.cuda.get_device_name(),
                seconds=seconds, steps=steps, tokens=BATCH * steps, val_bpb=val_bpb,
                positions_s=round((steps-COLD)*BATCH/seconds), diag_state="complete",
                source="compare.py", geometry="6L × 384d · 3H · dense · 73.5M",
                description=f"Karpathy nanochat d6 · ClimbMix · seed 42 · {COLD} warm-up updates + {SECONDS} s timed",
                **{field: result["bench"][key] for field, key in COLUMNS.items()})


def reproduce(work):
    src, deps = work / "src", work / "deps"
    data = work / "base_data_climbmix"
    src.mkdir()
    data.mkdir()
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

    def shard(i):
        file = f"shard_{i:05d}.parquet"
        fetch(f"https://huggingface.co/datasets/{CLIMBMIX}/resolve/{REVISIONS[CLIMBMIX]}/{file}", data / file)

    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(shard, [*range(14), 6542]))
    run(sys.executable, "-Bu", "-m", "scripts.tok_train")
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
