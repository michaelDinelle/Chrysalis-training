"""One isolated trial per run command. No model or CUDA imports in the controller."""

import argparse, ast, fcntl, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
from budget import BATCH, BAG, COLD, DECAY_START, SECONDS
from series import ROOT, SOURCES, append, current, digest, recipe
from progress import render

RATE = 0.46946296296296297
FROZEN = (
    "train.py",
    "budget.py",
    "score.py",
    "chrysalis/__init__.py",
    "chrysalis/data.py",
    "chrysalis/tok.py",
)


def constants(path):
    found = {}
    for node in ast.parse(open(os.path.join(ROOT, path)).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t, v = node.targets[0], node.value
            for name, x in (
                zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]
            ):
                if isinstance(x, ast.Call) and getattr(x.func, "id", None) == "dict":
                    x = ast.Dict([ast.Constant(k.arg) for k in x.keywords], [k.value for k in x.keywords])
                elif isinstance(x, ast.Call) and getattr(x.func, "id", None) == "Config":
                    x = ast.List(x.args)
                try:
                    found[name.id] = ast.literal_eval(x)
                except (AttributeError, ValueError):
                    pass
    return found


def settings(out):
    m, t, o = (
        constants(out / "chrysalis/model.py"),
        constants("train.py"),
        constants(out / "chrysalis/optim.py"),
    )
    d, layers, d_ff = m["CONFIG"]
    mix = lambda x: ",".join(f"{k}={v}" for k, v in x.items())
    pools = {}
    for f in Path("data/train").glob("*/*.bin"):
        if f.name != "val.bin":
            pools[f.parent.name] = pools.get(f.parent.name, 0) + f.stat().st_size // 2
    return dict(
        config=dict(
            d=d,
            layers=layers,
            d_ff=d_ff,
            vocab=m["VOCAB"],
            heads=m["HEADS"],
            head_dim=m["HEAD_DIM"],
            kv_heads=m["KV_HEADS"],
            attn_every=m["ATTN_EVERY"],
            rope_frac=m["ROPE_FRAC"],
            attn_gate=True,
            sink=True,
            gated_norm=True,
            softcap=m["SOFTCAP"],
            moe_experts=m["EXPERTS"],
            moe_topk=m["TOPK"],
            moe_shared=1,
            moe_every=2,
            mome_rows=m["MOME_ROWS"],
            mome_slots=m["MOME_SLOTS"],
            residual="dar",
        ),
        args=dict(
            batch_tokens=BATCH,
            seq_len=t["SEQ"],
            lr=o["LR"],
            warmup=t["WARMUP"],
            decay_frac=1 - DECAY_START,
            wd=o["WD"],
            clip=t["CLIP"],
            mix=mix(t["MIX"]),
            decay_mix=mix(t["DECAY_MIX"]),
        ),
        pools=pools,
    )


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root=ROOT):
    for manifest in ("protocol.sha256", "fixed.sha256"):
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    files = {str(p.relative_to(root)) for p in (root / "data/train").glob("*/*") if p.is_file()}
    require(
        files == {l.split(maxsplit=1)[1].strip() for l in (root / "data.sha256").read_text().splitlines()},
        "unexpected data",
    )
    require(
        len(files) == 92 and len(list((root / "data/train").glob("*/val.bin"))) == 20, "incomplete corpus"
    )
    best = current(root)
    if best:
        require(
            best["weights"] == digest([root / best["checkpoint"] / "model.safetensors"]),
            "checkpoint digest mismatch",
        )
        require(
            best["protocol"] == digest([root / "protocol.sha256"])
            and best["data"] == digest([root / "fixed.sha256"]),
            "series mismatch",
        )
    return best


def prepare(root=ROOT):
    best = verify(root)
    require(best, "Run the unmodified baseline first")
    src = root / "runs" / best["run"] / "chrysalis"
    draft = root / "candidate"
    draft.mkdir()
    for n in SOURCES:
        shutil.copyfile(src / n, draft / n)
    (draft / "parent").write_text(best["run"])


def device():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    uuid, name, mem = result.strip().split(", ")
    require("RTX 5090" in name and int(mem) < 1024, "need one idle RTX 5090")
    return hashlib.sha256(uuid.encode()).hexdigest()


def process(out, script, timeout):
    env = {**os.environ, "OMP_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4", "PYTHONPATH": ""}
    with (out / (script + ".log")).open("w") as f:
        proc = subprocess.Popen(
            [sys.executable, "-B", script + ".py"],
            cwd=out,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if proc.wait(timeout=timeout):
                raise RuntimeError(f"{script} failed, see {f.name}")
        finally:
            if proc.poll() is None:
                import signal

                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def measured(out):
    records = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
    start, end = records[0], records[-1]
    require(
        start["event"] == "start" and start["budget_seconds"] == SECONDS and start["cold_updates"] == COLD,
        "wrong budget",
    )
    steps, bags = end["step"], end["bag_updates"]
    require(
        end["event"] == "done" and isinstance(steps, int) and steps > COLD and COLD <= bags <= steps,
        "incomplete run",
    )
    require(0 <= end["previous"] < SECONDS <= end["elapsed"] < math.inf, "missed clock boundary")
    require(
        not any(r.get("event") == "skip" or not math.isfinite(r.get("loss", 0)) for r in records),
        "invalid update",
    )
    require(
        records[-2]["step"] == steps - 1 and records[-2]["skipped"] == 0 and "loss" in records[-2],
        "missing last update",
    )
    tokens = (steps + bags * (BAG - 1)) * BATCH
    meta = json.loads((out / "final/meta.json").read_text())
    require(tokens == end["tokens_seen"] == meta["tokens_seen"] and steps == meta["step"], "wrong checkpoint")
    require((out / "final/model.safetensors").stat().st_size > 0, "empty model")
    return dict(
        steps=steps,
        tokens=tokens,
        seconds=end["elapsed"],
        positions_s=round((steps - COLD) * BATCH / end["elapsed"]),
        flops=round(steps * BATCH * start["flops_per_token"]),
    )


def trial(description, root=ROOT):
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + os.urandom(3).hex()
    out = root / "runs" / name
    out.mkdir(parents=True)
    print(name, flush=True)
    began = time.monotonic()
    row = dict(run=name, status="failed", description=" ".join(description.split()), usd_h=RATE)
    try:
        row.update(data=digest([root / "fixed.sha256"]), protocol=digest([root / "protocol.sha256"]))
        best = verify(root)
        row["gpu"] = device()
        rate = float(os.environ.get("HOURLY_USD", RATE))
        require(math.isfinite(rate) and rate > 0, "invalid rate")
        row["usd_h"] = rate
        require(shutil.disk_usage(root).free > 6e9, "insufficient space")
        src = root / "chrysalis"
        saved = out / "chrysalis"
        if best:
            require(row["gpu"] == best["gpu"], "GPU changed")
            draft = root / "candidate"
            require(not draft.is_symlink(), "invalid draft")
            require((draft / "parent").read_text() == best["run"], "stale candidate")
            require(
                set(p.name for p in draft.iterdir()) == set(SOURCES) | {"parent"}
                and all(p.is_file() and not p.is_symlink() for p in draft.iterdir()),
                "unexpected candidate files",
            )
            require(recipe(draft) != best["code"], "unchanged candidate")
            row["parent"] = best["run"]
            draft.rename(saved)
        else:
            require(not (root / "candidate").exists(), "first run must be the stock baseline")
            saved.mkdir()
            for n in SOURCES:
                shutil.copyfile(src / n, saved / n)
        row["code"] = recipe(saved)
        for n in FROZEN:
            shutil.copyfile(root / n, out / n)
        for n in ("kernels", "tokenizer", "data"):
            (out / n).symlink_to("../../" + n, target_is_directory=True)
        (out / "settings.json").write_text(json.dumps(settings(out)))
        start = time.monotonic()
        process(out, "train", 1800)
        row.update(measured(out))
        require(time.monotonic() - start >= row["seconds"], "training clock exceeds wall time")

        def intact():
            require(
                all((out / n).resolve() == (root / n).resolve() for n in ("kernels", "tokenizer", "data")),
                "changed inputs",
            )
            verify(root)
            require(
                recipe(saved) == row["code"]
                and digest([out / n for n in FROZEN]) == digest([root / n for n in FROZEN]),
                "trial files changed",
            )

        intact()
        weights = digest([out / "final/model.safetensors"])
        process(out, "score", 600)
        scored = json.loads((out / "score.log").read_text().splitlines()[-1])
        value = scored["val_bpb"]
        require(
            scored["step"] == row["steps"] and type(value) in (float, int) and 0 < value < math.inf,
            "invalid final score",
        )
        intact()
        require(
            weights == digest([out / "final/model.safetensors"]) and measured(out)["steps"] == row["steps"],
            "checkpoint changed during scoring",
        )
        if not best or value < float(best["val_bpb"]):
            row.update(checkpoint=str(out.relative_to(root) / "final"), weights=weights, status="keep")
        else:
            row["status"] = "discard"
        row["val_bpb"] = value
    finally:
        row["wall_s"] = round(time.monotonic() - began, 3)
        row["cad"] = round(row["wall_s"] * row["usd_h"] * 1.4339 / 3600, 6)
        append(root, row)
        if row["status"] != "keep" and (out / "final").is_dir():
            shutil.rmtree(out / "final")
        if (out / ".cache").is_dir():
            shutil.rmtree(out / ".cache")
        render(root)
        print(row["status"], row.get("val_bpb", ""), flush=True)
    return row


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["verify", "prepare", "run"])
    parser.add_argument("description", nargs="?")
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify() or {"champion": None}, indent=2))
    else:
        Path("logs").mkdir(exist_ok=True)
        with open("logs/trial.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare()
            elif args.description and args.description.strip():
                trial(args.description)
            else:
                parser.error("run requires a description")
