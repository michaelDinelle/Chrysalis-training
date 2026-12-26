"""One isolated trial per run command. No model or CUDA imports in the controller."""

import signal, tempfile
import argparse, fcntl, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
from chrysalis.recipe import BATCH, BAG, COLD, SECONDS
from series import ROOT, SOURCES, append, current, history, add_report, complete, improves
from prep.sources import inputs, nonempty

RATE = 0.46946296296296297
FROZEN = ("train.py", "score.py", "chrysalis/__init__.py", "chrysalis/recipe.py",
          "chrysalis/data.py", "chrysalis/tok.py")


def runtime(root):
    """Only code needed to train and evaluate a checkpoint, including its CUDA kernels."""
    kernels = sorted((root / "chrysalis/kernels").glob("*.py"))
    if not kernels:
        raise ValueError("missing CUDA kernels")
    return [*FROZEN, *(p.relative_to(root) for p in kernels)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root=ROOT):
    inputs(root)
    for name in runtime(root):
        path = root / name
        if path.name != "__init__.py":
            nonempty(path)
    best = current(root)
    for name in SOURCES:
        path = root / "chrysalis" / name
        nonempty(path)
        if best:
            require(path.read_bytes() == (root / best["source"] / name).read_bytes(),
                    f"{name} differs from the champion. Preserve your edits and check the trial source.")
    return best


def prepare(root=ROOT):
    best = verify(root)
    require(best, "Run the unmodified baseline first")
    src = root / "chrysalis"
    draft = root / "candidate"
    draft.mkdir()
    for n in SOURCES:
        shutil.copyfile(src / n, draft / n)
    (draft / "parent").write_text(best["run"])


def device():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    name, mem = result.strip().split(", ")
    require("RTX 5090" in name and int(mem) < 1024, "need one idle RTX 5090")
    return name


def child(out, args, timeout, **kwargs):
    # A confirmed delete holds this directory exclusively while it waits for
    # trial.lock. Only the controller that owns this child may stop its group.
    fd = os.open(out, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def check():
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("cancelled by run deletion") from None
            fcntl.flock(fd, fcntl.LOCK_UN)

        check()
        proc = subprocess.Popen(args, cwd=out, start_new_session=True, **kwargs)
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    status = proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    check()
                    if time.monotonic() >= deadline:
                        raise
            if status:
                raise subprocess.CalledProcessError(status, args)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    finally:
        os.close(fd)


def process(out, script, timeout):
    env = {**os.environ, "OMP_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4", "PYTHONPATH": ""}
    # Leave room for the final FP32 average of the large embedding table.
    if script == "train" and "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    with (out / (script + ".log")).open("w") as f:
        child(out, [sys.executable, "-B", script + ".py"], timeout,
              env=env, stdout=f, stderr=subprocess.STDOUT)


def geometry(out, start):
    """Record the trained dimensions once, while the run files exist."""
    c = json.loads((out / "settings.json").read_text())["config"]
    n = start["params"]
    size = f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M"
    moe = f" · MoE {c['moe_topk']}/{c['moe_experts']}" if c.get("moe_experts") else ""
    return f"{c['layers']}L × {c['d']}d · {c['heads']}H{moe} · {size}"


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
        geometry=geometry(out, start),
    )


def pending(root):
    return [r["run"] for r in history(root) if r["val_bpb"] and r["diag_state"] != "complete"]


def check_snapshot(root, row):
    verify(root)
    out = root / "runs" / row["run"]
    require(not out.is_symlink() and not (out / "final").is_symlink(), "unexpected trial link")
    require(all((out / n).resolve() == (root / n).resolve() for n in ("tokenizer", "data")),
            "changed trial links")
    require(row["source"] == f"runs/{row['run']}/chrysalis" and
            row["checkpoint"] == f"runs/{row['run']}/final", "unexpected trial paths")
    for n in (*runtime(root), *("chrysalis/" + n for n in SOURCES), "final/model.safetensors", "final/meta.json"):
        path = out / n
        require(path.resolve() == path and path.is_file(), "missing or linked trial file")
        if path.name != "__init__.py":
            nonempty(path)
    measured_run = measured(out)
    require(all(measured_run[k] == int(row[k]) for k in ("steps", "tokens")), "different checkpoint")
    return out


def record_suite(root, row, result, elapsed, rate):
    require(result["step"] == int(row["steps"]) and result["tokens"] == int(row["tokens"])
            and complete(result["bench"]), "invalid diagnostics or checkpoint")
    add_report(root, row["run"], result["bench"], elapsed, rate)


def diagnose(name, root=ROOT):
    require(name in pending(root), "no pending evaluation for that run")
    row = next(r for r in history(root) if r["run"] == name)
    out = check_snapshot(root, row)
    require(device() == row["gpu"], "different GPU")
    rate = float(os.environ.get("HOURLY_USD", RATE))
    require(math.isfinite(rate) and rate > 0, "invalid rate")
    start = time.monotonic()
    try:
        # Import the trial's model and scorer from its own directory.
        with (out / "diagnostics.log").open("a") as log, \
                tempfile.TemporaryFile(mode="w+") as result:
            child(out, [sys.executable, "-B", "score.py", "--diagnostics"], 2400, stdout=result, stderr=log,
                  env={**os.environ, "OMP_NUM_THREADS":"4", "RAYON_NUM_THREADS":"3", "PYTHONPATH":""})
            result.seek(0)
            scored = json.loads(result.read().splitlines()[-1])
        elapsed = time.monotonic() - start
        check_snapshot(root, row)
        record_suite(root, row, scored, elapsed, rate)
    except (Exception, KeyboardInterrupt):
        add_report(root, name, None, time.monotonic() - start, rate)
        print(f"Incomplete diagnostics. Retry with .venv/bin/python run.py diagnose {name}", file=sys.stderr)
        raise
    if row["status"] == "discard":
        shutil.rmtree(out / "final")
    print(json.dumps(scored["bench"]), flush=True)


def trial(description, root=ROOT, lock=None):
    waiting = pending(root)
    if waiting:
        raise RuntimeError(f"Finish evaluation first with .venv/bin/python run.py diagnose {waiting[0]}")
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + os.urandom(3).hex()
    out = root / "runs" / name
    out.mkdir(parents=True)
    if lock is not None:
        lock.seek(0)
        lock.truncate()
        lock.write(name)
        lock.flush()
        fcntl.lockf(lock, fcntl.LOCK_EX, 0, 0)
    print(name, flush=True)
    began = time.monotonic()
    row = dict(run=name, status="failed", description=" ".join(description.split()), usd_h=RATE)
    try:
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
            require(any((draft / n).read_bytes() != (root / best["source"] / n).read_bytes() for n in SOURCES),
                    "unchanged candidate")
            row["parent"] = best["run"]
            draft.rename(saved)
            (saved / "parent").unlink()
        else:
            require(not (root / "candidate").exists(), "first run must be the stock baseline")
            saved.mkdir()
            for n in SOURCES:
                shutil.copyfile(src / n, saved / n)
        row["source"] = str(saved.relative_to(root))
        (saved / "kernels").mkdir()
        for n in runtime(root):
            shutil.copyfile(root / n, out / n)
        for n in ("tokenizer", "data"):
            (out / n).symlink_to("../../" + n, target_is_directory=True)
        start = time.monotonic()
        process(out, "train", 1800)
        row.update(measured(out))
        require(time.monotonic() - start >= row["seconds"], "training clock exceeds wall time")

        trial_paths = dict(row, checkpoint=str(out.relative_to(root) / "final"))
        check_snapshot(root, trial_paths)
        process(out, "score", 600)
        scored = json.loads((out / "score.log").read_text().splitlines()[-1])
        value = scored["val_bpb"]
        require(
            scored["step"] == row["steps"] and type(value) in (float, int) and 0 < value < math.inf,
            "invalid final score",
        )
        check_snapshot(root, trial_paths)
        row.update(val_bpb=value, checkpoint=trial_paths["checkpoint"], diag_state="pending",
                   status="keep" if improves(value, best) else "discard")
    finally:
        row["wall_s"] = round(time.monotonic() - began, 3)
        row["cad"] = round(row["wall_s"] * row["usd_h"] * 1.4339 / 3600, 6)
        append(root, row)
        if row["status"] == "failed" and (out / "final").is_dir():
            shutil.rmtree(out / "final")
        if (out / ".cache").is_dir():
            shutil.rmtree(out / ".cache")
        print(row["status"], row.get("val_bpb", ""), flush=True)
    diagnose(name, root)
    return history(root)[-1]


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["verify", "prepare", "run", "diagnose"])
    parser.add_argument("description", nargs="?")
    args = parser.parse_args()
    if args.command == "verify":
        if pending(ROOT):
            print("Pending diagnostics:", *pending(ROOT), file=sys.stderr)
        try:
            print(json.dumps(verify() or {"champion": None}, indent=2))
        except (FileNotFoundError, ValueError) as exc:
            parser.exit(1, f"Verification failed: {exc}. View recorded scores with python3 series.py.\n")
    else:
        Path("logs").mkdir(exist_ok=True)
        with open("logs/trial.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare()
            elif args.command == "diagnose":
                diagnose(args.description)
            elif args.description and args.description.strip():
                trial(args.description, lock=lock)
            else:
                parser.error("run requires a description")
