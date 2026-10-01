"""Resume and extension tests for the training harness. GPU box: python tests/test_resume.py

- Exact resume: run A trains 8 steps straight, checkpointing at step 4. Run B starts from A's step-4 checkpoint and
  trains steps 4-7. The first resumed step must reproduce A's loss bitwise (same weights, optimizer state, data and
  RNG); later steps must track within a tolerance that covers non-deterministic backward kernels (atomics in flash
  attention's backward). Also checks the checkpoint layout, safetensors contents, pruning and the pre-decay copy.
- Settings: resuming with no flags trains with the run's own settings; a conflicting flag is refused.
- Extension: a finished 20-step run extended to 30 steps is archived whole and continues from the last state before
  its decay, with exactly the learning rates and the data batches of a run planned for 30 steps from the start.
- Keeping the decay: a run extended in the middle of its decay with --keep-decay goes on along the same decay curve
  stretched to the new end, without a jump in the learning rate, and a plain resume keeps that schedule.
- Preemption: SIGTERM checkpoints synchronously and exits cleanly.
- Training procedures (research/10): a run with token superposition and depth growth logs both, grows 8 -> 12 layers,
  and resumes bitwise from inside the bag phase and from just before the growth; --init-from starts a new run from
  another run's state with its own decay mix.
"""
import json
import math
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = "/root/data/test_resume"
# 61 steps with --decay-frac 0.9: the decay-phase data mix switches at step 6, inside the resumed window (4-7).
COMMON = ["--rung", "A", "--tokens", "4e6", "--batch-tokens", "65536", "--micro-tokens", "16384", "--warmup", "2", "--decay-frac", "0.9",
          "--eval-every", "1000", "--eval-batches", "1", "--save-every", "4", "--log-every", "1", "--keep", "2"]


def run(out, *extra, common=True, ok=True):
    r = subprocess.run([sys.executable, "train.py", "--out", out, *(COMMON if common else []), *extra], cwd=REPO,
                       capture_output=True, text=True)
    if not ok:
        return r
    assert r.returncode == 0, r.stderr[-3000:]
    return {rec["step"]: rec["loss"] for rec in map(json.loads, open(f"{out}/log.jsonl")) if "loss" in rec}


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    try:
        for check in (exact_resume, settings, extension, keep_decay, preemption, procedures):
            check()
            shutil.rmtree(TMP, ignore_errors=True)  # each check's runs go once it passes: even tiny runs' checkpoints
    finally:  # take gigabytes
        shutil.rmtree(TMP, ignore_errors=True)


def exact_resume():
    a, b = f"{TMP}/a", f"{TMP}/b"
    losses_a = run(a, "--max-steps", "8")
    steps = sorted(d for d in os.listdir(f"{a}/ckpt") if d.startswith("step_"))
    assert steps == ["step_0000004", "step_0000008"], steps
    files = sorted(os.listdir(f"{a}/ckpt/step_0000004"))
    assert files == ["meta.json", "model.safetensors", "optim.safetensors"], files
    from safetensors import safe_open
    with safe_open(f"{a}/ckpt/step_0000004/optim.safetensors", "pt") as f:
        keys = list(f.keys())
    assert any(k.startswith("muon.") for k in keys) and any(k.endswith(".exp_avg") for k in keys) and "rng.cuda" in keys
    # the last state before the decay (step 6), kept whole and apart from LATEST and rotation, to branch extensions from
    assert sorted(os.listdir(f"{a}/ckpt/pre_decay")) == files and json.load(open(f"{a}/ckpt/pre_decay/meta.json"))["step"] == 6

    os.makedirs(f"{b}/ckpt")
    shutil.copytree(f"{a}/ckpt/step_0000004", f"{b}/ckpt/step_0000004")
    open(f"{b}/ckpt/LATEST", "w").write("step_0000004")
    losses_b = run(b, "--max-steps", "4")
    assert sorted(losses_b) == [4, 5, 6, 7], sorted(losses_b)
    assert losses_b[4] == losses_a[4], (losses_a[4], losses_b[4])
    drift = max(abs(losses_b[s] - losses_a[s]) / losses_a[s] for s in (5, 6, 7))
    assert drift < 2e-3, {s: (losses_a[s], losses_b[s]) for s in (4, 5, 6, 7)}
    print(f"ok  exact resume: step-4 loss bitwise equal ({losses_a[4]:.6f}); steps 5-7 (across the decay-mix switch "
          f"at step 6) within {drift:.1e}; safetensors layout, pruning and the pre-decay checkpoint ok")


def settings():
    """Resuming with only --out trains with the run's own settings (here a non-default learning rate)."""
    d = f"{TMP}/d"
    run(d, "--max-steps", "4", "--lr", "0.004")
    run(d, "--max-steps", "4", common=False)
    resume = [json.loads(line) for line in open(f"{d}/log.jsonl") if '"event": "resume"' in line][-1]
    assert resume["args"]["lr"] == 0.004 and resume["args"]["rung"] == "A", resume["args"]
    r = run(d, "--max-steps", "4", "--lr", "0.006", common=False, ok=False)
    assert r.returncode != 0 and "differ from the run's" in r.stderr, r.stderr[-500:]
    shutil.rmtree(f"{d}/ckpt")  # a run whose checkpoints are elsewhere: no new run may start on top of its log
    r = run(d, "--max-steps", "4", ok=False)
    assert r.returncode != 0 and "no checkpoint to resume" in r.stderr, r.stderr[-500:]
    print("ok  resume with no flags keeps the run's settings; a conflicting flag is refused; no new run starts on an old log")


def extension():
    """A finished 20-step run (decay from step 10) extended to 30 steps is archived whole and continues from its state
    before the decay with exactly the schedule and the data a run planned for 30 steps uses. (Losses of two separate
    runs can't be compared bitwise: backward kernels use atomics, so independent runs drift in the last bits.)"""
    e = f"{TMP}/e"
    run(e, "--decay-frac", "0.5", "--save-every", "4", "--steps", "20")
    pre = json.load(open(f"{e}/ckpt/pre_decay/meta.json"))
    assert pre["step"] == 10, pre["step"]
    run(e, "--steps", "30", common=False)
    archived = [json.loads(line) for line in open(f"{TMP}/archive/e-20/log.jsonl")]
    assert archived[-1]["event"] == "done" and archived[-1]["step"] == 20, archived[-1]
    assert os.path.exists(f"{TMP}/archive/e-20/ckpt/step_0000020/model.safetensors")
    recs = [json.loads(line) for line in open(f"{e}/log.jsonl")]
    events = [(x["event"], x["step"]) for x in recs if "event" in x]
    assert events == [("start", 0), ("resume", 10), ("decay_mix", 15), ("done", 30)], events
    from chrysalis.data import Loader
    from chrysalis.optim import wsd
    lr = {r["step"]: r["lr"] for r in recs if "lr" in r and r["step"] >= 10}  # the 30-step schedule, exactly
    assert all(lr[s] == 0.008 * wsd(s, 30, 2, 0.5) for s in range(10, 30)), lr
    parse = lambda m: {k: float(v) for k, v in (kv.split("=") for kv in m.split(",") if kv)}  # noqa: E731
    a = pre["args"]
    new = lambda: Loader(a["data"], parse(a["mix"]), a["seq_len"], 4, "train", a["seed"],  # noqa: E731
                         switch=(15 * 4, parse(a["decay_mix"])))  # 4 micro-batches per step; decay mix from step 15
    planned, extended = new(), new()
    for _ in range(40):  # a run planned for 30 steps, through step 9
        planned.sample_rows()
    extended.load_state(pre["loader"])
    for _ in range(40):  # steps 10-19: the same batches, across the switch to the decay mix
        assert (planned.sample_rows() == extended.sample_rows()).all()
    print("ok  extend a finished run 20 -> 30 steps: archived whole, continued from step 10 (before its decay) with the "
          "30-step schedule and data exactly")


def keep_decay():
    """--keep-decay: stretch the rest of the decay over the new steps; refused once the decay has ended."""
    g = f"{TMP}/g"
    run(g, "--decay-frac", "0.5", "--save-every", "4", "--steps", "20", "--max-steps", "14")  # decays from 10, stops at 14
    run(g, "--steps", "30", "--keep-decay", "--max-steps", "6", common=False)  # steps 14-19 on the stretched decay
    run(g, common=False)  # a plain resume at 20 keeps the stretched schedule, to the end at 30
    lr = {r["step"]: r["lr"] for r in map(json.loads, open(f"{g}/log.jsonl")) if "lr" in r}
    peak, p = 0.008, (14 - 10) / (20 - 10)
    d = (14 - p * 30) / (1 - p)  # the stretched decay's start: step 14 sits at the same point of the decay
    assert abs(lr[14] - peak * (1 - p ** 0.5)) < 1e-12, (lr[14], peak * (1 - p ** 0.5))
    assert all(abs(lr[s] - peak * (1 - ((s - d) / (30 - d)) ** 0.5)) < 1e-12 for s in range(14, 30)), lr
    assert lr[13] > lr[14] > lr[20] > lr[29], lr
    r = run(g, "--steps", "40", "--keep-decay", common=False, ok=False)
    assert r.returncode != 0 and "nothing left to stretch" in r.stderr, r.stderr[-500:]
    print(f"ok  --keep-decay: from step 14 the decay goes on to the new end at 30 without a jump (learning rate "
          f"{lr[13]:.2e}, {lr[14]:.2e}, {lr[15]:.2e}), a plain resume keeps it, and a finished decay is refused")


def preemption():
    """SIGTERM mid-run must checkpoint synchronously and exit 0."""
    import signal
    import time
    c = f"{TMP}/c"
    p = subprocess.Popen([sys.executable, "train.py", "--out", c, *COMMON, "--max-steps", "1000"], cwd=REPO,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while not (os.path.exists(f"{c}/log.jsonl") and sum("loss" in line for line in open(f"{c}/log.jsonl")) >= 2):
        time.sleep(1)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=300) == 0
    events = [json.loads(line) for line in open(f"{c}/log.jsonl")]
    pre = [e for e in events if e.get("event") == "preempted"]
    assert pre and open(f"{c}/ckpt/LATEST").read() == f"step_{pre[0]['step']:07d}", pre
    print(f"ok  preemption: SIGTERM -> checkpoint at step {pre[0]['step']} and clean exit")


def procedures():
    flags = ["--set", "layers=12", "--steps", "16", "--decay-frac", "0.25", "--tst-frac", "0.25", "--tst-bag", "4",
             "--grow-at", "0.5", "--save-every", "2", "--keep", "20"]
    a = f"{TMP}/p"
    la = run(a, *flags)
    events = [(e["event"], e["step"]) for e in map(json.loads, open(f"{a}/log.jsonl")) if "event" in e]
    assert events == [("start", 0), ("tst_end", 4), ("grow", 8), ("decay_mix", 12), ("done", 16)], events
    layers = {k: json.load(open(f"{a}/ckpt/step_{k:07d}/meta.json"))["config"]["layers"] for k in (8, 10)}
    assert layers == {8: 8, 10: 12}, layers
    assert all(math.isfinite(la[k]) for k in la), la
    for k in (2, 8):  # inside the bag phase; the step that grows
        b = f"{TMP}/q{k}"
        os.makedirs(f"{b}/ckpt")
        shutil.copytree(f"{a}/ckpt/step_{k:07d}", f"{b}/ckpt/step_{k:07d}")
        open(f"{b}/ckpt/LATEST", "w").write(f"step_{k:07d}")
        lb = run(b, *flags, "--max-steps", "2")
        assert lb[k] == la[k], (k, la[k], lb[k])
    c = f"{TMP}/r"  # a decay-phase variant of run a, from its state at the decay
    lc = run(c, *flags, "--init-from", f"{a}/ckpt/step_0000012", "--decay-mix", "math=1")
    ev = [e for e in map(json.loads, open(f"{c}/log.jsonl")) if "event" in e]
    assert [(e["event"], e["step"]) for e in ev] == [("start", 12), ("decay_mix", 12), ("done", 16)], ev
    assert ev[1]["mix"] == {"math": 1.0} and sorted(lc) == [12, 13, 14, 15], (ev, sorted(lc))
    print(f"ok  token superposition and depth growth: events logged, 8 -> 12 layers (loss {la[7]:.3f} -> {la[8]:.3f} "
          f"across the growth), bitwise resume inside the bag phase and at the growth step; --init-from ok")


if __name__ == "__main__":
    main()
