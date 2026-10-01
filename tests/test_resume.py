"""Exact-resume test for the training harness. GPU box: python tests/test_resume.py

Run A trains 8 steps straight, checkpointing at step 4. Run B starts from A's step-4 checkpoint and trains steps
4-7. The first resumed step must reproduce A's loss bitwise (same weights, optimizer state, data and RNG); later
steps must track within a tolerance that covers non-deterministic backward kernels (atomics in flash attention's
backward). Also checks the checkpoint layout, safetensors contents and pruning.
"""
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/root/data/test_resume"
# 61 steps with --decay-frac 0.9: the decay-phase data mix switches at step 6, inside the resumed window (4-7).
COMMON = ["--rung", "A", "--tokens", "4e6", "--batch-tokens", "65536", "--micro-tokens", "16384", "--warmup", "2", "--decay-frac", "0.9",
          "--eval-every", "1000", "--eval-batches", "1", "--save-every", "4", "--log-every", "1", "--keep", "2"]


def run(out, *extra):
    r = subprocess.run([sys.executable, "train.py", "--out", out, *COMMON, *extra], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return {rec["step"]: rec["loss"] for rec in map(json.loads, open(f"{out}/log.jsonl")) if "loss" in rec}


def main():
    shutil.rmtree(TMP, ignore_errors=True)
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

    # Preemption: SIGTERM mid-run must checkpoint synchronously and exit 0.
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


if __name__ == "__main__":
    main()
