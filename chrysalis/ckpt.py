"""Checkpoints: safetensors + a JSON manifest, staged to pinned CPU memory and written by a background thread,
atomically, keeping the last `keep`. A resumed run restores weights, optimizer moments, the data-loader position and
the RNG states, so it continues exactly where it stopped (tests/test_resume.py).

  OUT/ckpt/step_0001234/model.safetensors   weights and buffers (fp32 masters, names without torch.compile prefixes)
                       /optim.safetensors   Muon momenta, AdamW moments and steps, RNG states
                       /meta.json           step, tokens seen, loader state, config, args, git commit
  OUT/ckpt/LATEST                           name of the newest complete checkpoint
  OUT/ckpt/pre_decay/                       the last full state before the learning-rate decay, never rotated out

saved_args() and branch() make resuming and extending a run one command (train.py, rental/launch.sh).
"""
import json
import os
import shutil
import subprocess
import threading
import time

import torch
from safetensors.torch import load_file, save_file


def _plain(name):
    return name.replace("._orig_mod", "")


def _names(model):
    return {id(p): _plain(n) for n, p in model.named_parameters()}


def _optim_tensors(model, muon, adamw):
    names, out = _names(model), {}
    for p, st in muon.state.items():  # momentum m, and with Muon-VS its variance v and step count t
        for k, v in st.items():
            out[f"muon.{names[id(p)]}.{k}"] = v if torch.is_tensor(v) else torch.tensor(float(v))
    for p, st in adamw.state.items():
        for k, v in st.items():
            out[f"adamw.{names[id(p)]}.{k}"] = v if torch.is_tensor(v) else torch.tensor(float(v))
    out["rng.cpu"] = torch.get_rng_state()
    out["rng.cuda"] = torch.cuda.get_rng_state()
    return out


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


class Checkpointer:
    def __init__(self, out, keep=3):
        self.root = os.path.join(out, "ckpt")
        self.keep = keep
        self.pinned = {}  # pinned staging buffers, keyed by tensor name: freed once their write lands (Chrysalis 6's
        # weights and moments would otherwise hold ~13 GB of a 30 GB box's RAM between saves)
        self.thread = None
        os.makedirs(self.root, exist_ok=True)

    def latest(self):
        path = os.path.join(self.root, "LATEST")
        if not os.path.exists(path):
            return None
        name = open(path).read().strip()
        return os.path.join(self.root, name) if os.path.isdir(os.path.join(self.root, name)) else None

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def _stage(self, prefix, tensors):
        """GPU -> pinned CPU copies (async), synchronized once by the caller."""
        out = {}
        for k, v in tensors.items():
            v = v.detach().contiguous()
            key = f"{prefix}{k}"
            buf = self.pinned.get(key)
            if buf is None or buf.shape != v.shape or buf.dtype != v.dtype:
                buf = self.pinned[key] = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
            buf.copy_(v, non_blocking=True)
            out[k] = buf
        return out

    def save(self, step, model, muon, adamw, meta, blocking=False, pin=None, weights_only=False):
        """Stage everything to CPU now (the GPU pauses for ~a PCIe copy), then write in the background. pin: write it
        as ckpt/<pin> instead, a side copy that is neither LATEST nor ever rotated out. weights_only: no optimizer
        state (a copy to score, not to resume: load() marks it fresh_optimizer)."""
        self.wait()  # one write in flight
        files = {"model": self._stage("model.", {_plain(k): v for k, v in model.state_dict().items()})}
        if not weights_only:
            files["optim"] = self._stage("optim.", _optim_tensors(model, muon, adamw))
        torch.cuda.synchronize()
        meta = dict(meta, step=step, saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git=git_commit())
        name = pin or f"step_{step:07d}"

        def write():
            tmp = os.path.join(self.root, f".{name}.tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            try:  # each staged dict straight from files: a loop variable kept the last one (the moments, ~12 GB pinned)
                for fname in list(files):  # alive through the release below, and cached in torch's host allocator for good
                    save_file(files.pop(fname), os.path.join(tmp, f"{fname}.safetensors"), metadata={"step": str(step)})
            finally:  # a failed write too: its ~20 GB of pinned buffers (rounded up to powers of two) starved the page
                # cache of the memory-mapped data until the loader stalled (Chrysalis 6, a full disk at step 3,500)
                files.clear()
                self.pinned.clear()
                torch._C._host_emptyCache()  # torch caches freed pinned memory: hand it back to the box
            with open(os.path.join(tmp, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            final = os.path.join(self.root, name)
            shutil.rmtree(final, ignore_errors=True)
            os.replace(tmp, final)  # atomic: a crash mid-write never leaves a half checkpoint under a real name
            if pin:
                return
            with open(os.path.join(self.root, "LATEST.tmp"), "w") as f:
                f.write(name)
            os.replace(os.path.join(self.root, "LATEST.tmp"), os.path.join(self.root, "LATEST"))
            # oldest first by step, not name: the Dyck phase's steps are negative (train.py --dyck)
            done = sorted((d for d in os.listdir(self.root) if d.startswith("step_")), key=lambda d: int(d[5:]))
            for old in done[: max(0, len(done) - self.keep)]:
                shutil.rmtree(os.path.join(self.root, old), ignore_errors=True)

        if blocking:
            write()
        else:
            self.thread = threading.Thread(target=write)
            self.thread.start()

    def load(self, path, model, muon, adamw):
        """Restore into an uncompiled model and freshly built optimizers; returns meta.json. A checkpoint without
        optim.safetensors (a scored copy keeps only the weights and meta.json) leaves the optimizers' moments at zero
        and marks meta["fresh_optimizer"]."""
        model.load_state_dict(load_file(os.path.join(path, "model.safetensors"), device="cuda"))
        meta = json.load(open(os.path.join(path, "meta.json")))
        if not os.path.exists(os.path.join(path, "optim.safetensors")):
            return dict(meta, fresh_optimizer=True)
        opt = load_file(os.path.join(path, "optim.safetensors"), device="cuda")
        by_name = {_plain(n): p for n, p in model.named_parameters()}
        for key, v in opt.items():
            kind, rest = key.split(".", 1)
            if kind == "rng":
                continue
            pname, field = rest.rsplit(".", 1)
            p = by_name[pname]
            if kind == "muon":
                muon.state[p][field] = int(v.item()) if field == "t" else v
            else:
                adamw.state[p][field] = v
        torch.set_rng_state(opt["rng.cpu"].cpu())
        torch.cuda.set_rng_state(opt["rng.cuda"].cpu())
        return meta


def saved_args(out):
    """The arguments the run in `out` trains with (its newest checkpoint's meta.json), or None for a new run."""
    path = os.path.join(out, "ckpt", "LATEST")
    if not os.path.exists(path):
        return None
    meta = os.path.join(out, "ckpt", open(path).read().strip(), "meta.json")
    return json.load(open(meta)).get("args") if os.path.exists(meta) else None


def branch(out, label):
    """Extend a run that already began its decay: archive it whole as runs/archive/<name>-<label> (weights as hard
    links, files that change as copies), then roll it back to ckpt/pre_decay, the last state before the decay: its
    log and scores end there, later checkpoints and scored copies leave (they stay in the archive), and LATEST points
    at pre_decay. The run then continues as if the longer schedule had been planned from the start."""
    out = out.rstrip("/")
    pre = os.path.join(out, "ckpt", "pre_decay")
    step = json.load(open(os.path.join(pre, "meta.json")))["step"]
    archive = os.path.join(os.path.dirname(out), "archive", f"{os.path.basename(out)}-{label}")
    if os.path.exists(archive):
        raise SystemExit(f"branch: {archive} already exists")
    for d, _, files in os.walk(out):  # safetensors are written once, never in place: hard links are safe for those
        for f in files:
            if f == "evaluating.json":
                continue
            src = os.path.join(d, f)
            dst = os.path.join(archive, os.path.relpath(src, out))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            (os.link if f.endswith(".safetensors") else shutil.copy2)(src, dst)
    for f in (f"{out}.out", f"{out}-evals.log"):  # the launcher's logs, as they stand
        if os.path.exists(f):
            shutil.copy2(f, os.path.join(archive, os.path.basename(f)))

    def rewrite(path, keep):  # a new file renamed over the old: the archive's copy is a different file anyway
        if not os.path.exists(path):
            return
        lines = [line for line in open(path) if line.strip()]
        cut = next((i for i, line in enumerate(lines) if not keep(json.loads(line))), len(lines))
        with open(path + ".tmp", "w") as f:
            f.writelines(lines[:cut] if path.endswith("log.jsonl") else [line for line in lines if keep(json.loads(line))])
        os.replace(path + ".tmp", path)

    rewrite(os.path.join(out, "log.jsonl"), lambda r: r.get("step", -1) < step)  # the steps from here on are redone
    rewrite(os.path.join(out, "evals.jsonl"), lambda r: r["step"] <= step)
    for d in os.listdir(os.path.join(out, "scored")) if os.path.isdir(os.path.join(out, "scored")) else []:
        if int(d.rsplit("_", 1)[1]) > step:
            shutil.rmtree(os.path.join(out, "scored", d))
    for d in os.listdir(os.path.join(out, "ckpt")):
        if d.startswith("step_"):
            shutil.rmtree(os.path.join(out, "ckpt", d))
    with open(os.path.join(out, "ckpt", "LATEST"), "w") as f:
        f.write("pre_decay")
    for f in (os.path.join(out, "evaluating.json"), f"{out}.DONE"):
        if os.path.exists(f):
            os.remove(f)
    print(f"branch: {out} archived as {archive}; continuing from step {step}, before the decay", flush=True)
