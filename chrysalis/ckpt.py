"""Checkpoints: safetensors + a JSON manifest, staged to pinned CPU memory and written by a background thread,
atomically, keeping the last `keep`. A resumed run restores weights, optimizer moments, the data-loader position and
the RNG states, so it continues exactly where it stopped (tests/test_resume.py).

  OUT/ckpt/step_0001234/model.safetensors   weights and buffers (fp32 masters, names without torch.compile prefixes)
                       /optim.safetensors   Muon momenta, AdamW moments and steps, RNG states
                       /ema.safetensors     decay-phase EMA weights, when enabled
                       /meta.json           step, tokens seen, loader state, config, args, git commit
  OUT/ckpt/LATEST                           name of the newest complete checkpoint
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
    for p, st in muon.state.items():
        out[f"muon.{names[id(p)]}.m"] = st["m"]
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
        self.pinned = {}  # reused pinned staging buffers, keyed by tensor name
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

    def save(self, step, model, muon, adamw, meta, ema=None, blocking=False, pin=None):
        """Stage everything to CPU now (the GPU pauses for ~a PCIe copy), then write in the background. pin: write it
        as ckpt/<pin> instead, a side copy that is neither LATEST nor ever rotated out."""
        self.wait()  # one write in flight; its staging buffers are about to be reused
        files = {"model": self._stage("model.", {_plain(k): v for k, v in model.state_dict().items()}),
                 "optim": self._stage("optim.", _optim_tensors(model, muon, adamw))}
        if ema is not None:
            files["ema"] = self._stage("ema.", {_plain(k): v for k, v in ema.state_dict().items()})
        torch.cuda.synchronize()
        meta = dict(meta, step=step, saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git=git_commit())
        name = pin or f"step_{step:07d}"

        def write():
            tmp = os.path.join(self.root, f".{name}.tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            for fname, tensors in files.items():
                save_file(tensors, os.path.join(tmp, f"{fname}.safetensors"), metadata={"step": str(step)})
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
            done = sorted(d for d in os.listdir(self.root) if d.startswith("step_"))
            for old in done[: max(0, len(done) - self.keep)]:
                shutil.rmtree(os.path.join(self.root, old), ignore_errors=True)

        if blocking:
            write()
        else:
            self.thread = threading.Thread(target=write)
            self.thread.start()

    def load(self, path, model, muon, adamw, ema=None):
        """Restore into an uncompiled model and freshly built optimizers; returns meta.json. A checkpoint without
        optim.safetensors (a scored copy keeps only the weights and meta.json) leaves the optimizers' moments at zero
        and marks meta["fresh_optimizer"]."""
        model.load_state_dict(load_file(os.path.join(path, "model.safetensors"), device="cuda"))
        if ema is not None and os.path.exists(os.path.join(path, "ema.safetensors")):
            ema.load_state_dict(load_file(os.path.join(path, "ema.safetensors"), device="cuda"))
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
                muon.state[p]["m"] = v
            else:
                adamw.state[p][field] = v
        torch.set_rng_state(opt["rng.cpu"].cpu())
        torch.cuda.set_rng_state(opt["rng.cuda"].cpu())
        return meta
