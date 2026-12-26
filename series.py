"""The ledger is the only durable experiment index. No GPU imports."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = "run parent status val_bpb steps tokens seconds wall_s positions_s flops usd_h cad gpu data protocol code checkpoint weights description".split()
SOURCES = ("model.py", "optim.py")


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def recipe(path):
    return digest([path / n for n in SOURCES])


def history(root=ROOT):
    file = root / "results.tsv"
    if not file.exists():
        return []
    with file.open() as f:
        reader = csv.DictReader(f, quoting=csv.QUOTE_NONE, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError("invalid results header")
        rows = list(reader)
    best = None
    seen = set()
    for r in rows:
        if (
            None in r
            or None in r.values()
            or r["run"] in seen
            or not r["run"]
            or Path(r["run"]).name != r["run"]
        ):
            raise ValueError("malformed attempt")
        seen.add(r["run"])
        if r["status"] not in ("keep", "discard"):
            if r["status"] != "failed" or r["val_bpb"] or r["checkpoint"]:
                raise ValueError("invalid failed attempt")
            continue
        if not best and r["parent"] or (r["status"] == "keep") != bool(r["checkpoint"] and r["weights"]):
            raise ValueError("invalid lineage or checkpoint")
        val = float(r["val_bpb"])
        if not math.isfinite(val) or val <= 0:
            raise ValueError("invalid BPB")
        if best and (r["parent"] != best["run"] or any(r[k] != best[k] for k in ("data", "gpu", "protocol"))):
            raise ValueError("mixed experiment series")
        win = best is None or val < float(best["val_bpb"])
        if win != (r["status"] == "keep"):
            raise ValueError("invalid decision")
        if win:
            best = r
    return rows


def champion(root=ROOT):
    return next((r for r in reversed(history(root)) if r["status"] == "keep"), None)


def current(root=ROOT):
    best = champion(root)
    if not best:
        return None
    path = root / "runs" / best["run"]
    if (
        best["checkpoint"] != str(Path("runs") / best["run"] / "final")
        or recipe(path / "chrysalis") != best["code"]
    ):
        raise ValueError("accepted recipe mismatch")
    final = path / "final"
    meta = json.loads((final / "meta.json").read_text())
    if (
        meta["step"] != int(best["steps"])
        or meta["tokens_seen"] != int(best["tokens"])
        or not (final / "model.safetensors").is_file()
    ):
        raise ValueError("accepted checkpoint mismatch")
    return best


def append(root, row):
    with (root / "results.tsv").open("a") as f:
        writer = csv.DictWriter(
            f, FIELDS, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None
        )
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def checkpoints(root=ROOT):
    best = current(root)
    if not best:
        return {}
    path = root / best["checkpoint"]
    key = best["run"] + "/final"
    return {
        key: dict(
            id=key,
            object="model",
            owned_by="chrysalis",
            path=str(path),
            created=int((path / "model.safetensors").stat().st_mtime),
            title="Chrysalis · champion",
            step=int(best["steps"]),
            tokens=int(best["tokens"]),
            core=None,
        )
    }


if __name__ == "__main__":
    print(json.dumps(history()))
