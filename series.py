"""The ledger is the only durable experiment index. No GPU imports."""

import csv
import fcntl
import re
from datetime import datetime, timezone
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLUMNS = {
    "core": "CORE",
    "mmlu_bpb": "MMLU bits per byte", "gsm8k_bpb": "GSM8K bits per byte",
    "math_bpb": "MATH bits per byte", "humaneval_bpb": "HumanEval bits per byte",
}
METRICS = tuple(COLUMNS.values())
FIELDS = ["run", "parent", "status", "val_bpb", *COLUMNS,
          "diag_state", "steps", "tokens", "seconds", "wall_s", "diag_s", "positions_s",
          "flops", "usd_h", "cad", "diag_cad", "gpu", "source", "checkpoint", "geometry", "description"]
SOURCES = ("model.py", "optim.py")
PRIMARY = "Validation bits per byte"


def improves(value, best):
    return best is None or value < float(best["val_bpb"])


def _ledger(root):
    """Read the external comparison separately so it can never enter the revision chain."""
    file = root / "results.tsv"
    if not file.exists():
        return [], None
    with file.open() as f:
        reader = csv.DictReader(f, quoting=csv.QUOTE_NONE, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError("invalid results header")
        rows = list(reader)
    ref = rows.pop(0) if rows and rows[0]["status"] == "reference" else None
    if ref is not None:
        if (None in ref or None in ref.values() or ref["run"] != "nanochat-d6"
                or ref["parent"] or ref["checkpoint"] or not ref["gpu"]
                or ref["diag_state"] != "complete" or not complete(diagnostics(ref))
                or int(ref["steps"]) <= 0 or int(ref["tokens"]) <= 0
                or not all(0 < float(ref[k]) < math.inf for k in ("val_bpb", "seconds", "diag_s"))):
            raise ValueError("invalid external reference")
    best = None
    seen = set()
    for r in rows:
        name = r["run"]
        if (None in r or None in r.values() or name in seen
                or not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", name)):
            raise ValueError("malformed attempt")
        seen.add(name)
        if r["source"] and r["source"] != f"runs/{name}/chrysalis":
            raise ValueError("invalid source path")
        if r["checkpoint"] and r["checkpoint"] != f"runs/{name}/final":
            raise ValueError("invalid checkpoint path")
        if r["parent"] and (not best or r["parent"] != best["run"]):
            raise ValueError("invalid parent")
        if r["status"] == "failed":
            if r["val_bpb"] or r["checkpoint"] or any(r[k] for k in COLUMNS):
                raise ValueError("failed attempt has scores")
            continue
        val = float(r["val_bpb"])
        if not math.isfinite(val) or val <= 0 or r["status"] not in ("keep", "discard"):
            raise ValueError("invalid result")
        # A blank parent can mean the original comparison was removed.
        # A discard never acquires a checkpoint or becomes a winner retroactively.
        if r["status"] == "keep":
            if not improves(val, best) or not r["checkpoint"]:
                raise ValueError("invalid winner")
            best = r
        elif r["parent"] and improves(val, best):
            raise ValueError("invalid discard")
        if r["diag_state"] not in ("pending", "incomplete", "complete"):
            raise ValueError("invalid evaluation state")
        if r["diag_state"] == "complete" and not complete(diagnostics(r)):
            raise ValueError("incomplete measurements")
    return rows, ref


def history(root=ROOT):
    return _ledger(root)[0]


def winner(rows):
    return next((r for r in reversed(rows) if r["status"] == "keep"), None)


def champion(root=ROOT):
    return winner(history(root))


def current(root=ROOT):
    best = champion(root)
    if not best:
        return None
    out = root / "runs" / best["run"]
    if out.resolve() != out or not best["source"]:
        raise ValueError("unsafe or missing champion source")
    for path in [*(out / "chrysalis" / n for n in SOURCES), out / "final/model.safetensors",
                 out / "final/meta.json"]:
        if path.resolve() != path or not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(str(path))
    meta = json.loads((out / "final/meta.json").read_text())
    if meta["step"] != int(best["steps"]) or meta["tokens_seen"] != int(best["tokens"]):
        raise ValueError("accepted checkpoint mismatch")
    return best


def complete(bench):
    return (isinstance(bench, dict) and set(bench) == set(METRICS)
            and all(type(v) in (float, int) and math.isfinite(v) for v in bench.values()))


def diagnostics(row):
    return {label: float(row[field]) for field, label in COLUMNS.items() if row[field] != ""}


def stage_recipe(root, stage, before, after):
    """A win or a deletion can change which recipe belongs in Git."""
    if not before or not after or before["run"] == after["run"]:
        return []
    old, new = (root / row["source"] for row in (before, after))
    # A history-only checkout can delete a record without downloaded artifacts.
    if not (root / "chrysalis").is_dir() or not old.is_dir() or not new.is_dir():
        return []
    targets = [Path("chrysalis") / name for name in SOURCES]
    (stage / "chrysalis").mkdir()
    for target in targets:
        name = target.name
        for path in (old / name, new / name, root / target):
            if path.resolve() != path or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"invalid recipe file {path}")
        if (root / target).read_bytes() != (old / name).read_bytes():
            raise ValueError(f"preserve edits to {target} before changing champion")
        (stage / target).write_bytes((new / name).read_bytes())
    return targets


def write_rows(root, rows, *, reference=None):
    """Build the graph and accepted recipe from the new table under the trial lock."""
    from progress import render

    current_rows, saved = _ledger(root)
    before = winner(current_rows)
    ref = reference if reference is not None else saved
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with (stage / "results.tsv").open("w") as f:
            writer = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n",
                                    quoting=csv.QUOTE_NONE, quotechar=None)
            writer.writeheader()
            if ref:
                writer.writerow(ref)
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        render(stage)
        after = champion(stage)
        files = stage_recipe(root, stage, before, after)
        for file in [*files, "progress.svg", "results.tsv"]:
            if (root / file).is_file():
                (stage / file).chmod((root / file).stat().st_mode & 0o777)
            os.replace(stage / file, root / file)


def append(root, row):
    rows = history(root)
    if any(r["run"] == row["run"] for r in rows):
        raise ValueError("duplicate attempt")
    write_rows(root, [*rows, row])


def add_report(root, name, bench, elapsed, rate):
    rows = history(root)
    row = next(r for r in rows if r["run"] == name)
    if not row["val_bpb"] or row["diag_state"] == "complete":
        raise ValueError("no missing diagnostics for this attempt")
    if bench is not None and not complete(bench):
        raise ValueError("invalid diagnostic set")
    row.update(diag_state="complete" if bench else "incomplete",
               diag_s=round(float(row.get("diag_s") or 0) + elapsed, 3),
               diag_cad=round(float(row.get("diag_cad") or 0) + elapsed * rate * 1.4339 / 3600, 6),
               **{field: bench[label] if bench else "" for field,label in COLUMNS.items()})
    if bench and row["status"] == "discard":
        row["checkpoint"] = ""
    write_rows(root, rows)


def snapshot(root=ROOT):
    """One projection of the ledger for every results consumer. No filesystem discovery."""
    rows, ref = _ledger(root)
    best = winner(rows)
    visible, points = [], []
    for number, row in enumerate(rows, 1):
        bench = {}
        if row["val_bpb"]:
            bench = {**diagnostics(row), PRIMARY: float(row["val_bpb"])}
            points.append(dict(experiment=number, bpb=bench[PRIMARY]))
        started = datetime.strptime(row["run"][:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        visible.append(dict(run=row["run"], experiment=number, status=row["status"],
                            state="done" if bench else "stopped", bench=bench, geometry=row["geometry"],
                            diag_state=row["diag_state"], started=started.timestamp(),
                            finished=started.timestamp() + float(row["wall_s"] or 0),
                            steps=int(row["steps"] or 0), tokens=int(row["tokens"] or 0),
                            gpu=row["gpu"], train_s=float(row["seconds"] or 0),
                            seconds=float(row["wall_s"] or 0) + float(row["diag_s"] or 0),
                            recordKey="record-" + str((root / "results.tsv").stat().st_ino)))
    reference = None
    if ref and points:
        seconds = float(ref["seconds"])
        matched = all(r["gpu"] == ref["gpu"] and int(r["train_s"]) == int(seconds)
                      for r in visible if r["bench"])
        reference = dict(label="nanochat d6", gpu=ref["gpu"], train_s=seconds,
                         steps=int(ref["steps"]), tokens=int(ref["tokens"]),
                         bench={**diagnostics(ref), PRIMARY: float(ref["val_bpb"])} if matched else {})
    return dict(champion=best["run"] if best else None, rows=visible, history=points,
                attempts=len(rows), reference=reference)


def live_run(root=ROOT):
    # A controller holds a POSIX record lock only during this trial. Even after
    # an abrupt exit a stale directory or lock file cannot create a live run.
    try:
        with (root / "logs/trial.lock").open() as f:
            try:
                fcntl.lockf(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                name = f.read().strip()
                if re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", name):
                    return name
    except FileNotFoundError:
        pass
    return None


def checkpoints(root=ROOT):
    try:
        best = current(root)
    except FileNotFoundError:
        return {}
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
            core=diagnostics(best).get("CORE"),
        )
    }


if __name__ == "__main__":
    print(json.dumps(dict(snapshot(), live=live_run())))
