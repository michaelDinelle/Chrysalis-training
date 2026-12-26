"""Delete one confirmed rental run. All durable decisions stay in results.tsv."""
import fcntl
import os
import re
import shutil
import sys

from series import ROOT, history, write_rows


def remaining(rows, name):
    for row in rows:
        if row["run"] != name:
            yield dict(row, parent="") if row["parent"] == name else row


def identity(path):
    st = path.lstat()
    return f"{st.st_dev}-{st.st_ino}"


def delete_run(root, name, token):
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", name):
        raise ValueError("invalid run name")
    out = root / "runs" / name
    missing = token.startswith("record-")
    if (not shutil.rmtree.avoids_symlink_attacks or out.resolve(strict=not missing) != out
            or out.is_mount() or (root / "logs").is_symlink()):
        raise ValueError("unsafe path")
    (root / "logs").mkdir(exist_ok=True)
    fd = os.open(root if missing else out, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not missing and token != f"{st.st_dev}-{st.st_ino}":
            raise ValueError("stale confirmation")
        # Only a runner polling this exact directory sees cancellation. Wait for
        # the controller or playground to release the global writer lock.
        if not missing:
            fcntl.flock(fd, fcntl.LOCK_EX)
        with (root / "logs/trial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = history(root)
            if missing:
                row = next((r for r in rows if r["run"] == name), None)
                if not row or token != "record-" + str((root / "results.tsv").stat().st_ino) or os.path.lexists(out) or out.resolve() != out:
                    raise ValueError("stale confirmation")
            else:
                if identity(out) != token or out.resolve(strict=True) != out:
                    raise ValueError("run changed")
                if not any(r["run"] == name for r in rows):
                    if not all((out / n).is_file() and not (out / n).is_symlink()
                               for n in ("train.py", "score.py", "chrysalis/recipe.py")):
                        raise ValueError("unknown run")
                # Never traverse a mounted directory or an unexpected link.
                for entry in out.rglob("*"):
                    if entry.is_symlink():
                        if (entry.parent != out or entry.name not in ("data", "tokenizer")
                                or str(entry.readlink()) != "../../" + entry.name):
                            raise ValueError("unexpected link")
                    elif entry.is_dir() and entry.is_mount():
                        raise ValueError("mounted subtree")
            write_rows(root, remaining(rows, name))
            if not missing:
                shutil.rmtree(out)
    finally:
        os.close(fd)


if __name__ == "__main__":
    delete_run(ROOT, *sys.argv[1:])
