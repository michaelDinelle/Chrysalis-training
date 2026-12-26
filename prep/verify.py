"""Local preflight. Validate the expected layout and packed row sizes."""
from pathlib import Path

FROZEN = ("train.py", "budget.py", "score.py", "chrysalis/__init__.py", "chrysalis/data.py", "chrysalis/tok.py")


def nonempty(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, linked or empty file: {path}")


def inputs(root, train=None):
    train = train or root / "data/train"
    for name in ("tokenizer.json", "mome_rows.npy", "scaffold.npz"):
        nonempty(root / "tokenizer" / name)
    bundle = root / "data/eval_bundle"
    for name in ("core.yaml", "eval_meta_data.csv"):
        nonempty(bundle / name)
    tasks = [line.split(":", 1)[1].strip() for line in (bundle / "core.yaml").read_text().splitlines()
             if line.strip().startswith("dataset_uri:")]
    if len(tasks) != 22:
        raise ValueError("Expected 22 CORE tasks")
    for task in tasks + ["world_knowledge/mmlu.jsonl", "symbolic_problem_solving/gsm8k.jsonl",
                         "symbolic_problem_solving/math.jsonl", "programming/human_eval.jsonl"]:
        nonempty(bundle / "eval_data" / task)
    if train.is_symlink() or not train.is_dir() or len(list(train.iterdir())) != 20:
        raise ValueError("Expected 20 source pools")
    for folder in train.iterdir():
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Unexpected pool: {folder}")
        nonempty(folder / "val.bin")
        for path in folder.iterdir():
            nonempty(path)
            width = 2049 * 2 * (8 if path.name == "bag.bin" else 1)
            if path.stat().st_size % width or path.name == "val.bin" and path.stat().st_size != 32 * width:
                raise ValueError(f"Incorrect row size: {path}")
    if len(list(train.glob("*/*.bin"))) != 92:
        raise ValueError("Expected 92 prepared files")


if __name__ == "__main__":
    inputs(Path.cwd())
    print("Prepared inputs available")
