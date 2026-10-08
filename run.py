import ast
import json
import os
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
CHAMPION, CHALLENGER, RECORD = os.path.join(RUNS, "champion"), os.path.join(RUNS, "challenger"), "champion.json"
CODE = ("chrysalis", "kernels", "tokenizer", "train.py")
CHECKPOINTS = (1000, 2000, 3000, 4000)
NUMBERS = ("CORE", "MMLU bits per byte", "GSM8K bits per byte", "MATH bits per byte", "HumanEval bits per byte",
           "Long recall+ICL 32K")
HIGHER = ("CORE", "Long recall+ICL 32K")
BOX_FREE_GB, MAC_FREE_GB, RETRIES = 17, 25, 10


def wins(new, old):
    better = lambda k: new["final"][k] > old["final"][k] if k in HIGHER else new["final"][k] < old["final"][k]
    return all(better(k) for k in NUMBERS) and new["wall_clock_min"] < old["wall_clock_min"]


def table(new, old):
    rows = [(k, old["final"][k] if old else None, new["final"][k]) for k in NUMBERS]
    rows.append(("Wall-clock (min)", old["wall_clock_min"] if old else None, new["wall_clock_min"]))
    width = max(len(k) for k, _, _ in rows)
    print(f"{'':{width}}  {'champion':>10}  {'challenger':>10}")
    for k, a, b in rows:
        print(f"{k:{width}}  {'—' if a is None else f'{a:.4f}':>10}  {b:>10.4f}")


class Box:
    def __init__(self):
        self.host, self.port = open(os.path.join(ROOT, ".box")).read().split()
        self.opts = ["-p", self.port, "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]
        self.e = f"ssh {' '.join(self.opts)}"

    def ssh(self, cmd, check=True):
        for _ in range(RETRIES):
            r = subprocess.run(["ssh", *self.opts, self.host, cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode != 255:
                break
            time.sleep(30)
        else:
            raise SystemExit(f"lost the box: {r.stderr.strip()[-300:]}")
        if check and r.returncode:
            raise SystemExit(f"box: `{cmd}` failed: {r.stderr.strip()[-500:]}")
        return r.stdout

    def rsync(self, *args):
        for _ in range(RETRIES):
            if not subprocess.run(["rsync", "-a", "-e", self.e, *args], stdin=subprocess.DEVNULL).returncode:
                return
            time.sleep(30)
        raise SystemExit(f"lost the box: rsync {' '.join(args)} kept failing")


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def preflight(box):
    if box.ssh("nvidia-smi --query-compute-apps=pid --format=csv,noheader").strip():
        raise SystemExit("not starting: something else is using the box's GPU")
    if int(box.ssh("df -BG --output=avail /root | tail -1").strip().rstrip("G")) < BOX_FREE_GB:
        raise SystemExit(f"not starting: the box has less than {BOX_FREE_GB} GB free for checkpoints")
    if free_gb(ROOT) < MAC_FREE_GB:
        raise SystemExit(f"not starting: the Mac has less than {MAC_FREE_GB} GB free for checkpoints")
    if box.ssh("test -d chrysalis/data/train && echo ok", check=False).strip() != "ok":
        raise SystemExit("not starting: the box has no training data; run box.sh first")


def dashboard():
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8686)) == 0:
            return
    bun = shutil.which("bun") or "/opt/homebrew/bin/bun"
    subprocess.Popen([bun, "run", "src/server.ts"], cwd=os.path.join(ROOT, "dashboard"), start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def constants(path):
    found = {}
    for node in ast.parse(open(os.path.join(ROOT, path)).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t, v = node.targets[0], node.value
            for name, x in zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]:
                if isinstance(x, ast.Call) and getattr(x.func, "id", None) == "dict":
                    x = ast.Dict([ast.Constant(k.arg) for k in x.keywords], [k.value for k in x.keywords])
                elif isinstance(x, ast.Call) and getattr(x.func, "id", None) == "Config":
                    x = ast.List(x.args)
                try:
                    found[name.id] = ast.literal_eval(x)
                except (AttributeError, ValueError):
                    pass
    return found


def settings(box):
    m, t, o = constants("chrysalis/model.py"), constants("train.py"), constants("chrysalis/optim.py")
    (d, layers, d_ff), grown_d = m["NARROW"], m["WIDE"][0]
    mix = lambda x: ",".join(f"{k}={v}" for k, v in x.items())
    pools = {}
    for line in box.ssh("cd chrysalis/data/train && find -L . -name '*.bin' ! -name '*.kd.bin' ! -name val.bin -printf '%h %s\\n'").splitlines():
        name, size = line.split()
        pools[name[2:]] = pools.get(name[2:], 0) + int(size) // 2
    return dict(config=dict(d=d, grown_d=grown_d, layers=layers, d_ff=d_ff, vocab=m["VOCAB"], heads=m["HEADS"], head_dim=m["HEAD_DIM"], kv_heads=m["KV_HEADS"],
                            attn_every=m["ATTN_EVERY"], rope_frac=m["ROPE_FRAC"], attn_gate=True, sink=True, gated_norm=True,
                            softcap=m["SOFTCAP"], moe_experts=m["EXPERTS"], moe_topk=m["TOPK"], moe_shared=1, moe_every=2,
                            mome_rows=m["MOME_ROWS"], mome_slots=m["MOME_SLOTS"], residual="dar"),
                args=dict(batch_tokens=t["BATCH"], seq_len=t["SEQ"], lr=o["LR"], warmup=t["WARMUP"], decay_frac=t["DECAY_FRAC"],
                          wd=o["WD"], clip=t["CLIP"], eval_every=t["EVAL_EVERY"], mix=mix(t["MIX"]), decay_mix=mix(t["DECAY_MIX"])),
                pools=pools)


def launch(box):
    for d in CODE:
        src = os.path.join(ROOT, d)
        slash = "/" if os.path.isdir(src) else ""
        box.rsync("--delete", "--exclude", "__pycache__", src + slash, f"{box.host}:chrysalis/{d}{slash}")
    box.ssh("rm -rf /tmp/torchinductor_$(id -un) ~/.triton/cache && cd chrysalis && "
            "(setsid nohup .venv/bin/python train.py > train.out 2>&1 < /dev/null &)")


def log_records():
    path = os.path.join(CHALLENGER, "log.jsonl")
    text = open(path).read() if os.path.exists(path) else ""
    return [json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines() if line.strip()]


def follow(box):
    scorer = scoring = puller = pulling = None
    failed = 0
    path = lambda *p: os.path.join(CHALLENGER, *p)
    while True:
        alive = bool(box.ssh("pgrep -f '[p]ython train.py'", check=False).strip())
        if box.ssh("test -f chrysalis/run/log.jsonl && echo ok", check=False).strip() == "ok":
            box.rsync(f"{box.host}:chrysalis/run/log.jsonl", path("log.jsonl"))
        if puller is not None and puller.poll() is not None:
            remote, local = box.ssh(f"stat -c %s chrysalis/run/{pulling}/model.safetensors", check=False).strip(), \
                path(f".{pulling}", "model.safetensors")
            if puller.returncode or not os.path.exists(local) or os.path.getsize(local) != int(remote or -1):
                failed += 1
                if failed >= RETRIES:
                    raise SystemExit(f"copying {pulling} from the box kept failing")
            else:
                os.replace(path(f".{pulling}"), path(pulling))
                box.ssh(f"rm -rf chrysalis/run/{pulling}")
                failed = 0
            puller = None
        if puller is None:
            ready = [n for n in box.ssh("ls chrysalis/run", check=False).split() if n.startswith("step_") and not os.path.exists(path(n))]
            if ready:
                pulling = ready[0]
                shutil.rmtree(path(f".{pulling}"), ignore_errors=True)
                puller = subprocess.Popen(["rsync", "-a", "-e", box.e, f"{box.host}:chrysalis/run/{pulling}/", path(f".{pulling}") + "/"],
                                          stdin=subprocess.DEVNULL)
        scored = {r["step"] for r in map(json.loads, open(path("scores.jsonl")))} if os.path.exists(path("scores.jsonl")) else set()
        if scorer is not None and scorer.poll() is not None:
            out = open(path("score.out")).read().strip().splitlines()
            if scorer.returncode or not out:
                raise SystemExit(f"scoring step {scoring} failed: {open(path('score.err')).read()[-2000:]}")
            with open(path("scores.jsonl"), "a") as f:
                f.write(out[-1] + "\n")
            os.remove(path("scoring.json"))
            print(f"step {scoring}: {json.loads(out[-1])['bench']}", flush=True)
            scorer = None
            continue
        waiting = [s for s in CHECKPOINTS if s not in scored and os.path.exists(path(f"step_{s:07d}"))]
        if scorer is None and waiting:
            scoring = waiting[0]
            json.dump(dict(step=scoring, started=time.time()), open(path("scoring.json"), "w"))
            scorer = subprocess.Popen([sys.executable, "score.py", path(f"step_{scoring:07d}")], cwd=ROOT,
                                      stdout=open(path("score.out"), "w"), stderr=open(path("score.err"), "w"))
        records = log_records()
        done = any(r.get("event") == "done" for r in records)
        if done and scorer is None and scored >= set(CHECKPOINTS):
            start = next(r["time"] for r in records if r.get("event") == "start")
            end = next(r["time"] for r in records if r.get("event") == "done")
            scores = {r["step"]: r["bench"] for r in map(json.loads, open(path("scores.jsonl")))}
            return dict(wall_clock_min=round((end - start) / 60, 2),
                        scores={str(s): scores[s] for s in CHECKPOINTS}, final={k: scores[CHECKPOINTS[-1]][k] for k in NUMBERS})
        if done and puller is None and scorer is None and not waiting:
            raise SystemExit(f"the run ended without checkpoints at steps {sorted(set(CHECKPOINTS) - scored)}")
        if not done and not alive:
            raise SystemExit("training stopped before the end:\n" + box.ssh("tail -20 chrysalis/train.out", check=False))
        time.sleep(30)


def verdict(record):
    path = os.path.join(ROOT, RECORD)
    old = json.load(open(path)) if os.path.exists(path) else None
    table(record, old)
    if old is not None and not wins(record, old):
        shutil.rmtree(CHALLENGER)
        print(f"\nThe challenger lost and its files are gone. Bring back the champion's code with:\n"
              f"git restore {' '.join(CODE)} && git clean -fd {' '.join(CODE)}")
        return
    json.dump(record, open(path, "w"), indent=1)
    shutil.rmtree(CHAMPION, ignore_errors=True)
    os.replace(CHALLENGER, CHAMPION)
    print("\nThe challenger is the champion now. Commit its code with champion.json.")


if __name__ == "__main__":
    box, resumed = Box(), os.path.exists(CHALLENGER)
    if not resumed:
        preflight(box)
        launch(box)
        os.makedirs(CHALLENGER)
        json.dump(settings(box), open(os.path.join(CHALLENGER, "settings.json"), "w"), indent=1)
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    dashboard()
    print(f"{'following' if resumed else 'launched'} the challenger; dashboard at http://localhost:8686", flush=True)
    verdict(follow(box))
