"""Live training dashboard for Chrysalis runs, laid out like Xiaomi's public MiMo-V2.6 RL dashboard: a notices log,
one card per run, metric charts, the data mix, a live feed and benchmark results. Standard library only; it runs on
the GPU box next to the trainer and only reads files, so it never slows or touches a run.

  python monitor/server.py                               # on the box: http://127.0.0.1:8686
  ssh -p PORT -N -L 8686:127.0.0.1:8686 root@HOST        # on the Mac, then open http://localhost:8686

Sources: runs/<name>/log.jsonl (the trainer's records), runs/<name>/notices.jsonl (hand-written notices, one JSON
object per line: {"time": unix seconds, "text": "..."}), CORE logs (runs/<name>-core.log or runs/<name>/core.log),
and nvidia-smi, sampled every 10 s into runs/telemetry.jsonl.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_QUERY = ("power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu,utilization.gpu,memory.used,memory.total,"
             "clocks_event_reasons.sw_power_cap,name")


class Telemetry(threading.Thread):
    """nvidia-smi every `period` seconds: kept in memory (last 2 days) and appended to runs/telemetry.jsonl."""

    def __init__(self, path, period=10):
        super().__init__(daemon=True)
        self.path, self.period, self.samples, self.gpu = path, period, [], "?"
        try:
            for line in open(path):
                self.samples.append(json.loads(line))
        except FileNotFoundError:
            pass

    def run(self):
        while True:
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
                f = [x.strip() for x in out.split(",")]
                num = lambda x: float(x) if re.fullmatch(r"[0-9.]+", x) else None
                s = dict(time=time.time(), power=num(f[0]), power_limit=num(f[1]), sm_clock=num(f[2]),
                         sm_clock_max=num(f[3]), temp=num(f[4]), util=num(f[5]), mem_used=num(f[6]),
                         mem_total=num(f[7]), power_capped=f[8] == "Active")
                self.gpu = f[9]
                self.samples.append(s)
                self.samples = self.samples[-17280:]
                with open(self.path, "a") as fh:
                    fh.write(json.dumps(s) + "\n")
            except Exception:  # a failed sample is skipped; the dashboard shows the gap
                pass
            time.sleep(self.period)


def alive_runs(root):
    """Runs (paths relative to `root`) that a live train.py is writing (its --out), from /proc."""
    out = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            args = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            continue
        if any(a.endswith(b"train.py") for a in args) and b"--out" in args:
            i = args.index(b"--out")
            if i + 1 < len(args):
                out.add(os.path.relpath(os.path.normpath(os.path.join(cwd, args[i + 1].decode())), root))
    return out


class Run:
    """One run directory: parsed records with timestamps. Records written before the trainer logged `time` get one
    reconstructed backwards from the log's modification time and each window's tokens / tok_s."""

    def __init__(self, root, name):
        self.root, self.name, self.dir = root, name, os.path.join(root, name)
        self.records, self.offset, self.stamped = [], 0, {}

    def refresh(self):
        path = os.path.join(self.dir, "log.jsonl")
        with open(path) as fh:
            fh.seek(self.offset)
            data = fh.read()
        complete = data[: data.rfind("\n") + 1]
        self.offset += len(complete.encode())
        initial, now = not self.records, time.time()
        for line in complete.splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "time" not in r and not initial:  # arrived while we watch: stamp it now
                self.stamped[len(self.records)] = now
            self.records.append(r)
        if initial and self.records:  # written before we started watching: reconstruct
            self._backfill(os.path.getmtime(path))

    def _backfill(self, t_end):
        t = t_end
        for i in range(len(self.records) - 1, -1, -1):
            r = self.records[i]
            if "time" in r or i in self.stamped:
                t = r.get("time", self.stamped.get(i))
                continue
            self.stamped[i] = t
            prev = next((p for p in reversed(self.records[:i]) if "tokens_seen" in p and "tok_s" in p), None)
            if "tok_s" in r and r.get("tok_s") and prev is not None:
                t -= max(0.0, r["tokens_seen"] - prev["tokens_seen"]) / r["tok_s"]

    def t(self, i):
        return self.records[i].get("time", self.stamped.get(i))

    def summary(self, alive, price):
        recs = self.records
        head = next((r for r in recs if r.get("event") in ("start", "resume")), {})
        train = [(i, r) for i, r in enumerate(recs) if "loss" in r and "tok_s" in r]
        vals = [(i, r) for i, r in enumerate(recs) if "val" in r]
        events = [(i, r) for i, r in enumerate(recs) if "event" in r]
        done = any(r.get("event") == "done" for r in recs)
        last_t = max((self.t(i) or 0 for i in range(len(recs))), default=0)
        running = self.name in alive and not done
        status = "done" if done else "running" if running and time.time() - last_t < 600 else \
            "stalled" if running else "stopped"
        first_t = self.t(0) if recs else None
        tps = [r["tok_s"] for _, r in train[-12:] if r.get("step", 0) > 0]
        tok_s = statistics.median(tps) if tps else 0
        step = train[-1][1]["step"] + 1 if train else 0
        steps = head.get("steps") or 0
        tokens = train[-1][1]["tokens_seen"] if train else 0
        target = head.get("tokens") or 0
        eta = (target - tokens) / tok_s if running and tok_s and target > tokens else None
        busy = sum(max(0.0, (self.t(b) or 0) - (self.t(a) or 0))
                   for (a, _), (b, _) in zip(train, train[1:])
                   if self.t(a) and self.t(b) and (self.t(b) - self.t(a)) < 3600)
        return dict(
            name=self.name, status=status, arch=head.get("arch"), rung=head.get("rung"), step=step, steps=steps,
            tokens=tokens, target=target, tok_s=tok_s, eta=eta, started=first_t, last=last_t,
            elapsed=(last_t - first_t) if first_t else 0, gpu_hours=busy / 3600, cost=busy / 3600 * price,
            loss=train[-1][1]["loss"] if train else None, loss0=train[0][1]["loss"] if train else None,
            val=vals[-1][1]["val"]["mean"] if vals else None, val0=vals[0][1]["val"]["mean"] if vals else None,
            mfu=train[-1][1].get("mfu") if train else None, mem=train[-1][1].get("mem_gb") if train else None,
            moe=train[-1][1].get("moe_max_load") if train else None, skipped=train[-1][1].get("skipped", 0) if train else 0,
            batch=(head.get("args") or {}).get("batch_tokens"), seq=(head.get("args") or {}).get("seq_len"),
            params=head.get("params"), active=head.get("active_non_embed"), n_events=len(events),
            benchmarks=self.benchmarks())

    def benchmarks(self):
        out = {}
        for p in (os.path.join(self.root, self.name + "-core.log"), os.path.join(self.dir, "core.log")):
            try:
                text = open(p).read()
            except FileNotFoundError:
                continue
            for key, label in (("CORE", "CORE"), ("ANSWER_LOSS", "answer loss")):
                m = re.search(rf"^{key} ([-0-9.]+)", text, re.M)
                if m:
                    out[label] = float(m.group(1))
        return out

    def series(self):
        tr, va = [], []
        for i, r in enumerate(self.records):
            if "loss" in r and "tok_s" in r:
                tr.append(dict(step=r["step"], t=self.t(i), loss=r["loss"], lr=r.get("lr"), gnorm=r.get("gnorm"),
                               tok_s=r.get("tok_s"), mfu=r.get("mfu"), mem=r.get("mem_gb"),
                               moe=r.get("moe_max_load"), tokens=r.get("tokens_seen"), skipped=r.get("skipped")))
            elif "val" in r:
                va.append(dict(step=r["step"], t=self.t(i), **r["val"]))
        return tr, va

    def notices(self, price):
        """Events and automatic alerts from the log, plus hand-written notices; newest first."""
        out = []
        for i, r in enumerate(self.records):
            e, t = r.get("event"), self.t(i)
            if e == "start":
                out.append((t, "info", f"run started: {r.get('arch')} {r.get('config', {}).get('d')}x"
                                       f"{r.get('config', {}).get('layers')}, {r.get('steps')} steps, "
                                       f"{(r.get('tokens') or 0) / 1e9:.2f}B tokens"))
            elif e == "resume":
                out.append((t, "warn", f"run resumed from checkpoint at step {r.get('step')}"))
            elif e == "decay_mix":
                out.append((t, "info", f"step {r.get('step')}: learning-rate decay began; data mix switched to the "
                                       f"decay mix"))
            elif e == "skip":
                out.append((t, "alert", f"step {r.get('step')}: update skipped ({r.get('reason')})"))
            elif e == "preempted":
                out.append((t, "warn", f"step {r.get('step')}: stopped by signal {r.get('signal')}, checkpoint saved"))
            elif e == "done":
                out.append((t, "info", f"run finished at step {r.get('step')}, "
                                       f"{(r.get('tokens_seen') or 0) / 1e9:.2f}B tokens"))
        tr, _ = self.series()
        for k in range(20, len(tr)):  # loss spikes: > median + 6 MAD of the previous 20 windows
            window = [x["loss"] for x in tr[k - 20:k]]
            med = statistics.median(window)
            mad = statistics.median(abs(x - med) for x in window) or 1e-3
            if tr[k]["loss"] > med + 6 * mad and tr[k]["loss"] > med * 1.05:
                out.append((tr[k]["t"], "alert", f"step {tr[k]['step']}: loss spike {tr[k]['loss']:.3f} "
                                                 f"(recent median {med:.3f})"))
        for k in range(13, len(tr)):  # two windows in a row below 80% of the median before them (one slow
            # window follows every evaluation and checkpoint, which the trainer's timing includes)
            med = statistics.median(x["tok_s"] for x in tr[k - 13:k - 1] if x["tok_s"])
            if all(x["tok_s"] and x["tok_s"] < 0.8 * med for x in tr[k - 1:k + 1]) and tr[k]["step"] > 20:
                out.append((tr[k]["t"], "warn", f"step {tr[k]['step']}: throughput {tr[k]['tok_s'] / 1e3:.0f}k tok/s, "
                                                f"{100 * tr[k]['tok_s'] / med:.0f}% of the recent median"))
        try:
            for line in open(os.path.join(self.dir, "notices.jsonl")):
                n = json.loads(line)
                out.append((n["time"], n.get("level", "note"), n["text"]))
        except FileNotFoundError:
            pass
        return sorted(((t or 0, lvl, txt) for t, lvl, txt in out), reverse=True)

    def about(self):
        head = next((r for r in self.records if r.get("event") in ("start", "resume")), {})
        return dict(config=head.get("config"), args=head.get("args"), flops_per_token=head.get("flops_per_token"),
                    accum=head.get("accum"))

    def feed(self, n=60):
        out = []
        for i in range(max(0, len(self.records) - n), len(self.records)):
            r = self.records[i]
            if "val" in r:
                txt = f"step {r['step']} · validation {r['val']['mean']:.4f} · " + \
                      " ".join(f"{k} {v:.3f}" for k, v in r["val"].items() if k != "mean")
            elif "loss" in r:
                txt = (f"step {r['step']} · loss {r['loss']:.4f} · lr {r.get('lr', 0):.2e} · grad norm "
                       f"{r.get('gnorm', 0):.3f} · {r.get('tok_s', 0) / 1e3:.1f}k tok/s · MFU {r.get('mfu', 0):.3f} · "
                       f"MoE max load {r.get('moe_max_load', 0):.2f}")
            else:
                txt = " · ".join(f"{k} {v}" for k, v in r.items() if k not in ("config", "args"))
            out.append(dict(t=self.t(i), text=txt))
        return out[::-1]


class Board:
    def __init__(self, root, price):
        self.root, self.price, self.runs, self.lock = root, price, {}, threading.Lock()
        self.tel = Telemetry(os.path.join(root, "telemetry.jsonl"))
        self.tel.start()
        self.mix = {}

    def scan(self):
        """runs/<name>/log.jsonl and one level of grouping: runs/<group>/<name>/log.jsonl."""
        names = []
        for name in sorted(os.listdir(self.root)):
            if os.path.isfile(os.path.join(self.root, name, "log.jsonl")):
                names.append(name)
            elif os.path.isdir(os.path.join(self.root, name)):
                names += [f"{name}/{sub}" for sub in sorted(os.listdir(os.path.join(self.root, name)))
                          if os.path.isfile(os.path.join(self.root, name, sub, "log.jsonl"))]
        for name in names:
            run = self.runs.setdefault(name, Run(self.root, name))
            try:
                run.refresh()
            except OSError:
                pass
        return self.runs

    def state(self, selected):
        with self.lock:
            return self._state(selected)

    def _state(self, selected):
        runs = self.scan()
        alive = alive_runs(self.root)
        summaries = [r.summary(alive, self.price) for r in runs.values() if r.records]
        summaries.sort(key=lambda s: (s["status"] not in ("running", "stalled"), -(s["last"] or 0)))
        sel = runs.get(selected) or (runs.get(summaries[0]["name"]) if summaries else None)
        t_lo = sel.t(0) if sel and sel.records else time.time() - 3600
        tel = [s for s in self.tel.samples if s["time"] >= (t_lo or 0) - 60]
        stride = max(1, len(tel) // 1500)
        out = dict(now=time.time(), gpu=self.tel.gpu, price=self.price, runs=summaries,
                   total_cost=sum(s["cost"] for s in summaries), telemetry=tel[::stride][-1500:])
        if sel:
            tr, va = sel.series()
            out.update(selected=sel.name, train=tr, val=va, notices=sel.notices(self.price)[:80], feed=sel.feed(),
                       about=sel.about(), data=self.data_table(sel))
        return out

    def data_table(self, run):
        """Per-source mix (stable and decay phases), pool size, tokens drawn so far and latest validation loss."""
        head = next((r for r in run.records if r.get("event") in ("start", "resume")), {})
        a = head.get("args") or {}
        parse = lambda m: {k: float(v) for k, v in (kv.split("=") for kv in (m or "").split(",") if kv)}
        mix, decay = parse(a.get("mix")), parse(a.get("decay_mix")) or parse(a.get("mix"))
        steps, frac, batch = head.get("steps") or 0, a.get("decay_frac", 0.25), a.get("batch_tokens") or 0
        decay_start = int(steps * (1 - frac))
        tr, va = run.series()
        step = tr[-1]["step"] + 1 if tr else 0
        stable_tok, decay_tok = min(step, decay_start) * batch, max(0, step - decay_start) * batch
        norm = lambda m: {k: v / sum(m.values()) for k, v in m.items()} if m else {}
        mix, decay = norm(mix), norm(decay)
        data_root = a.get("data", "/root/data")
        rows = []
        for src in dict.fromkeys([*mix, *decay]):
            pool = None
            try:
                pool = json.load(open(os.path.join(data_root, "tokens", src, "meta.json")))["train"]
            except (OSError, KeyError, ValueError):
                pass
            drawn = mix.get(src, 0) * stable_tok + decay.get(src, 0) * decay_tok
            rows.append(dict(source=src, stable=mix.get(src, 0), decay=decay.get(src, 0), pool=pool, drawn=drawn,
                             epochs=drawn / pool if pool else None, val=va[-1].get(src) if va else None))
        return dict(rows=rows, decay_start=decay_start, step=step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(os.path.dirname(HERE), "runs"))
    ap.add_argument("--port", type=int, default=8686)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1: reachable only through an SSH tunnel")
    ap.add_argument("--price", type=float, default=0.885, help="GPU $/hour, for the cost figures")
    args = ap.parse_args()
    board = Board(args.runs, args.price)
    page = lambda: open(os.path.join(HERE, "index.html"), "rb").read()  # re-read per request: edits show on reload

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/state":
                body = json.dumps(board.state(parse_qs(url.query).get("run", [None])[0])).encode()
                ctype = "application/json"
            elif url.path in ("/", "/index.html"):
                body, ctype = page(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"dashboard on http://{args.host}:{args.port} (runs: {args.runs})", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
