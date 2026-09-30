"""Inference server for Chrysalis checkpoints: OpenAI-style /v1/completions (streamed as server-sent events when
"stream" is true) and /v1/models, over every checkpoint in a folder. One worker thread owns the GPU and advances each
active request by one token in turn, so a side-by-side comparison streams both at once. Python's standard library
only; the playground (playground/) is its web front end.

  python serve.py [--checkpoints checkpoints] [--port 8687]      # checkpoints/<run>/step_N/{meta.json, model.safetensors}

Requests take OpenAI's completion fields (model, prompt, max_tokens, temperature, top_p, stop, seed, stream,
logprobs) plus top_k. Each streamed token carries its logprob and, with logprobs = n, the n most likely alternatives.
"""
import argparse
import glob
import json
import math
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chrysalis.generate import Sampling, device, generate, load, tokenizer, warm


ARCH = {"chrysalis": "Chrysalis", "plain": "Standard transformer", "custom": "Custom model"}


def title(path, meta):
    """A run's plain name from its weights file's header: "Chrysalis 635M (95M active)" (as the dashboard names it)."""
    with open(os.path.join(path, "model.safetensors"), "rb") as f:
        head = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    c = meta["config"]
    share = c["moe_topk"] / c["moe_experts"] if c.get("moe_experts") else 1
    total = active = 0
    for name, t in head.items():
        if name == "__metadata__" or name.endswith((".bias", ".load")) and "mlp." in name:  # routing buffers
            continue
        n = math.prod(t["shape"])
        total += n
        if name.startswith("blocks") and "engram.table" not in name:  # active non-embedding, as train.py counts it
            active += n * (share if name.endswith(("w_gu", "w_down")) else 1)
    size = lambda n: f"{n / 1e9:.1f}B" if n >= 1e9 else f"{round(n / 1e6)}M"  # noqa: E731
    name = ARCH.get(meta.get("args", {}).get("arch"), "Model")
    return f"{name} {size(total)} ({size(active)} active)" if share < 1 else f"{name} {size(total)}"


def checkpoints(root):
    """{id: info} for root/<run>/step_N, with each checkpoint's CORE from root/<run>/evals.jsonl when scored."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "step_*", "meta.json"))):
        d = os.path.dirname(path)
        run, name = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        meta = json.load(open(path))
        core = {}
        evals = os.path.join(root, run, "evals.jsonl")
        if os.path.exists(evals):
            for line in open(evals):
                r = json.loads(line)
                if r["bench"].get("CORE") is not None:
                    core[r["step"]] = r["bench"]["CORE"]
        out[f"{run}/{name}"] = dict(id=f"{run}/{name}", object="model", owned_by="chrysalis", path=d,
                                    title=title(d, meta), step=meta["step"], tokens=meta["tokens_seen"],
                                    core=core.get(meta["step"]))
    return out


class Worker(threading.Thread):
    """Owns the GPU. Loads checkpoints on first use and keeps them; each pass gives every active job one token."""

    def __init__(self, models):
        super().__init__(daemon=True)
        self.models, self.loaded, self.tok = models, {}, tokenizer()
        self.inbox, self.active = queue.Queue(), []

    def submit(self, model, prompt, sampling):
        job = dict(model=model, prompt=prompt, sampling=sampling, out=queue.Queue(), cancelled=False, gen=None)
        self.inbox.put(job)
        return job

    def model(self, name):
        if name not in self.loaded:
            model = load(self.models[name]["path"])[0]
            warm(model)  # compile the decoding step before the first token
            self.loaded[name] = model
        return self.loaded[name]

    def run(self):
        newest = max(self.models.values(), key=lambda m: m["step"], default=None)
        if newest:  # have the newest checkpoint loaded and compiled before anyone asks
            self.model(newest["id"])
        while True:
            while not self.inbox.empty() or not self.active:
                self.active.append(self.inbox.get())
            for job in list(self.active):
                try:
                    if job["cancelled"]:
                        raise StopIteration
                    if job["gen"] is None:
                        job["gen"] = generate(self.model(job["model"]), self.tok, job["prompt"], job["sampling"])
                    job["out"].put(next(job["gen"]))
                except StopIteration:
                    job["out"].put(None)
                    self.active.remove(job)
                except Exception as e:  # a failed request ends; the worker and the other requests carry on
                    job["out"].put(e)
                    self.active.remove(job)


class Handler(BaseHTTPRequestHandler):
    worker: Worker
    models: dict

    def log_message(self, fmt, *args):  # quiet: one line per completion instead (below)
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(code, {"error": {"message": message, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def do_GET(self):
        if self.path == "/v1/models":
            fresh = checkpoints(self.server.root)  # checkpoints copied in since startup show up
            self.models.update(fresh)
            return self.reply(200, {"object": "list", "data": [{k: v for k, v in m.items() if k != "path"}
                                                               for m in fresh.values()], "device": str(device())})
        self.error(404, f"no route {self.path}")

    def do_POST(self):
        if self.path != "/v1/completions":
            return self.error(404, f"no route {self.path}")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            model, prompt = req["model"], req["prompt"]
            stop = req.get("stop") or []
            s = Sampling(temperature=float(req.get("temperature", 1.0)), top_p=float(req.get("top_p", 1.0)),
                         top_k=int(req.get("top_k", 0)), max_tokens=int(req.get("max_tokens", 16)),
                         seed=req.get("seed"), stop=[stop] if isinstance(stop, str) else list(stop),
                         alternatives=max(1, min(20, int(req.get("logprobs") or 1))))
        except (KeyError, ValueError, TypeError) as e:
            return self.error(400, f"bad request: {e}")
        if model not in self.models:
            return self.error(404, f"no checkpoint {model!r}; GET /v1/models lists them")
        if not isinstance(prompt, str) or not prompt:
            return self.error(400, "prompt must be a non-empty string")
        cid, created, t0 = f"cmpl-{uuid.uuid4().hex[:16]}", int(time.time()), time.time()
        job, stream, want = self.worker.submit(model, prompt, s), bool(req.get("stream")), req.get("logprobs") is not None
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        text, tokens, first, done = [], [], None, False
        try:
            while not done:
                batch = [job["out"].get()]  # then whatever else is already waiting: one write for several tokens
                while not job["out"].empty():
                    batch.append(job["out"].get())
                for step in batch:
                    if step is None:
                        done = True
                        break
                    if isinstance(step, Exception):
                        raise step
                    first = first or time.time() - t0
                    tokens.append(step)
                    text.append(step.text)
                    if stream:
                        self.send_event(cid, created, model, [step] if want else [], step.text, step.finish, flush=False)
                if stream:
                    self.wfile.flush()
            n = len(tokens)
            usage = dict(prompt_tokens=len(self.worker.tok.encode(prompt).ids), completion_tokens=n,
                         total_tokens=len(self.worker.tok.encode(prompt).ids) + n)
            timing = dict(first_token_ms=round(1000 * (first or 0)),
                          tokens_per_s=round((n - 1) / max(1e-9, time.time() - t0 - (first or 0)), 1) if n > 1 else None)
            finish = tokens[-1].finish if tokens else "stop"
            print(f"{model}: {usage['prompt_tokens']} + {n} tokens, first {timing['first_token_ms']} ms, "
                  f"{timing['tokens_per_s']} tokens/s", flush=True)
            if stream:
                self.write_event({"id": cid, "object": "text_completion", "created": created, "model": model,
                                  "choices": [], "usage": usage, "timing": timing})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                choice = {"index": 0, "text": "".join(text), "finish_reason": finish,
                          "logprobs": logprobs(tokens) if want else None}
                self.reply(200, {"id": cid, "object": "text_completion", "created": created, "model": model,
                                 "choices": [choice], "usage": usage, "timing": timing})
        except (BrokenPipeError, ConnectionResetError):  # the client left: stop generating for it
            job["cancelled"] = True
        except Exception as e:
            job["cancelled"] = True
            message = {"message": f"{type(e).__name__}: {e}", "type": "server_error"}
            if stream:  # the status line is gone; report it in the stream
                self.write_event({"error": message})
            else:
                self.reply(500, {"error": message})

    def send_event(self, cid, created, model, steps, text, finish, flush=True):
        self.write_event({"id": cid, "object": "text_completion", "created": created, "model": model,
                          "choices": [{"index": 0, "text": text, "finish_reason": finish,
                                       "logprobs": logprobs(steps) if steps else None}]}, flush)

    def write_event(self, body, flush=True):
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        if flush:
            self.wfile.flush()


def logprobs(steps):
    """OpenAI's completion logprobs: each token's text and logprob, and the most likely alternatives at each step."""
    lp = lambda p: math.log(max(p, 1e-30))  # noqa: E731
    return {"tokens": [s.text for s in steps], "token_logprobs": [lp(s.prob) for s in steps],
            "top_logprobs": [{t: lp(p) for t, p in s.top} for s in steps]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8687)
    args = ap.parse_args()
    models = checkpoints(args.checkpoints)
    worker = Worker(models)
    worker.start()
    Handler.worker, Handler.models = worker, models
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.root = args.checkpoints
    print(f"serving {len(models)} checkpoints on http://{args.host}:{args.port} ({device()}): {', '.join(models)}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
