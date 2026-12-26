import fcntl
import importlib.util
import sys
from pathlib import Path
import json
import math
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from series import checkpoints, current, digest
from chrysalis.generate import ALTERNATIVES, PRESETS, Sampling, device, generate, load, tokenizer, warm


RUNS, HOST, PORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"), "127.0.0.1", 8687


def accepted_model(name):
    best = current()
    if not best or name != best["run"] + "/final":
        raise ValueError("Refresh the champion list")
    path = Path(best["checkpoint"])
    if digest([path / "model.safetensors"]) != best["weights"]:
        raise ValueError("Champion checksum mismatch")
    spec = importlib.util.spec_from_file_location("chrysalis.accepted", path.parent / "chrysalis/model.py")
    arch = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = arch
    spec.loader.exec_module(arch)
    return load(path, arch)[0]


class Worker(threading.Thread):
    def __init__(self, models):
        super().__init__(daemon=True)
        self.models, self.loaded, self.tok = models, {}, tokenizer()
        self.inbox, self.active = queue.Queue(), []
        self.lock = open("logs/trial.lock", "a")

    def submit(self, model, prompt, sampling):
        job = dict(
            model=model,
            prompt=prompt,
            sampling=sampling,
            out=queue.Queue(),
            cancelled=False,
            gen=None,
            prefill=None,
        )
        self.inbox.put(job)
        return job

    def model(self, name):
        if name not in self.loaded:
            model = accepted_model(name)
            warm(model, self.tok)
            self.loaded[name] = model
        return self.loaded[name]

    def run(self):
        while True:
            while not self.inbox.empty() or not self.active:
                try:
                    self.active.append(self.inbox.get(timeout=30))
                except queue.Empty:
                    if not self.active:
                        self.loaded.clear()
                        model = job = None
                        import gc, torch

                        gc.collect()
                        torch.cuda.empty_cache()
                        fcntl.flock(self.lock, fcntl.LOCK_UN)
            for job in list(self.active):
                try:
                    if job["cancelled"]:
                        raise StopIteration
                    if job["gen"] is None:
                        try:
                            fcntl.flock(self.lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                        except BlockingIOError:
                            raise RuntimeError("GPU reserved for training or scoring")
                        model = self.model(job["model"])
                        job["gen"], t0 = (
                            generate(model, self.tok, job["prompt"], job["sampling"]),
                            time.time(),
                        )
                        job["out"].put(next(job["gen"]))
                        job["prefill"] = time.time() - t0
                    else:
                        job["out"].put(next(job["gen"]))
                except StopIteration:
                    job["out"].put(None)
                    self.active.remove(job)
                except Exception as e:
                    job["out"].put(e)
                    self.active.remove(job)


class Handler(BaseHTTPRequestHandler):
    worker: Worker
    models: dict

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(
            code,
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error" if code < 500 else "server_error",
                }
            },
        )

    def do_GET(self):
        if self.path == "/v1/models":
            fresh = checkpoints()
            self.models = fresh
            return self.reply(
                200,
                {
                    "object": "list",
                    "data": [{k: v for k, v in m.items() if k != "path"} for m in fresh.values()],
                    "device": str(device()),
                    "sampling": {
                        "defaults": {k: getattr(Sampling(), k) for k in SAMPLING},
                        "presets": PRESETS,
                    },
                },
            )
        self.error(404, f"no route {self.path}")

    def do_POST(self):
        if self.path != "/v1/completions":
            return self.error(404, f"no route {self.path}")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            model, prompt = req["model"], req["prompt"]
            stop = req.get("stop") or []
            fields = {
                **PRESETS[req.get("preset") or "faithful"],
                **{k: req[k] for k in SAMPLING if req.get(k) is not None},
            }
            s = Sampling(
                **{k: SAMPLING[k](v) for k, v in fields.items()},
                max_tokens=int(req.get("max_tokens", 16)),
                seed=req.get("seed"),
                stop=[stop] if isinstance(stop, str) else list(stop),
            )
            want = min(ALTERNATIVES, int(req["logprobs"])) if req.get("logprobs") is not None else None
        except (KeyError, ValueError, TypeError) as e:
            return self.error(400, f"bad request: {e}")
        if model not in checkpoints():
            return self.error(404, f"no checkpoint {model!r}; GET /v1/models lists them")
        if not isinstance(prompt, str) or not prompt:
            return self.error(400, "prompt must be a non-empty string")
        cid, created, t0 = f"cmpl-{uuid.uuid4().hex[:16]}", int(time.time()), time.time()
        job, stream = self.worker.submit(model, prompt, s), bool(req.get("stream"))
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        text, tokens, first, done = [], [], None, False
        try:
            while not done:
                batch = [job["out"].get()]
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
                        self.send_event(cid, created, model, step, want, flush=False)
                if stream:
                    self.wfile.flush()
            n, p = len(tokens), len(self.worker.tok.encode(prompt).ids)
            usage = dict(prompt_tokens=p, completion_tokens=n, total_tokens=p + n)
            timing = dict(
                first_token_ms=round(1000 * (first or 0)),
                prompt_tokens_per_s=round(p / job["prefill"]) if job["prefill"] else None,
                tokens_per_s=round((n - 1) / max(1e-9, time.time() - t0 - (first or 0)), 1)
                if n > 1
                else None,
            )
            finish = tokens[-1].finish if tokens else "stop"
            print(
                f"{model}: {usage['prompt_tokens']} + {n} tokens, first {timing['first_token_ms']} ms, "
                f"{timing['tokens_per_s']} tokens/s",
                flush=True,
            )
            if stream:
                self.write_event(
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": usage,
                        "timing": timing,
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                choice = {
                    "index": 0,
                    "text": "".join(text),
                    "finish_reason": finish,
                    "logprobs": logprobs(tokens, want) if want is not None else None,
                }
                self.reply(
                    200,
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [choice],
                        "usage": usage,
                        "timing": timing,
                    },
                )
        except (BrokenPipeError, ConnectionResetError):
            job["cancelled"] = True
        except Exception as e:
            job["cancelled"] = True
            message = {"message": f"{type(e).__name__}: {e}", "type": "server_error"}
            if stream:
                self.write_event({"error": message})
            else:
                self.reply(500, {"error": message})

    def send_event(self, cid, created, model, step, want, flush=True):
        self.write_event(
            {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": step.text,
                        "finish_reason": step.finish,
                        "logprobs": logprobs([step], want) if want is not None else None,
                    }
                ],
            },
            flush,
        )

    def write_event(self, body, flush=True):
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        if flush:
            self.wfile.flush()


def logprobs(steps, n):
    lp = lambda p: math.log(max(p, 1e-30))
    return {
        "tokens": [s.text for s in steps],
        "token_logprobs": [lp(s.prob) for s in steps],
        "top_logprobs": [{t: lp(p) for t, p in s.top[:n]} for s in steps],
    }


SAMPLING = dict(
    temperature=float,
    top_k=int,
    top_p=float,
    min_p=float,
    top_n_sigma=float,
    eta=float,
    presence_penalty=float,
    frequency_penalty=float,
    dry_multiplier=float,
    dry_base=float,
    dry_allowed_length=int,
    stop_loops=bool,
)


def main():
    os.chdir(Path(__file__).resolve().parent)
    models = checkpoints()
    worker = Worker(models)
    worker.start()
    Handler.worker, Handler.models = worker, models
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.root = RUNS
    print(
        f"serving {len(models)} checkpoints on http://{HOST}:{PORT} ({device()}): {', '.join(models)}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
