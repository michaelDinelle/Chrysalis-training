// The playground's web server: serves the React page and passes /v1/* through to the inference server (serve.py),
// starting it from the repo's venv if nothing answers at --engine. Runs on the Mac or on a GPU box.
//
//   bun run src/server.ts [--port 8688] [--engine http://127.0.0.1:8687]      then open http://localhost:8688
import { join } from "node:path";
import { parseArgs } from "node:util";
import index from "./web/index.html";

const { values: opt } = parseArgs({
  args: Bun.argv.slice(2),
  options: {
    port: { type: "string", default: "8688" },
    host: { type: "string", default: "127.0.0.1" },
    engine: { type: "string", default: "http://127.0.0.1:8687" },
  },
});

const repo = join(import.meta.dir, "..", "..");
const up = async () => { try { return (await fetch(`${opt.engine}/v1/models`)).ok; } catch { return false; } };
let engine: ReturnType<typeof Bun.spawn> | null = null;
if (!(await up())) {
  engine = Bun.spawn([join(repo, ".venv", "bin", "python"), "serve.py", "--port", new URL(opt.engine!).port || "8687"],
    { cwd: repo, stdout: "inherit", stderr: "inherit" });
  for (let i = 0; i < 240 && !(await up()); i++) await Bun.sleep(250);
  if (!(await up())) throw new Error(`the inference server didn't start at ${opt.engine}`);
}
for (const sig of ["SIGINT", "SIGTERM"] as const) process.on(sig, () => { engine?.kill(); process.exit(0); });

const server = Bun.serve({
  hostname: opt.host,
  port: Number(opt.port),
  development: false,
  idleTimeout: 255, // a stream can go quiet for a while: loading a checkpoint, a long prompt
  routes: {
    "/": index,
    "/v1/*": async (req) => {
      const url = new URL(req.url);
      return fetch(`${opt.engine}${url.pathname}${url.search}`, { // whole body: Python's server needs its Content-Length
        method: req.method, body: req.method === "GET" ? undefined : await req.arrayBuffer(),
        headers: { "content-type": req.headers.get("content-type") ?? "application/json" },
      });
    },
  },
});

console.log(`playground on ${server.url} (inference server ${opt.engine}${engine ? ", started here" : ""})`);
