import { join } from "node:path";
import index from "./web/index.html";

const PORT = 8688, ENGINE = "http://127.0.0.1:8687";
const repo = join(import.meta.dir, "..", "..");
const up = async () => { try { return (await fetch(`${ENGINE}/v1/models`)).ok; } catch { return false; } };
let engine: ReturnType<typeof Bun.spawn> | null = null;
if (!(await up())) {
  engine = Bun.spawn([join(repo, ".venv", "bin", "python"), "serve.py"],
    { cwd: repo, stdout: "inherit", stderr: "inherit" });
  for (let i = 0; i < 240 && !(await up()); i++) await Bun.sleep(250);
  if (!(await up())) throw new Error(`the inference server didn't start at ${ENGINE}`);
}
for (const sig of ["SIGINT", "SIGTERM"] as const) process.on(sig, () => { engine?.kill(); process.exit(0); });

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: PORT,
  development: false,
  idleTimeout: 255,
  routes: {
    "/": index,
    "/v1/*": async (req) => {
      const url = new URL(req.url);
      return fetch(`${ENGINE}${url.pathname}${url.search}`, {
        method: req.method, body: req.method === "GET" ? undefined : await req.arrayBuffer(),
        headers: { "content-type": req.headers.get("content-type") ?? "application/json" },
      });
    },
  },
});

console.log(`playground on ${server.url} (inference server ${ENGINE}${engine ? ", started here" : ""})`);
