// Live training dashboard for Chrysalis runs, laid out like Xiaomi's public MiMo-V2.6 RL dashboard
// (mimo.xiaomi.com/rl). Runs on the GPU box next to the trainer and only reads files.
//
//   bun run src/server.ts [--runs ../runs] [--port 8686] [--host 127.0.0.1] [--price 0.885]
//   monitor/open.sh PORT USER@HOST     # from the Mac: starts this on the box and tunnels it to localhost:8686
import { parseArgs } from "node:util";
import { join } from "node:path";
import index from "./web/index.html";
import { Board } from "./runs.ts";
import { Telemetry } from "./telemetry.ts";

const { values: opt } = parseArgs({
  args: Bun.argv.slice(2),
  options: {
    runs: { type: "string", default: join(import.meta.dir, "..", "..", "runs") },
    port: { type: "string", default: "8686" },
    host: { type: "string", default: "127.0.0.1" }, // reachable only through an SSH tunnel
    price: { type: "string", default: "0.885" }, // GPU $ per hour, for the cost figures
  },
});

const board = new Board(opt.runs!, Number(opt.price), new Telemetry(join(opt.runs!, "telemetry.jsonl")).start());

const server = Bun.serve({
  hostname: opt.host,
  port: Number(opt.port),
  development: false,
  routes: {
    "/": index,
    "/api/state": (req) => Response.json(board.state(new URL(req.url).searchParams.get("run")),
      { headers: { "Cache-Control": "no-store" } }),
  },
  fetch: () => new Response("not found", { status: 404 }),
});

console.log(`dashboard on ${server.url} (runs: ${opt.runs})`);
