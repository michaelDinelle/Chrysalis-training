import { join } from "node:path";
import index from "./web/index.html";
import { Board } from "./runs.ts";
import { Telemetry } from "./telemetry.ts";

const runs = join(import.meta.dir, "..", "..", "runs");
const board = new Board(runs, 0.885, new Telemetry(join(runs, "telemetry.jsonl")).start());

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: 8686,
  development: false,
  routes: {
    "/": index,
    "/api/state": () => Response.json(board.state(), { headers: { "Cache-Control": "no-store" } }),
  },
  fetch: () => new Response("not found", { status: 404 }),
});

console.log(`dashboard on ${server.url} (runs: ${runs})`);
