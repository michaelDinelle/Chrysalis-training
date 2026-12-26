import { lstatSync } from "node:fs";
import { join } from "node:path";
import index from "./web/index.html";
import { Board } from "./runs.ts";
import { Telemetry } from "./telemetry.ts";

const runs = join(import.meta.dir, "..", "..", "runs");
const board = new Board(runs, Number(process.env.HOURLY_USD ?? "0.469462963"), new Telemetry(join(runs, "telemetry.jsonl")).start());

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: 8686,
  development: false,
  routes: {
    "/": index,
    "/api/runs/:name": {
      DELETE: async (req, server) => {
        const host = req.headers.get("host");
        if ((host !== "127.0.0.1:8686" && host !== "localhost:8686") ||
            req.headers.get("origin") !== "http://" + host ||
            req.headers.get("x-confirm-run") !== req.params.name ||
            !/^\d{8}T\d{6}Z-[0-9a-f]{6}$/.test(req.params.name))
          return new Response("Invalid request or origin", { status: 403 });
        const dir = lstatSync(join(runs, req.params.name), { bigint: true, throwIfNoEntry: false });
        const key = req.headers.get("if-match") ?? "";
        const missing = !dir && /^"record-\d+"$/.test(key);
        if (!missing && (!dir?.isDirectory() || key !== '"' + [dir.dev,dir.ino,dir.birthtimeNs].join("-") + '"'))
          return new Response("Run changed. Refresh and confirm again.", { status: 412 });
        server.timeout(req, 0);
        const job = Bun.spawn(["python3", "-B", "delete_run.py", req.params.name, missing ? key.slice(1,-1) : [dir!.dev, dir!.ino].join("-")],
          { cwd: join(runs, ".."), stderr: "inherit" });
        if (await job.exited !== 0)
          return new Response("Could not finish deletion. Refresh and check the dashboard log.", { status: 409 });
        return new Response(null, { status: 204 });
      },
    },
    "/api/state": () => Response.json(board.state(), { headers: { "Cache-Control": "no-store" } }),
  },
  fetch: () => new Response("not found", { status: 404 }),
});

console.log(`dashboard on ${server.url} (runs: ${runs})`);
