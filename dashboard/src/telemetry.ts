import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { GpuSample } from "./types.ts";

const QUERY = "power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu,utilization.gpu,memory.used,memory.total," +
  "clocks_event_reasons.sw_power_cap,name";
const KEEP = 2 * 86400 / 10;

export class Telemetry {
  samples: GpuSample[] = [];
  gpu = "?";

  constructor(readonly path: string, readonly period = 10) {
    if (existsSync(path))
      for (const line of readFileSync(path, "utf8").split("\n"))
        if (line) try { this.samples.push(JSON.parse(line)); } catch { }
    this.samples = this.samples.slice(-KEEP);
  }

  start() {
    this.stream();
    return this;
  }

  async stream() {
    try {
      const [host, port] = readFileSync(join(import.meta.dir, "..", "..", ".box"), "utf8").trim().split(/\s+/);
      const p = Bun.spawn(["ssh", "-p", port!, "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", host!,
        `nvidia-smi --query-gpu=${QUERY} --format=csv,noheader,nounits -l ${this.period}`],
        { stdin: "ignore", stdout: "pipe", stderr: "ignore" });
      let buf = "";
      for await (const chunk of p.stdout) {
        buf += new TextDecoder().decode(chunk);
        for (let i = buf.indexOf("\n"); i >= 0; i = buf.indexOf("\n")) {
          this.sample(buf.slice(0, i));
          buf = buf.slice(i + 1);
        }
      }
    } catch { }
    setTimeout(() => this.stream(), 30_000);
  }

  sample(line: string) {
    const f = line.split(",").map((x) => x.trim());
    const num = (x: string | undefined) => (x && /^[0-9.]+$/.test(x) ? Number(x) : null);
    if (num(f[0]) == null && num(f[6]) == null) return;
    const s: GpuSample = { time: Date.now() / 1000, power: num(f[0]), powerLimit: num(f[1]), smClock: num(f[2]),
      smClockMax: num(f[3]), temp: num(f[4]), util: num(f[5]), memUsed: num(f[6]), memTotal: num(f[7]),
      powerCapped: f[8] === "Active" };
    this.gpu = f[9] ?? this.gpu;
    this.samples.push(s);
    if (this.samples.length > KEEP) this.samples.splice(0, this.samples.length - KEEP);
    try { appendFileSync(this.path, JSON.stringify(s) + "\n"); } catch { }
  }
}
