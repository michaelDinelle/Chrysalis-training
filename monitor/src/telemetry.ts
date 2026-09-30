// GPU telemetry: nvidia-smi every `period` seconds, kept for two days in memory and appended to runs/telemetry.jsonl.
import { appendFileSync, existsSync, readFileSync } from "node:fs";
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
        if (line) try { this.samples.push(JSON.parse(line)); } catch { /* torn last line */ }
    this.samples = this.samples.slice(-KEEP);
  }

  start() {
    this.sample();
    setInterval(() => this.sample(), this.period * 1000);
    return this;
  }

  sample() {
    try {
      const out = Bun.spawnSync(["nvidia-smi", `--query-gpu=${QUERY}`, "--format=csv,noheader,nounits"]);
      const f = out.stdout.toString().trim().split("\n")[0]!.split(",").map((x) => x.trim());
      const num = (x: string | undefined) => (x && /^[0-9.]+$/.test(x) ? Number(x) : null);
      const s: GpuSample = { time: Date.now() / 1000, power: num(f[0]), powerLimit: num(f[1]), smClock: num(f[2]),
        smClockMax: num(f[3]), temp: num(f[4]), util: num(f[5]), memUsed: num(f[6]), memTotal: num(f[7]),
        powerCapped: f[8] === "Active" };
      this.gpu = f[9] ?? this.gpu;
      this.samples.push(s);
      if (this.samples.length > KEEP) this.samples.splice(0, this.samples.length - KEEP);
      appendFileSync(this.path, JSON.stringify(s) + "\n");
    } catch { /* a failed sample shows as a gap */ }
  }
}
