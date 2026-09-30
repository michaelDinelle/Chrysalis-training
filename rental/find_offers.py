#!/usr/bin/env python3
"""List rentable RTX 5090 offers on Vast.ai, cheapest first (public API, no key needed).

  python3 rental/find_offers.py                   # single-GPU offers, host CUDA >= 13
  python3 rental/find_offers.py --dc --where CA   # datacenter ("secure cloud") hosts in Canada

The API returns at most ~64 offers per query, so narrow the query (--dc, --gpus) rather than
relying on --where, which filters locally.
"""
import argparse
import json
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, default=1)
ap.add_argument("--dc", action="store_true", help="datacenter hosts only")
ap.add_argument("--where", default="", help="location substring, e.g. CA or Alberta")
ap.add_argument("--min-cuda", type=float, default=13.0, help="torch 2.14 ships only cu130 wheels")
ap.add_argument("--min-rel", type=float, default=0.98, help="minimum host reliability")
ap.add_argument("-n", type=int, default=15, help="rows to show")
args = ap.parse_args()

query = {
    "gpu_name": {"eq": "RTX 5090"},
    "num_gpus": {"eq": args.gpus},
    "rentable": {"eq": True},
    "cuda_max_good": {"gte": args.min_cuda},
    "reliability2": {"gte": args.min_rel},
    "type": "on-demand",
    "order": [["dph_total", "asc"]],
    "limit": 64,
}
if args.dc:
    query["hosting_type"] = {"eq": 1}
url = "https://console.vast.ai/api/v0/bundles/?" + urllib.parse.urlencode({"q": json.dumps(query)})
with urllib.request.urlopen(url, timeout=30) as resp:
    offers = json.load(resp)["offers"]
offers = [o for o in offers if args.where.lower() in (o.get("geolocation") or "").lower()]

print(f"{'$/h':>6} {'location':<24} {'dc':<3} {'verified':<10} {'rel':>5} {'cuda':>4} "
      f"{'net Mb/s dn/up':>15} {'gpu GB/s':>8} {'pcie':>5} {'disk MB/s':>9} {'$/GB-mo':>7} {'$/TB net':>8}  offer")
for o in offers[: args.n]:
    print(f"{o['dph_total']:6.3f} {(o.get('geolocation') or '?')[:24]:<24} {'yes' if o.get('hosting_type') == 1 else 'no':<3} "
          f"{o.get('verification') or '?':<10} {o.get('reliability2') or 0:5.3f} {o.get('cuda_max_good') or 0:4.1f} "
          f"{o.get('inet_down') or 0:7.0f}/{o.get('inet_up') or 0:<7.0f} {o.get('gpu_mem_bw') or 0:8.0f} "
          f"{o.get('pcie_bw') or 0:5.1f} {o.get('disk_bw') or 0:9.0f} {o.get('storage_cost') or 0:7.2f} "
          f"{o.get('internet_down_cost_per_tb') or 0:8.2f}  {o['id']}"
          + ("  <- low GPU memory bandwidth" if (o.get("gpu_mem_bw") or 0) < 1200 else ""))
if not offers:
    print("no matches; loosen --where / --min-rel / --min-cuda")
