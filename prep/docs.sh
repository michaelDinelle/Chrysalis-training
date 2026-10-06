#!/usr/bin/env bash
# Chrysalis 6's documents on the GPU box (research/10x/2026-10-05): every source of its mix, decontaminated, at twice
# what the run reads (MiniPLM keeps the better half), and DCLM as candidates for benchmark-targeted ranking (top ~15%).
#   bash prep/docs.sh      # -> $CHRYSALIS_DATA/docs/<source>/; logs $CHRYSALIS_DATA/docs_<source>_p<i>.log
# Re-runnable: finished parts are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${CHRYSALIS_DATA:-/root/data}
SOURCES="climbmix:7.2:2 dclm:22:4 finephrase_faq:2 finephrase_tutorial:2 finephrase_table:3.1 finephrase_math:3.1
  ufw_qa:3.7 finepdfs:4.9 math:3.7 code:6.4:2 reason_omi2:0.8 reason_web:0.8 reason_stem:0.4 reason_nmath:0.4
  reason_ncode:0.4 nemo_mc:0.45 nemo_gen:0.45 nemo_fact:0.45"  # source:GB of text[:processes]
mkdir -p "$D/docs"
for spec in $SOURCES; do
  IFS=: read -r s gb n <<< "$spec"
  n=${n:-1}
  for i in $(seq 0 $((n - 1))); do
    meta="$D/docs/$s/meta$([ "$n" -gt 1 ] && echo "_p$i").json"
    [ -f "$meta" ] || echo ".venv/bin/python prep/data.py docs $s --gb $(python3 -c "print($gb / $n)") --part $i/$n > $D/docs_${s}_p$i.log 2>&1"
  done
done | xargs -P 14 -I{} bash -c "{}" || true
for f in "$D"/docs_*.log; do tail -n 2 "$f" | grep -q "train:" || { echo "UNFINISHED: $f"; tail -n 3 "$f"; }; done
du -sh "$D/docs"
