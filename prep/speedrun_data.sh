#!/usr/bin/env bash
# Training data on the GPU box: the default mixes' 9 sources plus research/10's knowledge and reasoning sources,
# decontaminated against CORE and tokenized in parallel with the committed tokenizer.
#   bash prep/speedrun_data.sh      # ~2.6B tokens: enough for experiments/speedrun.sh (its largest run reads 0.5B)
#   bash prep/speedrun_data.sh 5    # 5x that, for full-size runs
# Re-runnable: finished sources are skipped. Logs: $CHRYSALIS_DATA/tokenize_<source>.log
set -euo pipefail
cd "$(dirname "$0")/.."
D=${CHRYSALIS_DATA:-/root/data}
SCALE=${1:-1}
SOURCES="ew_hq:300 dclm:250 finephrase:200 ufw_style:200 ufw_qa:200 finepdfs:200 math:200 code:200 nemo_spec:100
  finephrase_faq:100 finephrase_table:100 finephrase_tutorial:100 nemo_fact:150 reason_math_qwen:150 reason_math_oss:100
  reason_code:100"  # M tokens; the second and third lines are research/10's knowledge and reasoning sources
mkdir -p $D
cp tokenizer/tokenizer.json $D/tokenizer.json
for st in $SOURCES; do
  s=${st%%:*}
  [ -f $D/tokens/$s/meta.json ] || .venv/bin/python prep/data.py tokenize $s --tokens $((${st#*:} * SCALE))e6 > $D/tokenize_$s.log 2>&1 &
done
wait
for st in $SOURCES; do
  s=${st%%:*}
  [ -f $D/tokens/$s/meta.json ] || { echo "FAILED: $s"; tail -5 $D/tokenize_$s.log; exit 1; }
  echo "$s $(cat $D/tokens/$s/meta.json)"
done
