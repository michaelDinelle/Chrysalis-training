set -e
test -x .venv/bin/uv
.venv/bin/uv venv prep-env --python python3.12
.venv/bin/uv pip install --python prep-env/bin/python --no-cache numpy==2.5.5 pyarrow zstandard requests tokenizers==0.22.2 pyyaml
.venv/bin/uv pip freeze --python prep-env/bin/python >prep-versions.txt
export CHRYSALIS_DATA=$PWD/data
mkdir -p data
prep-env/bin/python -m prep.plan
test -s catalog.json || prep-env/bin/python -m prep.catalog
prep-env/bin/python -c 'from prep import data;import numpy as np;np.save("eval.npy",data.eval_ngrams())'
export RAYON_NUM_THREADS=3
for names in 'climbmix reason_ncode nemo_mc' 'dclm reason_web reason_omi2' 'code code_py tpt' 'finepdfs ufw_qa reason_stem' 'finephrase_math finephrase_faq finephrase_tutorial finephrase_table' 'math nemo_gen nemo_fact reason_nmath';do
 ./prep-env/bin/python -u -m prep.build $names >"logs/${names%% *}.log" 2>&1 &
done
wait
