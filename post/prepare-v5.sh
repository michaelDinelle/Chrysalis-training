#!/usr/bin/env bash
# Data preparation only. No model or training path.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p .cache/post/raw
cd .cache/post
[[ -x ./duckdb ]]
if [[ ${1:-} == writing ]];then
    # Databricks Dolly 15k. Human-submitted instructions, licensed CC BY-SA 3.0.
    # The optional build requires both private review screens. It never fits a model.
    dolly_url="https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
    if [[ ! -s raw/databricks-dolly-15k.jsonl ]];then
        curl -qfsSL --proto '=https' --proto-redir '=https' --max-time 120 --retry 3 \
            -o raw/dolly.part "$dolly_url/databricks-dolly-15k.jsonl"
        [[ $(awk 'END{print NR}' raw/dolly.part) == 15011 ]]
        mv raw/dolly.part raw/databricks-dolly-15k.jsonl
    fi
    cd ../..
    ./lab prepare-writing
    for scope in transfer review dialogue;do ./lab "screen-$scope";done
    exit
fi
if [[ ! -s raw/oasst1.parquet ]];then
    curl -qfsSL --proto '=https' --proto-redir '=https' --max-time 180 --retry 3 \
      -o raw/oasst1.part 'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/train-00000-of-00001-b42a775f407cee45.parquet'
    mv raw/oasst1.part raw/oasst1.parquet
fi
# OpenAssistant/oasst1, Apache-2.0, pinned train split only. Keep reviewed
# English conversations through the assistant's best ranked response.
./duckdb -init /dev/null -batch -bail :memory: <<'SQL'
set threads=2;
set memory_limit='1450MB';
set enable_progress_bar=false;
set autoinstall_known_extensions=false;
create temp table m as
select message_id id,parent_id p,message_tree_id tree,role,rank,trim(text) body
from 'raw/oasst1.parquet'
where lang='en' and not synthetic and model_name is null and not deleted
    and review_result and len(trim(text)) between 3 and 4096 and coalesce(detoxify.toxicity,0)<0.2
    and not regexp_matches(lower(text),'(assistant:|user:|system:|tool:|<[|]|https?://|@|as an ai language model)');
copy (
    with recursive context as (
        select id,tree,role,['User: ' || body] as turns from m where role='prompter' and p is null
        union all
        select m.id,m.tree,m.role,list_append(context.turns, (case when m.role='assistant' then 'Assistant: ' else 'User: ' end)||m.body)
        from m join context on m.p=context.id and context.tree=m.tree
        where m.role!=context.role and len(context.turns)<7 and (m.role='prompter' or coalesce(m.rank,0)=0)
    )
    select 'human' kind,array_to_string(c.turns,chr(10))||chr(10)||'Assistant:' q,m.body a,len(c.turns) depth
    from m join context c on m.p=c.id and c.tree=m.tree
    where m.role='assistant' and m.rank=0 and c.role='prompter'
    qualify row_number() over(partition by lower(q) order by m.id)=1
    order by q,a
) to 'human5.new' (format json);
SQL
if [[ -f human5.jsonl ]];then cmp human5.new human5.jsonl;unlink human5.new;else mv human5.new human5.jsonl;fi
cd ../..
./lab prepare-v5
./lab prepare-bindings
mkdir -p .cache/v5/protected
for name in capability environment points;do
    file=.cache/v5/protected/$name.blood
    if [[ ! -e "$file" ]];then cp -p "post/$name.blood" "$file";fi
    cmp "post/$name.blood" "$file"
done
