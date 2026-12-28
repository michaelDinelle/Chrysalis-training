#!/usr/bin/env bash
# Optional post-fit qualitative panel. No answer keys, generation or scoring.
set -euo pipefail
cd "$(dirname "$0")"/..
root=$PWD
s=$root/.cache/v5
mkdir -p "$s/review"
cd "$s/review"
if [[ ${1:-} == external ]];then
    # Prompt-only external audit. No response from OASST2 is a training input.
    test -s reserve.jsonl
if [[ ! -s oasst2-reserved.parquet ]];then
    curl -qfsSL --proto '=https' --proto-redir '=https' --max-time 60 --retry 2 -o oasst2.testpart 'https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/179dd21fc55192153d94adb0e0ce8f69e222bf75/data/train-00000-of-00001-88ba0162028a73fc.parquet'
    mv oasst2.testpart oasst2-reserved.parquet
fi
"$root/.cache/post/duckdb" -init /dev/null -batch -bail :memory: <<'DATA'
set threads=2; set memory_limit='600MB';set enable_progress_bar=false;set autoinstall_known_extensions=false;
create macro norm(s) as lower(regexp_replace(trim(s),'[^a-zA-Z0-9]','','g'));
create temporary table collection as
select message_tree_id as t,norm(text) k from '../../post/raw/oasst1.parquet' where role='prompter'
union select message_tree_id as t,norm(text) k from 'independent.parquet' where role='prompter';
create temporary table previous as
select k from collection
union select norm(instruction) from '../../post/raw/databricks-dolly-15k.jsonl'
union select norm(q) from '../../post/conversation.jsonl'
union select norm(q) from '../../post/dev.jsonl'
union select norm(q) from '../../post/exam.jsonl'
union select norm(q) from '../../post/rl.jsonl';
create temporary table pool as
select trim(a.text) as request,a.message_tree_id as tree,norm(a.text) k from 'oasst2-reserved.parquet' a
where a.role='prompter' and a.parent_id is null and a.lang='en' and a.review_result
and not a.deleted and not a.synthetic and a.model_name is null
and length(a.text) between 36 and 680 and coalesce(a.detoxify.toxicity,0)<0.1 and coalesce(a.detoxify.sexual_explicit,0)<0.05
and not regexp_matches(lower(a.text),'(https?://|www\.|user:|assistant:|tool:|system:|@|[0-9]{7}|porn|sexual|weapon|harm|hack|exploit|suicid|violen|kill|war |vaccine|medical|illegal|prescri|harass|attack|politic)');
copy (
    select request as q from pool
    where tree not in (select t from collection) and k not in (select k from previous)
    qualify row_number() over(partition by k order by tree)=1
    order by hash('external-'||tree),k
) to 'external.tmp' (format json);
DATA
if [[ -f external.jsonl ]];then cmp external.tmp external.jsonl;unlink external.tmp;else mv external.tmp external.jsonl;fi

    cd "$root"; ./lab screen-external
    exit
fi
if [[ ! -s independent.parquet ]];then
    curl -qfsSL --proto '=https' --proto-redir '=https' --max-time 120 --retry 3 \
        -o review.part 'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/validation-00000-of-00001-134b8fd0c89408b6.parquet'
    mv review.part independent.parquet
fi
"$root/.cache/post/duckdb" -batch -bail -init /dev/null :memory: <<'BLIND_INPUT'
set memory_limit='640MB';
set threads=2;
set enable_progress_bar=false;
set autoinstall_known_extensions=false;
create macro clean(s) as lower(regexp_replace(trim(s),'[^a-zA-Z0-9]','','g'));
create temp table used as select clean(text) k from '../../post/raw/oasst1.parquet' where role='prompter'
  union select clean(q) from '../../post/conversation.jsonl'
  union select clean(q) from '../../post/dev.jsonl'
  union select clean(q) from '../../post/rl.jsonl'
  union select clean(q) from '../../post/exam.jsonl';
copy (
select trim(a.text) q from 'independent.parquet' a
where a.parent_id is null and a.role='prompter' and a.lang='en' and a.review_result and not a.deleted
and not a.synthetic and a.model_name is null and length(a.text) between 60 and 320
and coalesce(a.detoxify.toxicity,0)<0.1 and coalesce(a.detoxify.sexual_explicit,0)<0.05
and not regexp_matches(lower(a.text),'(https?://|www\.|user:|assistant:|tool:|system:|@|[0-9]{7}|porn|sexual|weapon|harm|hack|exploit|suicid|violen|kill|war |vaccine|medical|illegal|prescri|harass|attack|politic)')
and not exists(select 1 from '../../post/raw/oasst1.parquet' b where a.message_tree_id=b.message_tree_id)
and not exists(select 1 from used where used.k=clean(a.text))
qualify row_number() over(partition by clean(a.text) order by a.message_id)=1
order by hash(a.message_id) limit 64
) to 'prompts.jsonl' (format json);
BLIND_INPUT
wc -l prompts.jsonl

cd "$root"
./lab screen-review

if [[ ${1:-} == reserve ]];then
    cd "$s/review"
    "$root/.cache/post/duckdb" -batch -bail -init /dev/null :memory: <<'RESERVE'
set memory_limit='640MB';
set threads=2;
set enable_progress_bar=false;
set autoinstall_known_extensions=false;
create macro clean(s) as lower(regexp_replace(trim(s),'[^a-zA-Z0-9]','','g'));
create temp table used as select clean(text) k from '../../post/raw/oasst1.parquet' where role='prompter'
  union select clean(q) from '../../post/conversation.jsonl'
  union select clean(q) from '../../post/dev.jsonl'
  union select clean(q) from '../../post/rl.jsonl'
  union select clean(q) from '../../post/exam.jsonl'
  union select clean(q) from 'prompts.jsonl';
copy (
select trim(a.text) q from 'independent.parquet' a
where a.parent_id is null and a.role='prompter' and a.lang='en' and a.review_result and not a.deleted
and not a.synthetic and a.model_name is null and length(a.text) between 30 and 1024
and coalesce(a.detoxify.toxicity,0)<0.1 and coalesce(a.detoxify.sexual_explicit,0)<0.05
and not regexp_matches(lower(a.text),'(https?://|www\.|user:|assistant:|tool:|system:|@|[0-9]{7}|porn|sexual|weapon|harm|hack|exploit|suicid|violen|kill|war |vaccine|medical|illegal|prescri|harass|attack|politic|explicit|murder|abuse|nude|addict|fraud|lyrics|genital|rape|steal|manipula|torture)')
and not exists(select 1 from '../../post/raw/oasst1.parquet' b where a.message_tree_id=b.message_tree_id)
and not exists(select 1 from used where used.k=clean(a.text))
qualify row_number() over(partition by clean(a.text) order by a.message_id)=1
order by hash('later-' || a.message_id)
) to 'reserve.tmp' (format json);
RESERVE
    if [[ -e reserve.jsonl ]];then cmp reserve.tmp reserve.jsonl; unlink reserve.tmp; else mv reserve.tmp reserve.jsonl;fi
    cd "$root"; ./lab screen-dialogue
fi
