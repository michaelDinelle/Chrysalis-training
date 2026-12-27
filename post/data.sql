-- Read with DuckDB in memory, in the private .cache/post staging directory.
-- Prompt and target conventions match EleutherAI/lm-evaluation-harness
-- 65a25f43a712bceced763bcb2a1e31e16936253f, 0 demonstrations.
set threads=2;
set memory_limit='1800MB';
set preserve_insertion_order=true;
set enable_progress_bar=false;
set autoinstall_known_extensions=false;
create macro strip(s) as regexp_replace(s,'^\s+|\s+$','','g');
create macro qa(q) as 'Question: '||q||chr(10)||'Answer:';
create macro clean_hella(s) as replace(regexp_replace(replace(strip(s),' [title]','. '),'\[.*?\]','','g'),'  ',' ');
create temp macro choice_rows(kind) as table
select 'arc_easy' task, qa(question) q, choices.text choices, (list_position(choices.label,answerKey)-1)::varchar a from read_parquet('raw/easy-'||kind||'.parquet')
union all select 'arc_challenge', qa(question), choices.text, (list_position(choices.label,answerKey)-1)::varchar from read_parquet('raw/challenge-'||kind||'.parquet')
union all select 'sciq', regexp_replace(support,'^\s+','')||chr(10)||qa(question),[distractor1,distractor2,distractor3,correct_answer],'3' from read_parquet('raw/sciq-'||kind||'.parquet')
union all select 'piqa', qa(goal), [sol1,sol2], label::varchar from read_parquet('raw/piqa-'||kind||'.parquet')
union all select 'hellaswag', clean_hella(activity_label||': '||ctx_a||' '||upper(left(ctx_b,1))||lower(ctx_b[2:])),list_transform(endings,lambda v: clean_hella(v)), label from read_parquet('raw/hella-'||kind||'.parquet')
union all select 'winogrande',strip(sentence[strpos(sentence,'_')+1:]), [split_part(sentence,'_',1)||option1,split_part(sentence,'_',1)||option2],(answer::int-1)::varchar from read_parquet('raw/wino-'||kind||'.parquet');
create temp table exam as
select 'gsm8k' task, question q, []::varchar[] choices, strip(split_part(answer,'####',2)) a from 'raw/gsm-test.parquet'
union all select 'math500', problem, [], answer from 'raw/math-test.jsonl'
union all select * from choice_rows('test');
select task,count(*) as n,countif(a is null or len(q)=0) as invalid from exam group by task order by task;
copy exam to 'exam.jsonl' (format json,array false);

create temp table practice as
select * from choice_rows('dev') d
where len(q)>0 and a is not null and not exists
    (select 1 from exam x where x.task=d.task and x.q=d.q and x.choices=d.choices)
qualify row_number() over(partition by task order by hash(q,choices),q)<=1024;
copy (select * from practice order by task,q,choices) to 'choice-dev.jsonl' (format json);

-- Partition by the original question so a generated variant cannot bridge a split.
create macro key_of(s) as lower(regexp_replace(strip(s),'[^a-zA-Z0-9]','','g'));
create macro partition_of(k) as case when hash(k)%32=0 then 'dev' when hash(k)%32 between 1 and 4 then 'rl' else 'sft' end;
create temp table original as
select 'gsm' kind,question q,regexp_replace(strip(split_part(answer,'####',1)),'<<[^>]*>>','','g') a,strip(split_part(answer,'####',2)) gold from 'raw/gsm.parquet'
union all select 'math',problem,solution,'' from 'raw/math.parquet';
create temp table blocked as
select distinct key_of(q) k from exam
union select key_of(q) from practice
union select key_of(question) from 'raw/sciq-test.parquet'
union select key_of(question) from 'raw/challenge-test.parquet'
union select key_of(question) from 'raw/easy-test.parquet'
union select key_of(goal) from 'raw/piqa-test.parquet'
union select key_of(sentence) from 'raw/wino-test.parquet'
union select key_of(ctx) from 'raw/hella-test.parquet';
create temp table gold as
select *,key_of(q) k,partition_of(key_of(q)) part from original
where key_of(q) not in (select k from blocked)
qualify row_number() over(partition by key_of(q) order by q,a)=1;
copy (select kind,q,a,gold from gold where part='dev' order by hash(k),k) to 'dev.jsonl' (format json);
copy (select kind,q,a,gold from gold where part='rl' order by hash(k),k) to 'rl.jsonl' (format json);
insert into blocked select k from gold where part!='sft';
copy (select kind,q,a,gold from gold where part='sft' order by k) to 'source.jsonl' (format json);

-- Limit repeated solutions. No test content supplies a label.
create temp table augmented as
select if(starts_with(type,'GSM'),'gsm','math') kind,query q,
strip(regexp_replace(split_part(response,'The answer is:',1),'####[^\n]*','','g')) a,
strip(split_part(response,'The answer is:',2)) gold
from 'raw/metamath.json' m
where (ends_with(type,'Rephrased') or ends_with(type,'AnsAug'))
and key_of(original_question) in (select k from gold where part='sft')
and key_of(query) not in (select k from blocked)
and len(split_part(response,'The answer is:',2)) between 1 and 192
qualify row_number() over(partition by key_of(query) order by len(response),response,query,type,original_question)<=3;
copy (select distinct * from augmented order by q,a,gold,kind) to 'variants.jsonl' (format json);

copy (select 'explain' kind,question q,answer a,'' gold from 'raw/orca.parquet'
where len(answer)<=1500 and key_of(question) not in (select k from blocked)
qualify row_number() over(partition by key_of(question) order by answer,question)=1 order by q) to 'explain.jsonl' (format json);

create temp table short as
select 'context' kind, context||chr(10)||qa(question) q,answers.text[1] a from 'raw/squad.parquet'
where hash(id)%3=0 and key_of(question) not in (select k from blocked)
union all select 'short',qa(question),choices.text[list_position(choices.label,answerKey)]
from read_parquet(['raw/easy.parquet','raw/challenge.parquet','raw/cs.parquet'],union_by_name=true)
where key_of(question) not in (select k from blocked)
union all select 'chat',messages[1].content,messages[2].content from read_parquet(['raw/instructions.parquet','raw/chat.parquet'],union_by_name=true)
where len(messages)>=2 and messages[1].role='user' and messages[2].role='assistant'
and key_of(messages[1].content) not in (select k from blocked);
copy (select kind,q,a,'' gold from short where len(a)>0 and len(q)>0 order by kind,q,a) to 'conversation.jsonl' (format json);
select part,kind,count(*) from gold group by part,kind order by part,kind;
select kind,count(*) from augmented group by kind;
select kind,count(*) from short group by kind;

-- Preserve the original practice shard and assign only previously unseen
-- questions to the second supervised pass. Use the same partition and checks.
create temp table worked as
    select filename='raw/openmath.parquet' as initial_shard, 'derivation' kind, problem q, strip(generated_solution) a, strip(expected_answer) gold
    from read_parquet(['raw/openmath.parquet','raw/openmath-1.parquet','raw/openmath-2.parquet'],filename=true)
    where len(strip(expected_answer)) between 1 and 128 and len(generated_solution) between 100 and 1024
      and not contains(generated_solution,'###') and not contains(generated_solution,repeat(chr(96),3))
      and key_of(problem) not in (select k from blocked)
      and key_of(problem) not in (select key_of(q) from augmented)
      and ((problem_source in ('gsm8k','math') and key_of(problem) in (select k from gold where part='sft'))
        or (problem_source in ('augmented_gsm8k','augmented_math') and key_of(problem) not in (select k from gold)))
    qualify row_number() over(partition by key_of(problem) order by initial_shard desc,len(generated_solution),generated_solution,problem,expected_answer)=1;
copy (select kind,q,a,gold from worked where initial_shard order by q,a) to 'steps.jsonl' (format json);
copy (select kind,q,a,gold from worked where not initial_shard
      and key_of(q) not in (select k from gold union select key_of(q) from 'explain.jsonl'
                           union select key_of(q) from 'conversation.jsonl')
      order by q,a) to 'transfer.jsonl' (format json);
copy (
    select 'context' kind, if(hash(id)%2=0,strip(fact1)||' '||strip(fact2)||chr(10),'')||qa(question) q,
           choices.text[list_position(choices.label,answerKey)] a, '' gold
    from 'raw/qasc.parquet'
    where key_of(question) not in (select k from blocked) and len(a)>0
    qualify row_number() over(partition by key_of(question) order by id)=1 order by q,a
) to 'science.jsonl' (format json);

-- Every choice is treated identically. The filter never consumes the answer key.
-- Use original question text, including the WinoGrande slot. Include filled
-- variants and HellaSwag's context without the activity label.
create temp table prompts as
select task,
  case when task in ('arc_easy','arc_challenge','piqa','sciq') then
       regexp_replace(regexp_replace(q,'^.*Question: ','','s'),'\nAnswer:$','')
       when task='hellaswag' then regexp_replace(q,'^[^:]*: ','')
       else q end body, choices from exam
union all select 'train-dev',q,choices from practice;
copy (
    select task,replace(regexp_replace(body,'\s+',' ','g'),chr(9),' ') from prompts where task!='winogrande'
    union all select 'winogrande',regexp_replace(sentence,'\s+',' ','g') from 'raw/wino-test.parquet'
    union all select task,regexp_replace(opt||' '||body,'\s+',' ','g') from prompts,unnest(choices) c(opt) where task='winogrande'
    union all select task,regexp_replace(body||' '||opt,'\s+',' ','g') from prompts,unnest(choices) c(opt)
       where task!='winogrande' and len(string_split(body,' '))<9
    union all select 'pair', stem||'|'||option_words from (
        select trim(regexp_replace(lower(body),'[^a-z0-9]+',' ','g')) stem,
               trim(regexp_replace(lower(opt),'[^a-z0-9]+',' ','g')) option_words
        from prompts,unnest(choices) c(opt) where task not in ('train-dev','winogrande')
    ) where len(string_split(stem,' '))<=2 and len(stem)>0 and len(option_words)>0
    union all select 'math-dev',regexp_replace(q,'\s+',' ','g') from 'dev.jsonl'
    order by 1,2
) to 'prompts.tsv' (format csv,header false,delimiter '\t',quote '');
-- Monitoring only, never a source of examples or gradients.
copy (select text from 'raw/wiki-dev.parquet') to 'wiki-dev.jsonl' (format json);

-- Additional development arms. Only supervised training files are eligible.
-- Original questions are partitioned before constructing competing responses.
copy (
    with candidates as (
        select question, choices.text options, list_position(choices.label,answerKey) correct
        from read_parquet(['raw/easy.parquet','raw/challenge.parquet','raw/cs.parquet','raw/qasc.parquet'],union_by_name=true)
    )
    select qa(question) q,options choices,(correct-1)::varchar a
    from candidates
    where correct is not null and len(options) between 2 and 8 and list_unique(options)=len(options)
      and key_of(question) not in (select k from blocked)
      and key_of(qa(question)) not in (select k from blocked)
    qualify row_number() over(partition by key_of(question) order by question,options,correct)=1
    order by q,choices
) to 'alternatives.jsonl' (format json);

-- History is context only. Each follow-up supervises the next assistant turn.
copy (
    select distinct list_transform(messages[1:i-1], lambda m: m.content) history, messages[i].content a
    from read_parquet(['raw/instructions.parquet','raw/chat.parquet'],union_by_name=true),
         unnest(range(4,len(messages)+1,2)) follow(i)
    where list_transform(messages[1:i], lambda m: m.role)=list_transform(range(1,i+1),lambda j: if(j%2=1,'user','assistant'))
      and list_count(list_filter(messages[1:i],lambda m: len(strip(m.content))=0))=0
    order by history,a
) to 'dialogue.jsonl' (format json);
