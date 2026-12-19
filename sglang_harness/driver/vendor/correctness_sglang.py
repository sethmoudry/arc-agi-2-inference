#!/usr/bin/env python3
"""Measure score noise and verify HiCache host reloads with native SGLang /generate."""
from __future__ import annotations
import argparse, asyncio, hashlib, json, math, time, uuid
import re
from pathlib import Path

START, IMAGE, END = 248053, 248056, 248054
LONG_PREFILL_STRESS_IDS = ('cb2d8a2c','16de56c4','dfadab01','53fb4810',
                           'a25697e4','a395ee82','247ef758','9aaea919')


def images(messages):
    found=[]
    for msg in messages:
        parts=msg.get('content')
        if not isinstance(parts,list): continue
        for part in parts:
            if part.get('type')=='image_url':
                url=(part.get('image_url') or {}).get('url')
                if not isinstance(url,str) or not url.startswith('data:image/'):
                    raise ValueError('Corpus image is not an inline data URI')
                found.append(url)
    return found


def compact(ids, media):
    out=[]; count=0; i=0
    while i<len(ids):
        if ids[i]==START and i+1<len(ids) and ids[i+1]==IMAGE:
            out.extend((START,IMAGE)); count+=1; i+=2
            while i<len(ids) and ids[i]==IMAGE: i+=1
            if i>=len(ids) or ids[i]!=END: raise ValueError('Invalid image-token span')
        elif ids[i]==IMAGE: raise ValueError('Unpaired image token')
        else: out.append(ids[i]); i+=1
    if count!=len(media): raise ValueError('Image token count differs from image data')
    return out


def gen_body(ids, media, salt, n=1):
    return {'input_ids':compact(ids,media),'image_data':media or None,'return_prompt_token_ids':True,
            'cache_salt':salt,'sampling_params':{'temperature':0,'sampling_seed':502,
            'max_new_tokens':n,'ignore_eos':True}}


def score_body(ids, media, target, salt):
    full=ids+target
    return {'input_ids':compact(full,media),'image_data':media or None,'return_prompt_token_ids':True,
            'cache_salt':salt,'return_logprob':True,'logprob_start_len':len(ids)-1,
            'top_logprobs_num':1,'sampling_params':{'temperature':0,'sampling_seed':502,'max_new_tokens':128,'ignore_eos':True}}


def parse_score(resp, prefix, target):
    if resp.get('prompt_token_ids') != prefix+target: raise ValueError('Server tokenized a different scored sequence')
    rows=(resp.get('meta_info') or {}).get('input_token_logprobs')
    if not isinstance(rows,list) or len(rows)!=len(target)+1: raise ValueError('Missing aligned input scores')
    if not isinstance(rows[0],list) or rows[0][:2] != [None,prefix[-1]]: raise ValueError('Score start is not aligned')
    vals=[]
    for tok,row in zip(target,rows[1:]):
        if not isinstance(row,list) or len(row)<2 or row[1]!=tok: raise ValueError('Score token does not match target')
        lp=row[0]
        if isinstance(lp,bool) or not isinstance(lp,(int,float)) or not math.isfinite(lp): raise ValueError('Score is not finite')
        vals.append(float(lp))
    tops=(resp.get('meta_info') or {}).get('input_top_logprobs')
    first=None
    if isinstance(tops,list) and len(tops)>1 and isinstance(tops[1],list) and tops[1]:
        if isinstance(tops[1][0],(list,tuple)) and len(tops[1][0])>1: first=tops[1][0][1]
    if not vals: raise ValueError('Empty continuation')
    return {'target_logprobs':vals,'mean_nll':-sum(vals)/len(vals),'top1_first_target':first,'tokens':len(vals)}


def host_tokens(resp):
    detail=(resp.get('meta_info') or {}).get('cached_tokens_details')
    if not isinstance(detail,dict): return None
    value=detail.get('host')
    return value if type(value) is int and value>=0 else None


def prompt_ids_sha256(ids):
    raw = json.dumps(ids, separators=(',', ':')).encode('ascii')
    return hashlib.sha256(raw).hexdigest()


def cached_tokens(resp):
    value=(resp.get('meta_info') or {}).get('cached_tokens')
    return value if type(value) is int and value>=0 else None


def case_sha256(item):
    value={key:item[key] for key in ('id','ids','media','target')}
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def attach_noise_evidence(prepared, noise_data, cases):
    """Attach flag-off evidence to scored cases and retain remaining churn rows."""
    noise_by_id={c['id']:c for c in noise_data.get('cases',[])}
    for item in prepared[:cases]:
        evidence=noise_by_id.get(item['id'])
        if evidence is None or evidence.get('case_sha256')!=case_sha256(item):
            raise ValueError(f'Missing or mismatched flag-off evidence for {item["id"]}')
        item['noise']=evidence
    return prepared


def order_case_first(prepared, case_id):
    """Move one prepared case first while retaining every other churn row."""
    if case_id is None:
        return prepared
    matches=[i for i,item in enumerate(prepared) if item.get('id')==case_id]
    if not matches:
        raise ValueError(f'Prepared case ID not found: {case_id}')
    selected=prepared[matches[0]]
    return [selected]+[item for item in prepared if item is not selected]


def select_long_prefill_stress_cases(prepared):
    """Return the eight real histories that preceded the recorded prefill OOM."""
    by_id={item.get('id'):item for item in prepared}
    missing=[case_id for case_id in LONG_PREFILL_STRESS_IDS if case_id not in by_id]
    if missing:
        raise ValueError(f'Prepared corpus is missing original OOM histories: {missing}')
    cases=[by_id[case_id] for case_id in LONG_PREFILL_STRESS_IDS]
    if any(not item.get('ids') or not item.get('media') for item in cases):
        raise ValueError('Original OOM stress histories must retain real image inputs')
    return cases


async def noise_floor(post, item, load_items):
    """Compare cold scores for one fixed sequence, alone and under concurrent load.

    The sglang SGLang source passes cache_salt into RadixKey matching and insert.
    This separates each cold request. The response must still report zero cached
    tokens, so the test fails closed if the live stack does not honor that key.
    """
    solo=await post('/generate',score_body(item['ids'],item['media'],item['target'],'noise-a-'+uuid.uuid4().hex))
    loads=[asyncio.create_task(post('/generate',gen_body(x['ids'],x['media'],'noise-load-'+uuid.uuid4().hex,64)))
                               for x in load_items[:2]]
    mixed_task=asyncio.create_task(post('/generate',score_body(item['ids'],item['media'],item['target'],'noise-b-'+uuid.uuid4().hex)))
    mixed=await mixed_task
    await asyncio.gather(*loads)
    if cached_tokens(solo)!=0 or cached_tokens(mixed)!=0:
        raise ValueError('Noise-floor score did not prove a cold prefix')
    left=parse_score(solo,item['ids'],item['target']);right=parse_score(mixed,item['ids'],item['target'])
    return {'alone':left,'mixed':right,'mean_nll_delta':abs(left['mean_nll']-right['mean_nll']),
            'alone_generated_text':(solo.get('text') or '')[:1000],
            'mixed_generated_text':(mixed.get('text') or '')[:1000],
            'alone_response':solo,'mixed_response':mixed}


def pool_tokens_from_server_info(info):
    """Read the resolved full KV pool size from /server_info."""
    found=[]
    def walk(value):
        if isinstance(value,dict):
            for key,child in value.items():
                if key=='max_total_num_tokens' and type(child) is int and child>0:
                    found.append(child)
                walk(child)
        elif isinstance(value,list):
            for child in value: walk(child)
    walk(info)
    if not found: raise ValueError('/server_info has no max_total_num_tokens field')
    distinct=set(found)
    if len(distinct)!=1: raise ValueError(f'/server_info has ambiguous max_total_num_tokens values: {sorted(distinct)}')
    return found[0]


def parse_metrics_snapshot(body):
    """Keep cache gauges and transfer counters present in the sglang stack."""
    wanted={'sglang:kv_available_tokens','sglang:kv_evictable_tokens','sglang:kv_used_tokens',
            'sglang:hicache_host_used_tokens','sglang:hicache_host_total_tokens',
            'sglang:hicache_backup_tokens_total','sglang:load_back_tokens_total'}
    result={name:[] for name in sorted(wanted)}
    for line in body.splitlines():
        if not line or line.startswith('#'): continue
        parts=line.split()
        if len(parts)<2: continue
        name=parts[0].split('{',1)[0]
        if name not in wanted: continue
        try: val=float(parts[1])
        except ValueError: continue
        result[name].append({'series':parts[0],'value':val})
    return result


def _metric_labels(series):
    if '{' not in series: return {}
    raw=series.split('{',1)[1].rsplit('}',1)[0]
    return dict(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"',raw))


def resolve_pool_capacity(info, metrics_body):
    """Resolve scheduler KV capacity in its virtual token space.

    Prefer the unified scheduler gauges. Server-info token capacity is valid
    only for DCP=1; under DCP its pool row count is physical, not virtual.
    """
    names=('sglang:kv_available_tokens','sglang:kv_evictable_tokens','sglang:kv_used_tokens')
    gauges=parse_metrics_snapshot(metrics_body or '')
    selected={};label_sets={}
    for name in names:
        rows=[]
        for row in gauges[name]:
            labels=_metric_labels(row['series'])
            if labels.get('engine_type')=='unified' and labels.get('tp_rank')=='0':
                rows.append((labels,row))
        selected[name]=rows
    counts=[len(selected[name]) for name in names]
    try: info_tokens=pool_tokens_from_server_info(info)
    except ValueError: info_tokens=None
    dcp_size=info.get('dcp_size') if isinstance(info,dict) else None
    if counts==[0,0,0]:
        if dcp_size!=1 or info_tokens is None:
            raise ValueError('No unique unified tp_rank=0 KV gauges; server-info fallback requires DCP=1 and an unambiguous pool size')
        return {'tokens':info_tokens,'source':'server_info_non_dcp_fallback',
                'dcp_size':1,'server_info_tokens':info_tokens,
                'metric_values':None,'metric_labels':None}
    if counts!=[1,1,1]:
        raise ValueError(f'KV capacity metrics are incomplete or ambiguous for unified tp_rank=0: counts={counts}')
    values={};
    for name in names:
        labels,row=selected[name][0]
        label_sets[name]=labels
        value=row['value']
        if not math.isfinite(value) or value<0 or not value.is_integer():
            raise ValueError(f'Invalid token gauge {name}={value!r}')
        values[name]=int(value)
    normalized={tuple(sorted(labels.items())) for labels in label_sets.values()}
    if len(normalized)!=1:
        raise ValueError('KV capacity gauges use different labels; refusing to mix series')
    tokens=sum(values.values())
    if dcp_size==1 and info_tokens is not None and tokens!=info_tokens:
        raise ValueError(f'Non-DCP scheduler capacity {tokens} disagrees with server-info capacity {info_tokens}')
    if not isinstance(dcp_size,int) or dcp_size<1:
        raise ValueError(f'Invalid /server_info dcp_size: {dcp_size!r}')
    return {'tokens':tokens,'source':'scheduler_metrics_virtual_capacity',
            'dcp_size':dcp_size,'server_info_tokens':info_tokens,
            'metric_values':values,'metric_labels':next(iter(normalized))}


async def host_reload(post, get, item, churn_items, case_index, pool_tokens, out, reset_cache=None):
    """Prime one target, add ~one KV pool of distinct histories, then test once."""
    required_tokens=pool_tokens
    selected=select_churn_histories(churn_items,required_tokens)
    planned_tokens=sum(len(x['ids']) for x in selected)
    attempts=[]
    cache_reset=await reset_cache() if reset_cache is not None else None
    before=parse_metrics_snapshot(await get('/metrics'))
    await post('/generate',gen_body(item['ids'],item['media'],None,1))
    used_tokens=0
    for prefix_no,other in enumerate(selected):
        used_tokens+=len(other['ids'])
        print(json.dumps({'stage':'host_churn_prefix','case':case_index,'prefix':prefix_no,
                          'history_id':other['id'],'context_tokens':len(other['ids']),
                          'cumulative_tokens':used_tokens,'required_tokens':required_tokens},
                         separators=(',',':')),flush=True)
        await post('/generate',gen_body(other['ids'],other['media'],
                                        f'churn-{case_index}-{prefix_no}-{uuid.uuid4().hex}',64))
    pressure={'required_churn_tokens':required_tokens,'planned_churn_tokens':planned_tokens,
              'actual_input_tokens':used_tokens,'churn_input_tokens':used_tokens,
              'churn_prefixes':len(selected),
              'overrun_tokens':max(0,used_tokens-required_tokens),
              'selected_history_ids':[x['id'] for x in selected]}
    if used_tokens<required_tokens:
        evidence={'status':'CHURN_VOLUME_SHORT','cache_reset':cache_reset,**pressure,'metrics_before':before,
                  'metrics_after_churn':parse_metrics_snapshot(await get('/metrics'))}
        with (out/f'case_{case_index}_host_attempt_0.json').open('w') as f: json.dump(evidence,f)
        return {'host_response':None,'cold_response':None,'host_score':None,'cold_score':None,
                'host_tier_tokens':None,'mean_nll_delta':None,'first_generated_token_agrees':False,
                'post_continuation_output_ids_agree':None,'attempts':[evidence],**pressure,
                'cache_reset':cache_reset,
                'host_gauge_evidence':None}
    await asyncio.sleep(2)
    after_backup=parse_metrics_snapshot(await get('/metrics'))
    host=await post('/generate',score_body(item['ids'],item['media'],item['target'],None))
    host_gauge=host_tokens(host)
    after_score=parse_metrics_snapshot(await get('/metrics'))
    host_result={'host_tier_tokens':host_gauge,'score_response':host,'cache_reset':cache_reset,**pressure,
                 'metrics_before':before,'metrics_after_backup':after_backup,
                 'metrics_after_score':after_score}
    attempts.append({k:v for k,v in host_result.items() if k!='score_response'})
    print(json.dumps({'stage':'host_churn','case':case_index,'attempt':0,
                      **attempts[-1]},separators=(',',':')),flush=True)
    with (out/f'case_{case_index}_host_attempt_0.json').open('w') as f: json.dump(host_result,f)
    if not host_gauge:
        return {'host_response':host,'cold_response':None,'host_score':None,'cold_score':None,
                'host_tier_tokens':host_gauge,'mean_nll_delta':None,
                'first_generated_token_agrees':False,'post_continuation_output_ids_agree':None,
                'attempts':attempts,**pressure,'cache_reset':cache_reset,'host_gauge_evidence':{
                    'cached_tokens_details':(host.get('meta_info') or {}).get('cached_tokens_details'),
                    'metrics_after_backup':after_backup,'metrics_after_score':after_score}}
    cold=await post('/generate',score_body(item['ids'],item['media'],item['target'],'cold-'+uuid.uuid4().hex))
    if cached_tokens(cold)!=0: raise ValueError('Cold comparison score did not prove a cold prefix')
    hs=parse_score(host,item['ids'],item['target']);cs=parse_score(cold,item['ids'],item['target'])
    hout=host.get('output_ids') or [];cout=cold.get('output_ids') or []
    forced_top1_agrees=(hs['top1_first_target'] is not None and
                        hs['top1_first_target']==cs['top1_first_target']==item['target'][0])
    first_free_agrees=bool(hout and cout and hout[0]==cout[0])
    first_two_free_agree=bool(len(hout)>=2 and len(cout)>=2 and hout[:2]==cout[:2])
    return {'host_response':host,'cold_response':cold,'host_score':hs,'cold_score':cs,
            'host_tier_tokens':host_tokens(host),'mean_nll_delta':abs(hs['mean_nll']-cs['mean_nll']),
            'first_generated_token_agrees':first_free_agrees,
            'forced_first_target_top1_agrees':forced_top1_agrees,
            'post_continuation_output_ids_agree':first_free_agrees,
            'first_two_generated_tokens_agree':first_two_free_agree,
            'attempts':attempts,**pressure,'cache_reset':cache_reset,
            'host_gauge_evidence':{'cached_tokens_details':(host.get('meta_info') or {}).get('cached_tokens_details'),
                                   'metrics_after_backup':after_backup,'metrics_after_score':after_score}}


async def shared_host_reload(post, get, items, churn_items, pool_tokens, out,
                             reset_cache=None, parallel_score_checks=False):
    """Prime all score prefixes, churn once, then prove each host reload."""
    selected = select_churn_histories(churn_items, pool_tokens)
    planned_tokens = sum(len(x['ids']) for x in selected)
    cache_reset = await reset_cache() if reset_cache is not None else None
    before = parse_metrics_snapshot(await get('/metrics'))
    for i, item in enumerate(items):
        await post('/generate', gen_body(item['ids'], item['media'], None, 1))
        print(json.dumps({'stage': 'host_prime', 'case': i, 'id': item['id'],
                          'context_tokens': len(item['ids'])}, separators=(',', ':')), flush=True)
    used_tokens = 0
    preload_receipt = {'schema': 'sglang.shared_host_preloads.v1',
                       'kv_pool_tokens': pool_tokens, 'preloads': []}
    preload_path = out / 'shared_preloads.json'
    for prefix_no, other in enumerate(selected):
        used_tokens += len(other['ids'])
        print(json.dumps({'stage': 'host_churn_prefix', 'case': 'shared',
                          'prefix': prefix_no, 'history_id': other['id'],
                          'context_tokens': len(other['ids']),
                          'cumulative_tokens': used_tokens,
                          'required_tokens': pool_tokens}, separators=(',', ':')), flush=True)
        cache_salt = f'shared-churn-{prefix_no}-{uuid.uuid4().hex}'
        await post('/generate', gen_body(other['ids'], other['media'], cache_salt, 1))
        preload_receipt['preloads'].append({
            'prompt_ids_sha256': prompt_ids_sha256(other['ids']),
            'cache_salt': cache_salt})
        preload_path.write_text(json.dumps(preload_receipt, separators=(',', ':')) + '\n')
    pressure = {'required_churn_tokens': pool_tokens,
                'planned_churn_tokens': planned_tokens,
                'actual_input_tokens': used_tokens,
                'churn_completion_token_limit': 1,
                'churn_input_tokens': used_tokens,
                'churn_prefixes': len(selected),
                'overrun_tokens': max(0, used_tokens - pool_tokens),
                'selected_history_ids': [x['id'] for x in selected],
                'shared_host_churn': True,
                'shared_preloads_path': str(preload_path)}
    if used_tokens < pool_tokens:
        evidence = {'status': 'CHURN_VOLUME_SHORT', 'cache_reset': cache_reset,
                    **pressure, 'metrics_after_churn': parse_metrics_snapshot(await get('/metrics'))}
        results = []
        for i, _item in enumerate(items):
            with (out / f'case_{i}_host_attempt_0.json').open('w') as f:
                json.dump(evidence, f)
            results.append({'host_response': None, 'cold_response': None,
                            'host_score': None, 'cold_score': None,
                            'host_tier_tokens': None, 'mean_nll_delta': None,
                            'first_generated_token_agrees': False,
                            'post_continuation_output_ids_agree': None,
                            'attempts': [evidence], **pressure,
                            'cache_reset': cache_reset, 'host_gauge_evidence': None})
        return results
    await asyncio.sleep(2)
    after_backup = parse_metrics_snapshot(await get('/metrics'))
    async def score_item(i, item, host=None):
        if host is None:
            host = await post('/generate', score_body(item['ids'], item['media'], item['target'], None))
        host_gauge = host_tokens(host)
        after_score = parse_metrics_snapshot(await get('/metrics'))
        host_result = {'host_tier_tokens': host_gauge, 'score_response': host,
                       'cache_reset': cache_reset, **pressure,
                       'metrics_before': before, 'metrics_after_backup': after_backup,
                       'metrics_after_score': after_score}
        attempt = {k: v for k, v in host_result.items() if k != 'score_response'}
        print(json.dumps({'stage': 'host_churn', 'case': i, 'attempt': 0, **attempt},
                         separators=(',', ':')), flush=True)
        with (out / f'case_{i}_host_attempt_0.json').open('w') as f:
            json.dump(host_result, f)
        cold = await post('/generate', score_body(
            item['ids'], item['media'], item['target'], 'shared-cold-' + uuid.uuid4().hex))
        if cached_tokens(cold) != 0:
            raise ValueError('Cold comparison score did not prove a cold prefix')
        hs = parse_score(host, item['ids'], item['target'])
        cs = parse_score(cold, item['ids'], item['target'])
        hout, cout = host.get('output_ids') or [], cold.get('output_ids') or []
        free_agrees = bool(hout and cout and hout[0] == cout[0])
        top1 = hs['top1_first_target']
        comparison = {
            'host_response': host, 'cold_response': cold,
            'host_score': hs, 'cold_score': cs,
            'host_tier_tokens': host_gauge,
            'mean_nll_delta': abs(hs['mean_nll'] - cs['mean_nll']),
            'first_generated_token_agrees': free_agrees,
            'forced_first_target_top1_agrees': (
                top1 is not None and top1 == cs['top1_first_target'] == item['target'][0]),
            'post_continuation_output_ids_agree': free_agrees,
            'first_two_generated_tokens_agree': bool(
                len(hout) >= 2 and len(cout) >= 2 and hout[:2] == cout[:2]),
            'attempts': [attempt], **pressure, 'cache_reset': cache_reset,
            'host_gauge_evidence': {
                'cached_tokens_details': (host.get('meta_info') or {}).get('cached_tokens_details'),
                'metrics_after_backup': after_backup, 'metrics_after_score': after_score}}
        return comparison

    if parallel_score_checks:
        # Finish all host reloads before cold requests can add cache pressure.
        slots = asyncio.Semaphore(3)
        async def load_host(item):
            async with slots:
                return await post('/generate', score_body(
                    item['ids'], item['media'], item['target'], None))
        hosts = await asyncio.gather(*(load_host(item) for item in items))
        async def check_item(i, item, host):
            async with slots:
                return await score_item(i, item, host)
        return await asyncio.gather(*(
            check_item(i, item, host) for i, (item, host) in enumerate(zip(items, hosts))))
    return [await score_item(i, item) for i, item in enumerate(items)]


def select_churn_histories(churn_items, required_tokens):
    """Pick largest histories that fit remaining pressure; then smallest overrun."""
    remaining=list(churn_items); selected=[]; used=0
    while used<required_tokens and remaining:
        fitting=[item for item in remaining if len(item['ids'])<=required_tokens-used]
        if fitting:
            chosen=max(fitting,key=lambda item:len(item['ids']))
        else:
            chosen=min(remaining,key=lambda item:len(item['ids']))
        selected.append(chosen);remaining.remove(chosen);used+=len(chosen['ids'])
    return selected


def host_gate(comparison, shared_noise_floor, generated_text):
    """Apply the numeric and first-token gates only after a host hit is proven."""
    hit=comparison.get('host_tier_tokens')
    if hit is None or hit<=0:
        return {'status':'INCOMPLETE','score_gate':None,'host_hit_proven':False,
                'gate_noise_floor':shared_noise_floor,
                'noise_floor_epsilon':1e-7 if shared_noise_floor==0 else 0.0,
                'threshold_nll_delta':max(2*shared_noise_floor,1e-7)}
    threshold=max(2*shared_noise_floor,1e-7)
    score_ok=comparison['mean_nll_delta']<=threshold
    token_ok=comparison['first_generated_token_agrees'] is True
    text_ok=bool((generated_text or '').strip())
    return {'status':'PASS' if score_ok and token_ok and text_ok else 'FAIL',
            'score_gate':score_ok,'host_hit_proven':True,'threshold_nll_delta':threshold,
            'gate_noise_floor':shared_noise_floor,
            'noise_floor_epsilon':1e-7 if shared_noise_floor==0 else 0.0,
            'first_generated_token_agrees':token_ok,'generated_text_present':text_ok}


def compare_gate(comparison, shared_noise_floor):
    """Compare a cold score to both saved flag-off batch conditions."""
    threshold=max(2*shared_noise_floor,1e-7)
    score_ok=all(delta<=threshold for delta in comparison['saved_score_deltas'].values())
    token_ok=comparison['first_generated_token_agrees'] is True
    text_ok=bool((comparison.get('generated_text') or '').strip())
    return {'status':'PASS' if score_ok and token_ok and text_ok else 'FAIL',
            'score_gate':score_ok,'first_generated_token_gate':token_ok,'generated_text_present':text_ok,
            'text_review_required':True,'gate_noise_floor':shared_noise_floor,
            'noise_floor_epsilon':1e-7 if shared_noise_floor==0 else 0.0,
            'threshold_nll_delta':threshold}


def saved_noise_output_ids(noise_data, item, noise_dir):
    """Read raw flag-off free-generation IDs for one saved noise case."""
    index=next((i for i,case in enumerate(noise_data.get('cases',[])) if case.get('id')==item['id']),None)
    if index is None:
        raise ValueError(f'No flag-off generation evidence for {item["id"]}')
    result={}
    for label in ('alone','mixed'):
        path=Path(noise_dir)/f'case_{index}_noise_{label}_response.json'
        raw=json.loads(path.read_text())
        ids=raw.get('output_ids')
        if not isinstance(ids,list) or not ids:
            raise ValueError(f'Saved {label} response has no generated output IDs')
        result[label]=ids
    return result


def review_host_result(source_path, prepared_path, out_path):
    """Re-score saved host evidence under the free-output-token gate."""
    source_path=Path(source_path); prepared_path=Path(prepared_path); out_path=Path(out_path)
    source_bytes=source_path.read_bytes(); source=json.loads(source_bytes)
    prepared=json.loads(prepared_path.read_text())['cases']
    by_id={item['id']:item for item in prepared}
    floor=(source.get('noise_floor') or {}).get('max_cold_batch_composition_delta',
           (source.get('noise_floor') or {}).get('gate_noise_floor'))
    if isinstance(floor,bool) or not isinstance(floor,(int,float)) or not math.isfinite(floor) or floor<0:
        raise ValueError('Source result has no valid shared noise floor')
    reviews=[]
    for i,old in enumerate(source.get('cases',[])):
        item=by_id.get(old.get('id'))
        host_path=source_path.parent/f'case_{i}_host_response.json'
        cold_path=source_path.parent/f'case_{i}_cold_response.json'
        if item is None or not host_path.exists() or not cold_path.exists():
            reviews.append({'id':old.get('id'),'status':'INCOMPLETE',
                            'reason':'Prepared case or saved host/cold raw response is missing',
                            'original_case':old})
            continue
        host=json.loads(host_path.read_text()); cold=json.loads(cold_path.read_text())
        hs=parse_score(host,item['ids'],item['target']); cs=parse_score(cold,item['ids'],item['target'])
        hout=host.get('output_ids') or []; cout=cold.get('output_ids') or []
        first_free_agrees=bool(hout and cout and hout[0]==cout[0])
        first_two_agree=bool(len(hout)>=2 and len(cout)>=2 and hout[:2]==cout[:2])
        forced_top1_agrees=(hs['top1_first_target'] is not None and
                            hs['top1_first_target']==cs['top1_first_target']==item['target'][0])
        old_host_top1=(old.get('host_score') or {}).get('top1_first_target')
        old_cold_top1=(old.get('cold_score') or {}).get('top1_first_target')
        original_forced_top1_agrees=(old_host_top1 is not None and
                                     old_host_top1==old_cold_top1==item['target'][0])
        delta=abs(hs['mean_nll']-cs['mean_nll'])
        comparison={'host_tier_tokens':host_tokens(host),'mean_nll_delta':delta,
                    'first_generated_token_agrees':first_free_agrees}
        gate=host_gate(comparison,float(floor),host.get('text') or '')
        reviews.append({'id':old.get('id'),'case_sha256':case_sha256(item),
                        'host_tier_tokens':host_tokens(host),'host_mean_nll':hs['mean_nll'],
                        'cold_mean_nll':cs['mean_nll'],'mean_nll_delta':delta,
                        'gate_noise_floor':float(floor),'score_gate_threshold':gate['threshold_nll_delta'],
                        'first_generated_token_agrees':first_free_agrees,
                        'first_two_generated_tokens_agree':first_two_agree,
                        'forced_first_target_top1_agrees':forced_top1_agrees,
                        'forced_target_top1_host':hs['top1_first_target'],
                        'forced_target_top1_cold':cs['top1_first_target'],
                        'host_generated_text':(host.get('text') or '')[:1000],
                        'cold_generated_text':(cold.get('text') or '')[:1000],
                        'text_review_required':True,'status':gate['status'],
                        'original_status':old.get('status'),
                        'original_first_generated_token_gate':old.get('first_generated_token_agrees'),
                        'original_gate_interpretation':'legacy first-generated field used the forced-token argmax',
                        'original_forced_first_target_top1_agrees':original_forced_top1_agrees,
                        'original_forced_target_top1_host':old_host_top1,
                        'original_forced_target_top1_cold':old_cold_top1})
    out_path.mkdir(parents=True,exist_ok=False)
    statuses=[c['status'] for c in reviews]
    result={'schema':'sglang-host-review-v1','stage':'review-host',
            'source_result':str(source_path),'source_result_sha256':hashlib.sha256(source_bytes).hexdigest(),
            'prepared_cases':str(prepared_path),'gate_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'gate_rule':'mean NLL delta <= 2x shared cold noise floor; first free output token agrees; non-empty generated text for review',
            'noise_floor':float(floor),'status':'PASS' if reviews and all(s=='PASS' for s in statuses)
                     else ('FAIL' if 'FAIL' in statuses else 'INCOMPLETE'),
            'cases':reviews}
    (out_path/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def compare_scores(new_score, saved_scores):
    """Return NLL and token-level differences against saved alone/mixed scores."""
    new_tokens=new_score['target_logprobs']
    deltas={}; token_stats={}
    for name,saved in saved_scores.items():
        old_tokens=saved.get('target_logprobs')
        if not isinstance(old_tokens,list) or len(old_tokens)!=len(new_tokens):
            raise ValueError(f'Saved {name} token scores are missing or misaligned')
        per_token=[abs(float(a)-float(b)) for a,b in zip(new_tokens,old_tokens)]
        deltas[name]=abs(new_score['mean_nll']-float(saved['mean_nll']))
        token_stats[name]={'mean_abs_logprob_delta':sum(per_token)/len(per_token),
                           'max_abs_logprob_delta':max(per_token)}
    return {'saved_score_deltas':deltas,'per_token_logprob_deltas':token_stats}


async def run(a):
    import aiohttp
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); deadline=started+a.timeout
    result={'schema':'sglang-sglang-correctness-v1','status':'INCOMPLETE','cases':[],
            'stage':a.stage,'case_id':a.case_id,
            'cache_mode_expectation':{'noise':'cold score requests use unique cache_salt; HiCache is server-configured',
                                      'host':'HiCache ON','all':'same live server for both stages',
                                      'compare':'flag-off evidence compared with cold requests on the current server'}[a.stage],
            'eviction_method':'real long-history request churn; no selective eviction endpoint in this stack',
            'cache_reset_policy':'wait for zero running and queued requests, then POST /flush_cache before each host case; reset is not evidence of a host hit'}
    async with aiohttp.ClientSession() as session:
        async def post(path,body):
            left=deadline-time.monotonic()
            if left<=0: raise TimeoutError('Probe deadline passed')
            async with session.post(a.endpoint.rstrip('/')+path,json=body,timeout=aiohttp.ClientTimeout(total=min(left,180))) as r:
                raw=await r.text()
                if r.status>=400: raise RuntimeError(f'{path} HTTP {r.status}: {raw[:300]}')
                return json.loads(raw)
        async def get(path):
            left=deadline-time.monotonic()
            if left<=0: raise TimeoutError('Probe deadline passed')
            async with session.get(a.endpoint.rstrip('/')+path,timeout=aiohttp.ClientTimeout(total=min(left,60))) as r:
                raw=await r.text()
                if r.status>=400: raise RuntimeError(f'{path} HTTP {r.status}: {raw[:300]}')
                return raw if path=='/metrics' else json.loads(raw)
        async def render(msgs):
            obj={'model':a.model,'messages':msgs,'seed':502,'temperature':0,'max_tokens':1,
                 'stream':False,'chat_template_kwargs':{'enable_thinking':True,'preserve_thinking':True,'reasoning_effort':'xhigh'}}
            return await post('/v1/chat/completions/render',obj)
        async def reset_cache():
            # Reuse the replay harness reset: wait for zero running and queued
            # requests, then call the native POST /flush_cache endpoint.
            import replay_sglang
            return await asyncio.to_thread(replay_sglang.drain_and_flush,a.endpoint)
        if a.stage in ('host','compare'):
            prepared_data=json.loads(Path(a.prepared).read_text())
            if not isinstance(prepared_data.get('cases'),list): raise ValueError('Prepared cases file has no cases list')
            prepared=prepared_data['cases']
            noise_data=json.loads(Path(a.noise_result).read_text())
            prepared=order_case_first(prepared,a.case_id)
            prepared=attach_noise_evidence(prepared,noise_data,a.cases)
            result['noise_source']=str(Path(a.noise_result))
            result['smoke']=noise_data.get('smoke',{})
            measured_floor=(noise_data.get('noise_floor') or {}).get('max_cold_batch_composition_delta')
            if isinstance(measured_floor,bool) or not isinstance(measured_floor,(int,float)) or not math.isfinite(measured_floor) or measured_floor<0:
                raise ValueError('Noise result has no valid shared cold-score floor')
            gate_noise_floor=float(measured_floor)
            if a.stage=='compare':
                for i,item in enumerate(prepared[:a.cases]):
                    print(json.dumps({'stage':'compare_case','case':i,'id':item['id']},separators=(',',':')),flush=True)
                    response=await post('/generate',score_body(item['ids'],item['media'],item['target'],
                                                                 'compare-'+uuid.uuid4().hex))
                    if cached_tokens(response)!=0:
                        raise ValueError(f'Compare score for {item["id"]} did not prove a cold prefix')
                    parsed=parse_score(response,item['ids'],item['target'])
                    saved={'alone':item['noise']['alone'],'mixed':item['noise']['mixed']}
                    numeric=compare_scores(parsed,saved)
                    saved_output_ids=saved_noise_output_ids(noise_data,item,Path(a.noise_result).parent)
                    output_ids=response.get('output_ids') or []
                    first_agrees=bool(output_ids and all(ids[0]==output_ids[0]
                                                           for ids in saved_output_ids.values()))
                    first_two_agree=bool(len(output_ids)>=2 and all(len(ids)>=2 and ids[:2]==output_ids[:2]
                                                                      for ids in saved_output_ids.values()))
                    forced_top1_agrees=(parsed['top1_first_target'] is not None and
                                        parsed['top1_first_target']==item['target'][0])
                    comparison={**numeric,'first_generated_token_agrees':first_agrees,
                                'generated_text':response.get('text') or ''}
                    gate=compare_gate(comparison,gate_noise_floor)
                    entry={'id':item['id'],'case_sha256':item['case_sha256'],
                           'context_tokens':len(item['ids']),'continuation_tokens':len(item['target']),
                           'mean_nll':parsed['mean_nll'],'target_logprobs':parsed['target_logprobs'],
                           'saved_flag_off_mean_nll':{'alone':saved['alone']['mean_nll'],
                                                     'mixed':saved['mixed']['mean_nll']},
                           'saved_score_deltas':numeric['saved_score_deltas'],
                           'per_token_logprob_deltas':numeric['per_token_logprob_deltas'],
                           'top1_first_target':parsed['top1_first_target'],
                           'forced_first_target_top1_agrees':forced_top1_agrees,
                           'first_generated_token_agrees':first_agrees,
                           'first_two_generated_tokens_agree':first_two_agree,
                           'cached_tokens':cached_tokens(response),
                           'gate_noise_floor':gate_noise_floor,
                           'score_gate_threshold':gate['threshold_nll_delta'],
                           'generated_text':(response.get('text') or '')[:1000],
                           'text_review_required':True,'status':gate['status']}
                    result['cases'].append(entry)
                    with (out/f'case_{i}_compare_response.json').open('w') as f: json.dump(response,f)
                statuses=[c['status'] for c in result['cases']]
                result.update(status='PASS' if len(statuses)==a.cases and all(s=='PASS' for s in statuses)
                              else ('FAIL' if 'FAIL' in statuses else 'INCOMPLETE'),
                              noise_floor={'max_cold_batch_composition_delta':gate_noise_floor,
                                           'gate_rule':'each NLL delta versus saved alone and mixed scores must be at most 2x the shared flag-off floor',
                                           'gate_epsilon':1e-7 if gate_noise_floor==0 else 0.0},
                              elapsed_s=time.monotonic()-started)
                with (out/'result.json').open('w') as f: json.dump(result,f,indent=2)
                return result
            server_info=await get('/server_info')
            pool_capacity=resolve_pool_capacity(server_info,await get('/metrics'))
            pool_tokens=pool_capacity['tokens']
            result['kv_pool_capacity']=pool_capacity
            result['kv_pool_tokens']=pool_tokens
            print(json.dumps({'stage':'host_pool','kv_pool_tokens':pool_tokens,
                              'capacity_source':pool_capacity['source']},separators=(',',':')),flush=True)
            if a.shared_host_churn:
                result['eviction_method'] = (
                    'one shared real long-history churn wave after priming all scored prefixes; '
                    'no selective eviction endpoint in this stack')
        else:
            lines=[json.loads(s) for s in Path(a.histories).read_text().splitlines() if s.strip()]
            if a.stage=='all':
                server_info=await get('/server_info')
                pool_capacity=resolve_pool_capacity(server_info,await get('/metrics'))
                pool_tokens=pool_capacity['tokens']
                result['kv_pool_capacity']=pool_capacity
                result['kv_pool_tokens']=pool_tokens
            needed=a.cases+a.churn;prepared=[];seen_ids=set()
            print(json.dumps({'stage':'render_start','needed_histories':needed,'corpus_rows':len(lines)},separators=(',',':')),flush=True)
            for row_i,row in enumerate(lines):
                msgs=row.get('final_request_messages') or row.get('messages')
                if not isinstance(msgs,list): continue
                history_id=row.get('task_id',row.get('id','unknown'))
                if history_id in seen_ids: continue
                print(json.dumps({'stage':'render','row':row_i,'id':history_id},separators=(',',':')),flush=True)
                try:
                    rendered=await render(msgs); ids=rendered.get('token_ids')
                    if not isinstance(ids,list) or not ids: raise ValueError('Render gave no token IDs')
                    if not a.min_context<=len(ids)<=a.max_context-a.continuation_tokens:
                        print(json.dumps({'stage':'render_skip','id':history_id,'context_tokens':len(ids)},separators=(',',':')),flush=True)
                        continue
                    med=images(msgs)
                    prepared.append({'id':history_id,'ids':ids,'media':med})
                    seen_ids.add(history_id)
                    print(json.dumps({'stage':'render_ok','id':history_id,'context_tokens':len(ids),
                                      'image_count':len(med),'selected':len(prepared),'needed':needed},separators=(',',':')),flush=True)
                except Exception as exc:
                    print(json.dumps({'stage':'render_skip','id':history_id,'error':type(exc).__name__,
                                      'reason':str(exc)[:160]},separators=(',',':')),flush=True)
                    continue
                if len(prepared)>=needed: break
            if len(prepared)<needed: raise ValueError(f'Corpus has only {len(prepared)} valid histories; need {needed}')
            text_render=await render([{'role':'user','content':'Reply with OK.'}])
            text_ids=text_render.get('token_ids')
            if not isinstance(text_ids,list) or not text_ids: raise ValueError('Text smoke render failed')
            text_smoke=await post('/generate',gen_body(text_ids,[],'text-smoke-'+uuid.uuid4().hex,2))
            if not isinstance(text_smoke.get('output_ids'),list) or not text_smoke['output_ids']:
                raise ValueError('Text smoke generation failed')
            result['smoke']={'text':{'prompt_tokens':len(text_ids),'output_ids':text_smoke['output_ids'],
                                    'text':text_smoke.get('text','')[:200]}}
            for i,item in enumerate(prepared[:a.cases]):
                print(json.dumps({'stage':'fixed_continuation','case':i,'id':item['id'],
                                  'context_tokens':len(item['ids'])},separators=(',',':')),flush=True)
                g=await post('/generate',gen_body(item['ids'],item['media'],None,a.continuation_tokens))
                target=g.get('output_ids')
                if not isinstance(target,list) or len(target)<2: raise ValueError('Could not create a fixed continuation')
                if len(item['ids'])+len(target)>a.max_context: raise ValueError('Continuation would exceed context limit')
                item['target']=target[:a.continuation_tokens]
                item['first_generated_token']=item['target'][0]
                item['case_sha256']=case_sha256(item)
                if i==0:
                    result['smoke']['image']={'history_id':item['id'],'image_count':len(item['media']),
                                              'output_ids':item['target'][:2],'text':g.get('text','')[:200]}
                await post('/generate',gen_body(item['ids'],item['media'],None,1))
            # Save every exact score input so a later HiCache-on run uses the same sequence.
            with (out/'prepared_cases.json').open('w') as f:
                json.dump({'schema':'sglang-prepared-v1','cases':prepared},f)
            floors=[]
            for i,item in enumerate(prepared[:a.cases]):
                print(json.dumps({'stage':'noise_case','case':i,'id':item['id']},separators=(',',':')),flush=True)
                item['noise']=await noise_floor(post,item,prepared[a.cases:])
                floors.append(item['noise']['mean_nll_delta'])
                for label in ('alone','mixed'):
                    with (out/f'case_{i}_noise_{label}_response.json').open('w') as f:
                        json.dump(item['noise'][f'{label}_response'],f)
                item['noise'].pop('alone_response');item['noise'].pop('mixed_response')
            floor=max(floors) if floors else 0.0
            gate_noise_floor=floor
            noise_result={'schema':'sglang-noise-v1','status':'PASS','cases':[
                {'id':x['id'],'case_sha256':x['case_sha256'],'mean_nll_delta':x['noise']['mean_nll_delta'],
                 'alone':x['noise']['alone'],'mixed':x['noise']['mixed'],
                 'alone_generated_text':x['noise']['alone_generated_text'],
                 'mixed_generated_text':x['noise']['mixed_generated_text']} for x in prepared[:a.cases]],
                'noise_floor':{'max_cold_batch_composition_delta':floor,'case_deltas':floors,
                               'gate_rule':'threshold is 2x the maximum cold batch-composition delta across all measured cases',
                               'gate_epsilon':1e-7 if floor==0 else 0.0},'smoke':result['smoke']}
            with (out/a.noise_result_name).open('w') as f: json.dump(noise_result,f,indent=2)
            if a.stage=='noise':
                result.update(status='PASS',cases=noise_result['cases'],noise_floor=noise_result['noise_floor'],
                              elapsed_s=time.monotonic()-started)
                with (out/'result.json').open('w') as f: json.dump(result,f,indent=2)
                return result
        shared_comparisons = None
        if a.stage == 'host' and a.shared_host_churn:
            shared_comparisons = await shared_host_reload(
                post, get, prepared[:a.cases], prepared[a.cases:], pool_tokens, out, reset_cache,
                parallel_score_checks=getattr(a, "parallel_score_checks", False))
        for i,item in enumerate(prepared[:a.cases]):
            print(json.dumps({'stage':'host_case','case':i,'id':item['id'],
                              'kv_pool_tokens':pool_tokens},separators=(',',':')),flush=True)
            comparison=(shared_comparisons[i] if shared_comparisons is not None else
                        await host_reload(post,get,item,prepared[a.cases:],i,pool_tokens,out,reset_cache))
            host=comparison['host_response'];cold=comparison['cold_response']
            if host is None or cold is None:
                result['cases'].append({'id':item['id'],'context_tokens':len(item['ids']),
                    'host_tier_tokens':comparison.get('host_tier_tokens'),'status':'INCOMPLETE',
                    'reason':'One controlled host reload did not prove a host-tier hit',
                    'host_generated_text':((host or {}).get('text') or '')[:1000],
                    'noise_floor_delta':item['noise']['mean_nll_delta'],
                    'gate_noise_floor':gate_noise_floor,
                    'noise_floor_epsilon':1e-7 if gate_noise_floor==0 else 0.0,
                    'kv_pool_tokens':pool_tokens,'required_churn_tokens':comparison.get('required_churn_tokens'),
                    'churn_prefixes':comparison.get('churn_prefixes',0),
                    'churn_input_tokens':comparison.get('churn_input_tokens',0),
                    'planned_churn_tokens':comparison.get('planned_churn_tokens'),
                    'overrun_tokens':comparison.get('overrun_tokens'),
                    'selected_history_ids':comparison.get('selected_history_ids'),
                    'cache_reset':comparison.get('cache_reset'),
                    'host_gauge_evidence':comparison.get('host_gauge_evidence'),
                    'host_attempts':comparison.get('attempts',[])})
                continue
            hs=comparison['host_score'];cs=comparison['cold_score']
            ht=comparison['host_tier_tokens'];delta=comparison['mean_nll_delta']
            first_agrees=comparison['first_generated_token_agrees']
            hosttext=(host.get('text') or '').strip()
            gate=host_gate(comparison,gate_noise_floor,hosttext)
            r={'id':item['id'],'context_tokens':len(item['ids']),'continuation_tokens':len(item['target']),
               'first_supplied_target_token_id':item['target'][0],
               'first_free_generated_token_host_id':(host.get('output_ids') or [None])[0],
               'first_free_generated_token_cold_id':(cold.get('output_ids') or [None])[0],
               'host_tier_tokens':ht,
               'host_score':hs,'cold_score':cs,'mean_nll_delta':delta,'noise_floor_delta':item['noise']['mean_nll_delta'],
               'host_generated_text':(host.get('text') or '')[:1000],
               'cold_generated_text':(cold.get('text') or '')[:1000],
               'gate_noise_floor':gate_noise_floor,'noise_floor_epsilon':gate['noise_floor_epsilon'],
               'first_generated_token_agrees':first_agrees,
               'forced_first_target_top1_agrees':comparison['forced_first_target_top1_agrees'],
               'post_continuation_output_ids_agree':comparison['post_continuation_output_ids_agree'],
               'first_two_generated_tokens_agree':comparison['first_two_generated_tokens_agree'],
               'kv_pool_tokens':pool_tokens,'required_churn_tokens':comparison['required_churn_tokens'],
               'churn_prefixes':comparison['churn_prefixes'],'churn_input_tokens':comparison['churn_input_tokens'],
               'planned_churn_tokens':comparison['planned_churn_tokens'],
               'overrun_tokens':comparison['overrun_tokens'],
               'selected_history_ids':comparison['selected_history_ids'],
               'cache_reset':comparison['cache_reset'],
               'host_gauge_evidence':comparison['host_gauge_evidence'],
               'host_attempts':comparison['attempts'],
               'score_gate':gate['score_gate'],
               'score_gate_threshold':gate['threshold_nll_delta'],'status':gate['status']}
            r['host_text_prefix']=hosttext[:160]
            result['cases'].append(r)
            for name,obj in (('host',host),('cold',cold)):
                with (out/f'case_{i}_{name}_response.json').open('w') as f: json.dump(obj,f)
        statuses=[c['status'] for c in result['cases']]
        overall='FAIL' if 'FAIL' in statuses else ('PASS' if len(statuses)==a.cases and all(s=='PASS' for s in statuses) else 'INCOMPLETE')
        noise_case_deltas=(noise_data['noise_floor'].get('case_deltas',[]) if a.stage=='host' else floors)
        result.update(noise_floor={'max_cold_batch_composition_delta':gate_noise_floor,
                                   'case_deltas':noise_case_deltas,
                                   'gate_noise_floor':gate_noise_floor,
                                   'gate_rule':'threshold is 2x the maximum cold batch-composition delta across all measured cases',
                                   'gate_epsilon':1e-7 if gate_noise_floor==0 else 0.0},
                      status=overall,
                      elapsed_s=time.monotonic()-started)
        with (out/'result.json').open('w') as f: json.dump(result,f,indent=2)
    return result


def parse_args(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('noise','host','all','compare','review-host'),default='all')
    p.add_argument('--endpoint');p.add_argument('--histories');p.add_argument('--out',required=True)
    p.add_argument('--prepared');p.add_argument('--noise-result');p.add_argument('--review-source')
    p.add_argument('--noise-result-name',default='noise_result.json')
    p.add_argument('--model',default='flashnext');p.add_argument('--cases',type=int,default=3);p.add_argument('--case-id')
    p.add_argument('--churn',type=int,default=24)
    p.add_argument('--shared-host-churn', action='store_true',
                   help='prime all host cases, then use one shared KV-pool-sized churn wave')
    p.add_argument('--parallel-score-checks', action='store_true',
                   help='score shared host reloads and cold comparisons in waves of at most three cases')
    p.add_argument('--continuation-tokens',type=int,default=16);p.add_argument('--min-context',type=int,default=20000);p.add_argument('--max-context',type=int,default=100000);p.add_argument('--timeout',type=int,default=1800);a=p.parse_args(argv)
    if a.parallel_score_checks and (not a.shared_host_churn or a.stage != 'host'):
        p.error('--parallel-score-checks requires --stage host --shared-host-churn')
    min_cases=1 if a.stage in ('host','compare','review-host') else 3
    churn_limit = 32 if a.shared_host_churn and a.stage in ('host', 'all') else 24
    if not (min_cases<=a.cases<=8 and 3<=a.churn<=churn_limit and 2<=a.continuation_tokens<=64 and 1<=a.timeout<=3600):p.error('Argument outside allowed range')
    if a.case_id and a.stage not in ('host','compare'):p.error('--case-id is only valid for host or compare stage')
    if a.stage in ('noise','all') and not a.histories:p.error('--histories is required for noise or all stage')
    if a.stage in ('host','compare') and not (a.prepared and a.noise_result):p.error('--prepared and --noise-result are required for host or compare stage')
    if a.stage=='review-host' and not (a.review_source and a.prepared):p.error('--review-source and --prepared are required for review-host stage')
    if Path(a.noise_result_name).name!=a.noise_result_name or not a.noise_result_name.endswith('.json'):
        p.error('--noise-result-name must be a simple .json filename')
    if a.stage!='review-host' and not a.endpoint:p.error('--endpoint is required for live stages')
    if a.stage=='review-host' and a.case_id:p.error('--case-id is not used by review-host')
    return a


def main():
    a=parse_args()
    try:
        if a.stage=='review-host':
            r=review_host_result(a.review_source,a.prepared,a.out)
            print(json.dumps({'status':r['status'],'cases':len(r['cases']),'source_result_sha256':r['source_result_sha256']}))
            return 0 if r['status']=='PASS' else 1
        r=asyncio.run(run(a));print(json.dumps({'status':r['status'],'cases':len(r['cases']),'noise_floor':r.get('noise_floor')}));return 0 if r['status']=='PASS' else 1
    except Exception as e: print(json.dumps({'status':'INCOMPLETE','error':type(e).__name__,'reason':str(e)[:300]}));return 1
if __name__=='__main__': raise SystemExit(main())
