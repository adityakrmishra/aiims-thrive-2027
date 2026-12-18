"""One-shot Phase B submissions. Offline dry runs never instantiate a live client."""
import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

import stage
from stage import OUT, DATA, log, rows, read, call
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_checkpoints import (FILES, WEIGHTS, COMMON, check_archive, tensor_layout, sha,
                                require, TEST_SHA, settings, SOURCE)
from report import protected_files

SELECTED = ('prior_matched_noisy','cleanlab_verified','asymmetric_fn_noisy','asymmetric_fn_cleanlab')
COUNTS = dict(zip(SELECTED, [(14209,2923),(13826,2934),(17761,2824),(16073,2278)], strict=True))
BASE = 'Qwen/Qwen3.5-2B'
STATE = OUT/'trained_models_phase_b.json'
SOURCE_DIR = OUT/'phase_b_datasets'
DEST = OUT/'checkpoints_phase_b'
BASE_DIR = DATA/'checkpoints/ade-baseline'
OLD = DATA/'trained_models.json'
MODULES = sorted(k+'_proj' for k in 'q k v o gate up down'.split())
MAPPING = dict(prompt='prompt',completion='completion')


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_selection(names):
    require(tuple(names)==SELECTED and len(set(names))==4, 'Only the exact four authorized conditions in order')


def preflight():
    protected_files()
    original=read(OLD)
    cfg, actual=settings(original['baseline'])
    hp=cfg['hyperparams']
    require(hp==original['shared_protocol']['shared_hyperparams'] and
            cfg==dict(model=BASE,training_method='instruction',data_format='instruction',
                      max_iterations=1,augmentation_domain_rows=0,augmentation_general_rows=0,
                      hyperparams=hp) and original['shared_protocol']['processing_mode']=='raw','Original protocol')
    require(actual['lora_trainable_modules']==MODULES and hp['lora_trainable_modules']=='all-linear',
            'Unexpected target projections')
    require(hp==dict(training_type='lora',n_epochs=1,learning_rate=1e-5,batch_size='max',lora_r=16,
                     lora_alpha=32,lora_dropout=0,lora_trainable_modules='all-linear',lr_scheduler_type='cosine',
                     min_lr_ratio=.1,scheduler_num_cycles=.5,warmup_ratio=.1,max_grad_norm=1,weight_decay=0,
                     train_on_inputs=False),'Original hyperparameters')
    require(all(settings(original[k])==(cfg,actual) for k in SOURCE),'Prior settings differ')
    require(sha(DATA/'held_out_test.jsonl')==TEST_SHA,'Held-out file changed')
    hashes=read(OUT/'handoff_checks.json')['sha256']
    for name in ('filter_audit','independent_audit'):
        p=SOURCE_DIR/(name+'.json')
        require(sha(p)==hashes[p.relative_to(OUT).as_posix()],'Candidate audit mismatch')
    audit=read(SOURCE_DIR/'filter_audit.json')
    prompt=read(DATA/'kaggle_four/run_manifest.json')['prompt_template']
    test={prompt.format(text=x['text']) for x in rows(DATA/'held_out_test.jsonl')}
    inputs={}
    for k,(n,pos) in COUNTS.items():
        p=SOURCE_DIR/(k+'.jsonl')
        a=audit['candidates'][k]
        require(sha(p)==a['upload_sha256'] and a['positives']==pos and a['rows_retained']==n, k+' hash or counts')
        pairs=rows(p)
        prompts={x['prompt'] for x in pairs}
        require(len(prompts)==len(pairs)==n and not (prompts & test) and
                all(set(x)=={'prompt','completion'} and x['completion'] in ('Yes','No') for x in pairs) and
                sum(x['completion']=='Yes' for x in pairs)==pos,k+' invalid examples')
        inputs[k]=dict(sha256=sha(p),rows=n,positives=pos,file=p.relative_to(OUT).as_posix())
    return dict(selected_conditions=list(SELECTED),original_sha256=sha(OLD),requested_settings=cfg,
                resolved_settings=actual,inputs=inputs,held_out_sha256=TEST_SHA)


@contextmanager
def exclusive():
    import msvcrt
    with (OUT/'phase_b.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def save(s):
    s['updated_at']=now()
    temp=STATE.with_suffix('.json.tmp')
    temp.write_text(json.dumps(s,indent=2,default=str,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(STATE)


def load(plan):
    if not STATE.exists():
        return {**plan,'runs':{},'created_at':now()}
    s=read(STATE)
    require(all(s[k]==v for k,v in plan.items()), 'Stored Phase B settings or data have changed')
    require(set(s['runs'])<=set(SELECTED),'Unknown run in state')
    return s


def client(live):
    from importlib.metadata import version
    from adaption import Adaption
    require(version('adaption')=='0.21.0','Reinspect changed SDK first')
    obj=call(Adaption,api_key=os.environ['ADAPTION_API_KEY'] if live else 'offline',max_retries=0)
    require(obj.max_retries==obj.datasets._client.max_retries==obj.autoscientist._client.max_retries==0,'Retry policy')
    return obj


def check_bindings(c,cfg):
    from adaption._response import StreamedBinaryAPIResponse
    d,t=c.datasets,c.autoscientist
    for fn,args,kwargs in [
        (d.list,(),dict(q='ade-',limit=100)),
        (d.upload_file,('file.jsonl',),dict(name='name',processing_mode='raw',column_mapping=MAPPING)),
        (d.get_status,('dataset',),{}),(t.list,(),dict(dataset_id='dataset',limit=100)),
        (t.create,(),dict(dataset_id='dataset',idempotency_key='key',**cfg)),
        (t.get,('id',),{}),(t.with_streaming_response.download,('id',),dict(timeout=900)),
        (StreamedBinaryAPIResponse.stream_to_file,(None,Path('file.tgz')),{})]:
        inspect.signature(fn).bind(*args,**kwargs)


def mark(s,k,message,**fields):
    s['runs'][k].update(fields)
    s['runs'][k].setdefault('history',[]).append(dict(at=now(),event=message))
    save(s)
    log(f'{k} {message}')


def validate_result(run,plan):
    cfg,actual=settings(run)
    require(cfg==plan['requested_settings'] and actual==plan['resolved_settings'],'Resolved settings differ')
    require(run['model']==BASE and run['iterations_completed']==run['max_iterations']==1 and
            run['training_method']=='instruction' and run['download_available'] and
            run['status']=='succeeded','Invalid or incomplete run')


def record_run(s,k,run):
    e=s['runs'][k]
    require(e.get('experiment_id',run.id)==run.id and getattr(run,'dataset_id',e['dataset_id'])==e['dataset_id'],
            'Experiment identity mismatch')
    best=getattr(run,'best_hyperparams',None)
    hp=call(best.model_dump) if hasattr(best,'model_dump') else best
    snapshot={f:getattr(run,f,None) for f in ('status','model','iterations_completed','max_iterations',
              'training_method','created_at','completed_at','best_win_rate','download_available','error')}
    if e.get('status')!=run.status or e.get('iterations_completed')!=run.iterations_completed or run.status=='succeeded':
        mark(s,k,f'experiment {run.id} status {run.status}, iterations {run.iterations_completed}',
             submission_state='submitted',experiment_id=run.id,best_hyperparams=hp,**snapshot)
    if run.status in ('failed','cancelled','canceled'):
        raise RuntimeError(f'{k} {run.status} {run.error}')


def read_api(fn,*args,**kw):
    # This allowlist excludes creation, uploads, downloads and other side effects.
    require(fn.__name__ in ('list','get_status','get'),'Only read requests may reconnect')
    from adaption import APIConnectionError
    for n in range(4):
        try:
            return call(fn,*args,**kw)
        except APIConnectionError as ex:
            if n==3: raise
            log('Read-only '+fn.__name__+' interrupted '+type(ex).__name__+', reconnecting')
            time.sleep(5*(n+1))


def no_duplicates(c,name,dataset_id=None):
    if dataset_id is None:
        page=read_api(c.datasets.list,q=name,limit=100)
        require(len(page.datasets)<100 and not any(r.name==name for r in page.datasets),
                'A matching remote dataset may already exist. No upload.')
    else:
        page=read_api(c.autoscientist.list,dataset_id=dataset_id,limit=100)
        require(not page.runs,'Existing remote experiment. No duplicate submission.')


def submit(s,k,c):
    require(k in SELECTED and k not in s['runs'], 'Previously attempted or unauthorized condition, no paid retry')
    src=OUT/s['inputs'][k]['file']
    require(sha(src)==s['inputs'][k]['sha256'],'Upload changed')
    require(not (DEST/k).exists() and not (DEST/(k+'.tgz')).exists(),'Existing checkpoint')
    name='ade-b-'+k.replace('_','-')
    no_duplicates(c,name)
    s['runs'][k]=dict(run_name=name,source_file=s['inputs'][k]['file'],num_rows=COUNTS[k][0])
    mark(s,k,'starting one raw upload',dataset_upload_state='uploading')
    try:
        d=call(c.datasets.upload_file,str(src),name=name,processing_mode='raw',column_mapping=MAPPING)
    except Exception as exc:
        mark(s,k,'upload uncertain, no retry '+type(exc).__name__,dataset_upload_state='uncertain')
        raise
    mark(s,k,'dataset uploaded '+d.dataset_id,dataset_id=d.dataset_id,dataset_upload_state='uploaded')
    for _ in range(90):
        ds=read_api(c.datasets.get_status,d.dataset_id)
        if ds.status not in ('pending','running'): break
        time.sleep(10)
    mark(s,k,f'dataset status {ds.status} rows {ds.row_count}',dataset_status=ds.status,dataset_row_count=ds.row_count)
    require(ds.status=='succeeded' and ds.row_count==COUNTS[k][0], 'Dataset failed or count differs. No training.')
    no_duplicates(c,name,d.dataset_id)
    key=name+'-'+hashlib.sha256((name+d.dataset_id).encode()).hexdigest()[:12]
    cfg=dict(dataset_id=d.dataset_id,**s['requested_settings'])
    mark(s,k,'submitting once with zero retries',idempotency_key=key,requested_config=cfg,
         submission_state='submitting',submitted_at=now())
    try:
        r=call(c.autoscientist.create,idempotency_key=key,**cfg)
    except Exception as exc:
        mark(s,k,'submission uncertain, no retry '+type(exc).__name__,submission_state='uncertain')
        raise
    record_run(s,k,r)

def archive_validate(s,k):
    run=s['runs'][k]
    validate_result(run,s)
    p=DEST/(k+'.tgz')
    digest=sha(p)
    require(run['archive_sha256']==digest and p.stat().st_size==run['checkpoint_size_bytes'],'Archive identity')
    folder=DEST/k
    check_archive(p,folder)
    def config(folder):
        cfg=read(folder/'adapter_config.json')
        for field in ('exclude_modules','target_modules'):
            cfg[field]=sorted(cfg[field])
        return cfg
    require(config(folder)==config(BASE_DIR),'PEFT settings changed')
    require(all(sha(folder/f)==sha(BASE_DIR/f) for f in COMMON),'Tokenizer/base configuration differs')
    layout=tensor_layout(folder/WEIGHTS)
    require(len(layout)==192 and layout==tensor_layout(BASE_DIR/WEIGHTS),'LoRA layer drift')
    weights=sha(folder/WEIGHTS)
    existing={sha(DATA/'checkpoints'/name/WEIGHTS) for name,*_ in SOURCE.values()}
    existing.update(e.get('adapter_sha256') for name,e in s['runs'].items() if name!=k)
    require(weights not in existing and run.get('adapter_sha256',weights)==weights,'Duplicate or altered weights')
    trainer=read(folder/'trainer_state.json')
    require(trainer['epoch']==1,'Epoch mismatch')
    return dict(archive_sha256=digest,adapter_sha256=weights,tensors=len(layout),epoch=trainer['epoch'],
                steps=trainer['global_step'],batch=trainer.get('train_batch_size'))


def download(s,k,c):
    run=s['runs'][k]
    validate_result(run,s)
    DEST.mkdir(exist_ok=True)
    path=DEST/(k+'.tgz')
    if not path.exists():
        tmp=DEST/(k+'.'+str(time.time_ns())+'.part')
        with call(c.autoscientist.with_streaming_response.download,run['experiment_id'],timeout=900) as resp:
            call(resp.stream_to_file,tmp)
        require(tmp.stat().st_size>0,'Empty download')
        digest=sha(tmp)
        if 'archive_sha256' in run: require(run['archive_sha256']==digest,'Download difference')
        mark(s,k,f'downloaded {tmp.stat().st_size} bytes SHA-256 {digest}',archive_sha256=digest,
             checkpoint_size_bytes=tmp.stat().st_size,checkpoint_archive=path.relative_to(OUT).as_posix())
        tmp.rename(path)
    require(run['archive_sha256']==sha(path),'Downloaded archive changed')
    folder=DEST/k
    if not folder.exists():
        names=subprocess.check_output(['tar','-tf',str(path)]).decode().splitlines()
        files=[n for n in names if n not in ('.','./')]
        require(len(files)==len(FILES) and {n.removeprefix('./') for n in files}==FILES,'Unexpected archive structure')
        # Extract only fixed regular payloads via stdout. Never trust paths or links from tar.
        parts=list(DEST.glob(k+'*.partial'))
        require(len(parts)<=1,'Multiple partial extractions, check manually')
        if parts:
            draft=parts[0]
        else:
            draft=DEST/(k+str(time.time_ns())+'.partial')
            draft.mkdir()
            for name in files:
                with (draft/name.removeprefix('./')).open('xb') as dest:
                    subprocess.run(['tar','-xOf',str(path),name],check=True,stdout=dest)
        check_archive(path,draft)
        for delay in (0,1,2,5):
            time.sleep(delay)
            try:
                draft.rename(folder)
                break
            except PermissionError:
                if delay==5:
                    import shutil
                    log(k+' directory rename unavailable, copying validated members')
                    shutil.copytree(draft,folder)
    result=archive_validate(s,k)
    mark(s,k,'verified 192 finite LoRA tensors and all archived files, adapter SHA-256 '+result['adapter_sha256'],
         verified_at=now(),**result)
    print(result)


def monitor(s,k,c):
    e=s['runs'][k]
    if e.get('verified_at'):
        print(archive_validate(s,k))
        return
    if 'experiment_id' not in e:
        require('requested_config' in e,'No submitted experiment to recover')
        page=call(c.autoscientist.list,dataset_id=e['dataset_id'],limit=100)
        require(len(page.runs)==1,'No unique experiment to recover')
        record_run(s,k,page.runs[0])
    deadline=time.monotonic()+14400
    while e.get('status')!='succeeded':
        require(time.monotonic()<deadline,'Poll timeout, use monitor only')
        r=read_api(c.autoscientist.get,e['experiment_id'])
        record_run(s,k,r)
        if r.status!='succeeded':
            time.sleep(45)
    download(s,k,c)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('preflight','submit','monitor','audit'))
    p.add_argument('--condition',choices=SELECTED)
    p.add_argument('--authorized',nargs='+')
    args=p.parse_args()
    if args.action=='submit':
        validate_selection(args.authorized or ())
    plan=preflight()
    print('Exact selection',len(SELECTED),SELECTED)
    with exclusive():
        s=load(plan)
        if args.action=='preflight':
            check_bindings(client(False),plan['requested_settings'])
            print('Verified original settings, protected inventory and input hashes',plan['inputs'])
            return
        if args.action=='audit':
            require(set(s['runs'])==set(SELECTED),'Incomplete run list')
            info={name:archive_validate(s,name) for name in SELECTED}
            for field in ('experiment_id','dataset_id','archive_sha256','adapter_sha256'):
                require(len({e[field] for e in s['runs'].values()})==4,field)
            report=dict(checked=now(),phase_b=info,metadata_sha256=sha(STATE),protected=protected_files())
            (OUT/'phase_b_checkpoint_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
            log('All four Phase B archives verified again against extracted bytes, adapter layout and job metadata.')
            return
        k=args.condition
        require(k in SELECTED,'Missing condition')
        c=client(True)
        check_bindings(c,plan['requested_settings'])
        if args.action=='submit':
            submit(s,k,c)
        else:
            monitor(s,k,c)


if __name__=='__main__':
    main()
