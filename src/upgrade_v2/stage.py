"""Separate, private, single-submit Kaggle jobs. No training service dependency."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from datetime import datetime
import shutil
import tempfile
import time


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
OUT = DATA / "upgrade_v2"
OWNER = "adityakymarmishra"
TRAIN = dict(clean="baseline_train", noisy="noisy_train", random_control="random_control_train",
             verified="verified_train", test="held_out_test")
TARGETS = dict(logits="logits_four",bert="biomedbert_four",causal="causal",
               oof_noise="oof_noise",oof_asym="oof_asym")
FOUR = ("clean","baseline","random_control","verified")


def call(f,*a,**k):
    inspect.signature(f).bind(*a,**k)
    return f(*a,**k)


def log(msg):
    line = "- **"+datetime.now().astimezone().isoformat(timespec='seconds')+"** "+msg
    print(line,flush=True)
    with (OUT/"PROGRESS.md").open("a",encoding="utf8") as f:
        f.write(line+"\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def write(p,obj):
    with p.open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2)


def slug(job):
    return 'thrive-ade-'+job.replace('_','-')+'-v2'


def private_input(job):
    """Return exactly the bytes permitted in one job, preserving original order."""
    if job=="bert":
        return {k+'.jsonl':(DATA/(v+'.jsonl')).read_bytes() for k,v in TRAIN.items()}
    if job not in {'causal','oof_noise','oof_asym'}:
        raise ValueError(job)
    path = (OUT/'phase_b_datasets'/'asymmetric_input.jsonl'
            if job=='oof_asym' else DATA/'noisy_train.jsonl')
    source = rows(path)
    if len(source)!=17761 or any(set(r)!={'text','label'} or r['label'] not in {0,1} for r in source):
        raise ValueError("invalid isolated input")
    if job=='causal':
        return {'sentences.jsonl':b''.join((json.dumps(dict(id=i,text=r['text']),ensure_ascii=False)+'\n').encode()
                                         for i,r in enumerate(source))}
    return {'train.jsonl':path.read_bytes()}


def prepare(job):
    path=OUT/'staging'/job
    path.mkdir(parents=True,exist_ok=True)
    script=path/'kernel'
    script.mkdir(exist_ok=True)
    if (path/'push_started.json').exists():
        raise FileExistsError('already submitted')
    if job=='logits':
        old=read(DATA/'kaggle_four'/'run_manifest.json')
        hashes=old['inputs']
        for k in FOUR:
            for fname,h in hashes[k].items():
                f=DATA/fname if fname.endswith('.jsonl') else DATA/'checkpoints'/('ade-'+k.replace('_','-'))/fname
                if sha(f)!=h:raise ValueError(str(f))
        inputs=[OWNER+'/thrive-ade-'+k.replace('_','-') for k in FOUR]
        base=(HERE.parent/'04_evaluate_kaggle.py').read_text(encoding='utf8')
        boot=(HERE.parent/'kaggle_bootstrap.py').read_text(encoding='utf8')
        code=f"PHASE='four'\nHASHES={hashes!r}\nEXPECTED_WEIGHTS={old['loaded_adapter_sha256']!r}\n"
        code+=boot+'\n'+base.split('def main():')[0]+'\n'+(HERE/'logits_job.py').read_text(encoding='utf8')
    else:
        folder=path/'dataset'
        folder.mkdir(exist_ok=True)
        title=slug(job)+'-input'
        inputs=[OWNER+'/'+title]
        blobs=private_input(job)
        hashes={k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}
        for k,content in blobs.items():
            if (folder/k).exists() and sha(folder/k)!=hashes[k]:raise ValueError("staged input changed")
            if not (folder/k).exists():(folder/k).write_bytes(content)
        meta={'id':inputs[0],'title':title.replace('-',' ').title(),'licenses':[{'name':'other'}]}
        if not (folder/'dataset-metadata.json').exists():write(folder/'dataset-metadata.json',meta)
        if {p.name for p in folder.iterdir()}!={*blobs,'dataset-metadata.json'}:raise ValueError('unexpected dataset input')
        code=f"JOB={job!r}\nEXPECTED={hashes!r}\n"+"""
import os,hashlib
from pathlib import Path
os.environ.update(HF_HOME='/kaggle/temp/adehf',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='300',TOKENIZERS_PARALLELISM='false')
found=list(Path('/kaggle/input').rglob(next(iter(EXPECTED))))
if len(found)!=1:raise RuntimeError('missing or duplicate private inputs')
INPUT=found[0].parent
for fname,digest in EXPECTED.items():
    if hashlib.sha256((INPUT/fname).read_bytes()).hexdigest()!=digest:raise ValueError('wrong input '+fname)
print('Validated private inputs', JOB,EXPECTED,flush=True)
"""
        code+=(HERE/('causal_job.py' if job=='causal' else 'bert_job.py')).read_text(encoding='utf8')
    compile(code,'run.py','exec')
    (script/'run.py').write_text(code,encoding='utf8',newline='\n')
    meta=dict(id=OWNER+'/'+slug(job),title=slug(job).replace('-',' ').title(),code_file='run.py',
              language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=True,
              dataset_sources=inputs)
    (script/'kernel-metadata.json').write_text(json.dumps(meta),encoding='utf8')
    if {p.name for p in script.iterdir()}!={'run.py','kernel-metadata.json'}:raise ValueError('unexpected script')
    log(f"{job} staged and compiled. Script SHA-256 {sha(script/'run.py')}. Private inputs {inputs}.")
    return path,meta


def dispatch(api,job,action):
    if call(api.get_config_value,'username')!=OWNER:raise RuntimeError('Unexpected Kaggle account')
    path=OUT/'staging'/job
    if action in {'upload','push'}:
        path,meta=prepare(job)
        refs=meta['dataset_sources']
        if action=='upload':
            if job=='logits':raise ValueError('reuse existing mounts')
            write(path/'upload_started.json',{'time':datetime.now().astimezone().isoformat()})
            result=call(api.dataset_create_new,str(path/'dataset'),public=False,quiet=True,convert_to_csv=False)
            log(f"{job} private dataset {result.status} {result.error or ''}")
            if result.error:raise RuntimeError(result.error)
        for ref in refs:
            for trial in range(20):
                try:
                    status=call(api.dataset_status,ref)
                except Exception as e:
                    # New private datasets can be listed after creation but initially
                    # return 403. Only repeat the read, never creation or submission.
                    if (action!='upload' or getattr(getattr(e,'response',None),'status_code',None)!=403
                            or trial>=4):
                        raise
                    log(ref+' initial status 403, awaiting publication to owner account')
                    time.sleep(10)
                    continue
                if str(status).lower()=='ready':break
                if str(status).lower() in {'failed','error'}:raise RuntimeError(str(status))
                time.sleep(10)
            else:raise RuntimeError(f'input not ready {ref} {status}')
            log(ref+' status ready')
        if action=='upload':return
        write(path/'push_started.json',dict(time=datetime.now().astimezone().isoformat(),sha=sha(path/'kernel'/'run.py')))
        result=call(api.kernels_push,str(path/'kernel'),acc="NvidiaTeslaT4")
        log(f"{job} Kaggle submission {result.url} v{result.versionNumber} {result.error or ''} {result.invalidDatasetSources}")
        if result.error or result.invalidDatasetSources or not result.versionNumber:raise RuntimeError('submission rejected')
        write(path/'version.json',dict(ref=meta['id']+'/'+str(result.versionNumber)))
        return
    key=read(path/'version.json')['ref']
    if action=='stream':
        for event in call(api.kernels_logs_stream,key):
            line=event.get('data','').strip()
            if (' Decoded ' in line or 'batches' in line or 'mean_loss' in line or
                line.startswith(('Starting','Decoded','Validated','Traceback','RuntimeError','ValueError','ImportError','TypeError',
                                'ModuleNotFound','FINISH','ERROR','SCORE','STEP','FOLD','PROGRESS','EPOCH','RUN','Training','Epoch','Fold','Processed','Causal','Loaded','Bare labels','Token','GPU')) or 'FP16 adapter' in line):
                print(line[:360],flush=True)
        return
    previous=None
    while True:
        from requests.exceptions import ConnectionError, Timeout, SSLError
        for trial in range(5):
            try:
                status=call(api.kernels_status,key)
                break
            except (ConnectionError,Timeout) as e:
                if trial==4 or (isinstance(e,SSLError) and 'UNEXPECTED_EOF' not in str(e)):
                    raise
                log(f'{key} read interrupted ({type(e).__name__}), reconnecting')
                time.sleep(10*(trial+1))
        state=str(status.status).split('.')[-1].lower()
        if previous!=state:
            log(f"{key} status {state} {getattr(status,'failure_message','') or ''}")
            previous=state
        if action=='status':return
        if state=='complete':break
        if state not in {'running','queued','pending','starting'}:
            print(call(api.kernels_logs,key)[-2200:])
            raise RuntimeError(state)
        time.sleep(40)
    dest=OUT/TARGETS[job]
    if dest.exists():raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dl=Path(tmp)/'retrieved'
        dl.mkdir()
        call(api.kernels_output,key,path=str(dl),file_pattern=r'\.jsonl?$',quiet=True)
        required=({'clean.jsonl','noisy.jsonl','verified.jsonl','random_control.jsonl'} if job in {'bert','logits'}
                  else {'verdicts.jsonl'} if job=='causal' else {'oof.jsonl'})
        for name in required|{'manifest.json'}:
            if not (dl/name).stat().st_size:raise ValueError('empty '+name)
        dl.rename(dest)
    write(path/'receipt.json',dict(ref=key,files={p.name:sha(p) for p in dest.iterdir()}))
    log(f"{job} saved to {dest} with retrieval hashes. Independent checks pending.")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','upload','push','watch','status','stream'])
    p.add_argument('job',choices=TARGETS)
    args=p.parse_args()
    if args.action=='prepare':prepare(args.job)
    else:
        from kaggle import api
        dispatch(api,args.job,args.action)
