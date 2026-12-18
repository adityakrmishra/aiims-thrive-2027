JOB='causal'
EXPECTED={'sentences.jsonl': 'a22c9cbaf3493240f1149548ce402fbe24a0b61e7256348b315d7862900994f1'}

import os,hashlib
from pathlib import Path
os.environ.update(HF_HOME='/kaggle/temp/adehf',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='300',TOKENIZERS_PARALLELISM='false')
found=list(Path('/kaggle/input').rglob(next(iter(EXPECTED))))
if len(found)!=1:raise RuntimeError('missing or duplicate private inputs')
INPUT=found[0].parent
for fname,digest in EXPECTED.items():
    if hashlib.sha256((INPUT/fname).read_bytes()).hexdigest()!=digest:raise ValueError('wrong input '+fname)
print('Validated private inputs', JOB,EXPECTED,flush=True)
"""A label-blind evidence assessment with four named CSV fields and abstentions."""
import inspect
import re
import json
import os
import time
from pathlib import Path
from datetime import datetime, timezone

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TASK = """Evaluate only the medical sentence below. Return exactly four comma-separated fields in this order: drug,effect,link,verdict. No headers, spaces or explanation.
drug: 1 if a specific drug or therapy is named, else 0.
effect: 1 if an adverse clinical event or harm is reported, else 0.
link: 1 only if the sentence explicitly links that harm to that exposure as an adverse reaction. Exclude treatment indications, benefits, negated reactions, speculation and hypothetical risks. Otherwise 0.
verdict: ADE only if all three fields are 1, otherwise NON_ADE.
Allowed format examples: 1,1,1,ADE or 1,0,0,NON_ADE or 1,1,0,NON_ADE.
Sentence: """


def parse(i, raw):
    match = re.fullmatch(r"\s*([01])\s*,\s*([01])\s*,\s*([01])\s*,\s*(ADE|NON_ADE)\s*", raw)
    valid=False
    a=b=c=v=None
    if match:
        a,b,c=[z=="1" for z in match.groups()[:3]]
        v=match[4]
        valid=((a and b and c)==(v=="ADE") and (not c or (a and b)))
    return dict(id=i, raw=raw, drug=a, effect=b, link=c, verdict=v, valid=valid)


def checked(f,*args,**kwargs):
    inspect.signature(f).bind(*args,**kwargs)
    return f(*args,**kwargs)


def run(folder):
    import sys, subprocess, importlib.metadata as md
    start=time.monotonic()
    launched=datetime.now(timezone.utc)
    rows=list(map(json.loads,(folder/"sentences.jsonl").read_bytes().splitlines()))
    if (len(rows)!=17761 or any(set(r)!={'id','text'} or r['id']!=i for i,r in enumerate(rows))
            or len(list(Path('/kaggle/input').rglob('*.jsonl')))!=1):
        raise ValueError('expected a text-only source with original row IDs')
    try:
        if md.version('torchao')=='0.10.0':
            subprocess.run([sys.executable,'-m','pip','uninstall','-y','torchao'],check=True)
    except md.PackageNotFoundError:pass
    subprocess.run([sys.executable,'-m','pip','install','-q','transformers==5.13.0','accelerate==1.15.0'],check=True)
    import torch
    from transformers import Qwen3_5ForConditionalGeneration,AutoTokenizer
    gpu=torch.cuda.get_device_name(0)
    if "T4" not in gpu:raise ValueError(gpu)
    tok=checked(AutoTokenizer.from_pretrained,MODEL,revision=REVISION,trust_remote_code=False)
    tok.padding_side='left'
    model=checked(Qwen3_5ForConditionalGeneration.from_pretrained,MODEL,revision=REVISION,
                  dtype=torch.float16,device_map={'':'cuda:0'},use_safetensors=True,
                  trust_remote_code=False,attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    print('Loaded',MODEL,REVISION,gpu,flush=True)
    prompts=[checked(tok.apply_chat_template,[dict(role='user',content=TASK+r['text'])],
                     tokenize=False,enable_thinking=False,add_generation_prompt=True) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(prompts[i]))
    results=[None]*len(rows)
    batch=48
    settings=dict(do_sample=False,max_new_tokens=12,temperature=0.0,top_p=1.0,top_k=0,
                  num_beams=1,repetition_penalty=1.0,use_cache=True,pad_token_id=tok.pad_token_id,
                  eos_token_id=tok.eos_token_id)
    began=time.monotonic()
    valid=0
    with torch.inference_mode():
        for j in range(0,len(rows),batch):
            indices=order[j:j+batch]
            x=checked(tok.__call__,[prompts[i] for i in indices],padding=True,truncation=False,
                      add_special_tokens=False,return_token_type_ids=False,return_tensors='pt').to('cuda:0')
            output=checked(model.generate,**x,**settings)
            answers=checked(tok.batch_decode,output[:,x['input_ids'].shape[1]:].cpu(),
                            skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for i,raw in zip(indices,answers,strict=True):
                results[i]=parse(i,raw)
                valid+=int(results[i]['valid'])
            if j%(batch*10)==0 or j+batch>=len(rows):
                print('Causal rows',j+len(indices),'valid',valid,'elapsed',round(time.monotonic()-began,2),flush=True)
            del x,output
    out=Path('/kaggle/working')
    with (out/'verdicts.jsonl').open('x',encoding='utf8') as f:
        for r in results:f.write(json.dumps(r)+'\n')
    m=dict(model=MODEL,revision=REVISION,started=launched.isoformat(),prompt=TASK,settings=settings,
           thinking=False,trainable=False,fp16=True,gpu=gpu,batch=batch,inputs=EXPECTED,
           packages={k:md.version(k) for k in ['torch','transformers','accelerate']},
           n=len(rows),invalid=len(rows)-valid,policy='Invalid or inconsistent output abstains. Keep row.',
           inference_seconds=time.monotonic()-began,total_seconds=time.monotonic()-start,
           finished=datetime.now(timezone.utc).isoformat())
    (out/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')


if __name__=='__main__':
    run(INPUT)
