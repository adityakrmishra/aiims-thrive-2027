"""Local checks and score reconstruction. Reads v4 originals without executing old scripts."""
import argparse
import json
import hashlib
import math
from datetime import datetime
from pathlib import Path

import stage
from stage import DATA, OUT, log, read, rows, sha


def require(test, what):
    if not test:
        raise ValueError(what)


def close(a,b):
    require(math.isclose(a,b,rel_tol=2e-12,abs_tol=2e-14),f"{a} does not match {b}")


def verify_job(job):
    folder = OUT/stage.TARGETS[job]
    prep=OUT/'staging'/job
    receipt=read(prep/'receipt.json')
    require(receipt['ref']==read(prep/'version.json')['ref'], 'submission version')
    require(sha(prep/'kernel'/'run.py')==read(prep/'push_started.json')['sha'], 'staged source changed')
    source=read(prep/'source_verified.json')
    remote=read(prep/'remote'/'kernel-metadata.json')
    staged=read(prep/'kernel'/'kernel-metadata.json')
    require(remote['is_private'] and source['private'] and source['ref']==receipt['ref']
            and remote['id']==staged['id']==receipt['ref'].rsplit('/',1)[0]
            and sorted(remote['dataset_sources'])==sorted(staged['dataset_sources'])==source['expected_sources'],
            job+' private mounts')
    # The Windows pull writes CRLF. Compare every byte except the added CRs.
    pulled=(prep/'remote'/remote['code_file']).read_bytes().replace(b'\r\n',b'\n')
    require(pulled==(prep/'kernel'/'run.py').read_bytes()
            and hashlib.sha256(pulled.strip()).hexdigest()==source['matching_source'],job+' source snapshot')
    for n,h in receipt['files'].items():
        require(sha(folder/n)==h,'download changed '+n)
    manifest=read(folder/'manifest.json')
    require('T4' in manifest['gpu'] and manifest['finished'],'hardware and completion')
    if job=='logits':
        old=read(DATA/'kaggle_four'/'run_manifest.json')
        for field in ('model','revision','prompt_mode','batch_size','dtype','generation','inputs',
                      'conditions','prompt_template','enable_thinking','loaded_adapter_sha256'):
            require(manifest[field]==old[field],field)
        require(len(set(manifest['loaded_adapter_sha256'].values()))==4,'adapter duplication')
        require(manifest['inputs']['verified']['held_out_test.jsonl']==sha(DATA/'held_out_test.jsonl'),'test hash')
        require(sha(DATA/'kaggle_four'/'eval_predictions.jsonl')==
                '6269c85bcbb2d3d1b501787f8a3d228318e038a14a11edf97ce5f1759765fa29','v4 predictions')
    else:
        original=stage.private_input(job)
        require(set(manifest['inputs'])==set(original),'input isolation')
        for name,blob in original.items():
            ref=manifest['inputs'][name] if job=='causal' else manifest['inputs'][name]['sha256']
            require(ref==hashlib.sha256(blob).hexdigest()==sha(prep/'dataset'/name), 'input hash '+name)
        if job!='causal':
            require(manifest['model']=='microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'
                    and manifest['revision']=='e1354b7a3a09615f6aba48dfad4b7a613eef7062','BERT revision')
            require((manifest['seed'],manifest['epochs'],manifest['lr'])==(42,2,2e-5),'BERT settings')
            require(len(manifest['runs'])==(4 if job=='bert' else 5),'BERT runs')
            for run in manifest['runs']:
                require(len(run['epochs'])==2 and all(e['examples']==run['train_rows']
                        for e in run['epochs']), 'BERT exposure')
                require(run['initial_head_sha256']!=run['final_head_sha256'], 'model did not update')
            for n,h in manifest['outputs'].items():
                require(sha(folder/n)==h,'BERT output hash')
            if job.startswith('oof_'):
                samples=rows(folder/'oof.jsonl')
                require(len(samples)==17761 and len({r['token_sha256'] for r in samples})==
                        manifest['cv']['unique_groups'],job+' token groups')
                require(sum(r['flagged'] for r in samples)==manifest['cleanlab']['flagged'],job+' removal count')
                for f,run in enumerate(manifest['runs']):
                    held=[r for r in samples if r['fold']==f]
                    require(run['name']==f'fold_{f}' and len(held)==run['held_out_rows']
                            and sum(r['label'] for r in held)==run['held_out_positives']
                            and run['train_rows']+len(held)==len(samples)
                            and run['train_positives']+run['held_out_positives']==sum(r['label'] for r in samples),
                            job+' fold membership totals')
        else:
            v4=read(DATA/'kaggle_four'/'run_manifest.json')
            require(manifest['model']==v4['model'] and manifest['revision']==v4['revision']
                    and manifest['thinking'] is False and manifest['trainable'] is False
                    and manifest['settings']['do_sample'] is False and manifest['fp16'] is True
                    and manifest['n']==len(rows(folder/'verdicts.jsonl'))==17761, 'frozen model')
    return folder,manifest


def score_check(job):
    import metrics
    import audit_metrics
    folder,m=verify_job(job)
    data=rows(DATA/'held_out_test.jsonl')
    prior=rows(DATA/'kaggle_four'/'eval_predictions.jsonl')
    require(len(data)==len(prior)==3135 and sum(t['label'] for t in data)==641,'test set size')
    result={}
    for name in metrics.CONDITIONS:
        key='baseline' if name=='noisy' else name
        samples=rows(folder/(name+'.jsonl'))
        diffs=[]
        changed=[]
        masses=[]
        nonlabels=0
        for i,(sample,t,old) in enumerate(zip(samples,data,prior,strict=True)):
            require(sample['id']==old['index']==i and old['text']==t['text'] and
                    t['label']==sample['gold']==old['true_label'], 'held-out row '+str(i))
            if job=='logits':
                y,n,z=sample['yes_logit'],sample['no_logit'],sample['log_z']
                close(sample['logit_margin'], y-n)
                close(sample['p_yes'],1/(1+math.exp(n-y)))
                mass=math.exp(y-z)+math.exp(n-z)
                close(sample['raw_yes_no_mass'],mass)
                require(0<mass<=1+1e-12, 'raw mass')
                masses.append(mass)
                token=sample['first_token']
                if token in (9175,2665):
                    require((token==9175)==(y>=n) or y==n, 'first token inconsistent')
                    require(sample['greedy_pred']==int(token==9175),'greedy parse')
                else:
                    nonlabels+=1
                if old[key]['parsed_pred']!=sample['greedy_pred']:diffs.append(i)
                if old[key]['raw_output']!=sample['raw']:changed.append(i)
            elif sample['p_yes']!=.5:
                require(int(sample['p_yes']>.5)==sample['greedy_pred'],'BERT class mismatch')
        if job=='logits':
            chk=m['mass_checks'][name]
            require(chk['token_ids']=={'Yes':9175,'No':2665,' Yes':7179,' No':2233},'tokenizer IDs')
            for field,actual in [('mass_min',min(masses)),('mass_max',max(masses)),
                                 ('mass_mean',sum(masses)/len(masses))]:
                close(chk[field],actual)
            require(nonlabels==chk['first_other'],'non-label token count')
            result[name]=dict(**chk,greedy_mismatches=diffs,raw_mismatches=changed,matched=len(data)-len(diffs))
            print(name,'v4 greedy differences',len(diffs),'raw',len(changed),'mass',chk,flush=True)
    stats=metrics.analyze(folder,bootstrap=job=='logits')
    audit=audit_metrics.audit(folder,bootstrap=job=='logits')
    audit['v4_checks']=result
    audit['verified_at']=datetime.now().astimezone().isoformat()
    audit['metrics_sha256']=sha(folder/'metrics.json')
    (folder/'independent_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf8')
    for name,x in stats['conditions'].items():
        print(name,x['greedy']['f1'],x['auroc'],x['auprc'],x['brier'],x['ece'],flush=True)
    log(f"{job} audited {audit['n']} paired rows and {audit['checked_numeric_values']} numeric fields. "
        f"Maximum absolute error {audit['max_absolute_error']}.")
    require(all(not x['greedy_mismatches'] for x in result.values()),'v4 greedy drift, see independent_audit.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',choices=list(stage.TARGETS))
    job=parser.parse_args().job
    if job in {'bert','logits'}:
        score_check(job)
    else:
        folder,m=verify_job(job)
        log(f"{job} staged inputs, kernel and downloaded hashes verified. Filter audit pending.")

