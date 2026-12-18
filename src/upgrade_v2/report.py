"""Compile the Markdown handoff from local, audited files. Never updates previous phases."""
from pathlib import Path
import json
import csv
import datetime
import re
from collections import Counter
import stage
from check_run import verify_job

D=stage.OUT
MODEL={'clean':'Clean','noisy':'Noisy','random_control':'Random control','verified':'Verified'}
TARGETS=('0.80','0.85','0.90')


def f(x):
    return f'{x:.5f}' if x is not None else '—'


def pct(x):
    return f'{100*x:.4f}%' if x is not None else '—'


def plus(x):
    return f'{x:+.5f}'


def table(lines, columns, records):
    lines.append('| '+' | '.join(columns)+' |')
    lines.append('|---|'+'---:|'*(len(columns)-1))
    for row in records:
        if len(row)!=len(columns):raise ValueError('column count')
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')


def export(name, records):
    with (D/name).open("w",encoding="utf8",newline="") as h:
        dest=csv.DictWriter(h,fieldnames=list(records[0]))
        dest.writeheader()
        dest.writerows(records)


def verify_cutoffs():
    """Reread exactly the cutoffs a reader would use, including tied probabilities."""
    verified=0
    with (D/'operating_points.csv').open(encoding='utf8',newline='') as h:
        exported=list(csv.DictReader(h))
    for family,folder in [('Qwen','logits_four'),('BiomedBERT','biomedbert_four')]:
        data=stage.read(D/folder/'metrics.json')
        for condition in MODEL:
            samples=stage.rows(D/folder/(condition+'.jsonl'))
            points=[r for r in exported if r['model']==family and r['condition']==condition]
            if {(r['target'],r['method']) for r in points}!={(t,m) for t in TARGETS for m in ('oracle','oof')}:
                raise ValueError('Incomplete operating points')
            for r in points:
                counts=dict(tp=0,fp=0,tn=0,fn=0)
                for item,fold in zip(samples,data['fold_by_id'],strict=True):
                    tau=float(r['tau'] if r['method']=='oracle' else r[f'tau_fold_{fold}'])
                    pos=item['p_yes']>=tau
                    counts[('t' if pos==item['gold'] else 'f')+('p' if pos else 'n')]+=1
                if any(counts[k]!=int(r[k]) for k in counts):
                    raise ValueError(f'Precision lost in cutoff export {r}')
                verified+=1
    if verified!=len(exported) or verified!=48:
        raise ValueError('Unexpected number of operating points')
    return verified


def protected_files():
    reference=stage.read(D/'immutable_reference.json')
    root=stage.DATA.parent
    files=[root/'ABSTRACT_DRAFT.md',root/'EXPERIMENT_PROTOCOL.md',stage.DATA/'trained_models.json']
    for folder in ('kaggle_evaluation','kaggle_four'):
        files.extend(p for p in (stage.DATA/folder).rglob('*') if p.is_file())
    actual={str(p.relative_to(root)):[stage.sha(p),p.stat().st_mtime_ns] for p in files}
    if actual!=reference['files']:
        raise ValueError('Protected file inventory, SHA-256 or modification time changed')
    return len(actual)


def load_checked(folder):
    m=stage.read(D/folder/'metrics.json')
    a=stage.read(D/folder/'independent_audit.json')
    if a['status']!='passed' or a['metrics_sha256']!=stage.sha(D/folder/'metrics.json'):
        raise ValueError(folder+' audit not current')
    for filename,digest in a['input_sha256'].items():
        if stage.sha(D/folder/filename)!=digest:raise ValueError(filename)
    return m,a


def build():
    q,qa=load_checked('logits_four')
    b,_=load_checked('biomedbert_four')
    m=stage.read(D/'logits_four/manifest.json')
    enc=stage.read(D/'biomedbert_four/manifest.json')
    if any(r['raw_mismatches'] or r['greedy_mismatches'] for r in qa['v4_checks'].values()):
        raise ValueError('greedy drift')
    result=['# Phase A & Zero-Oracle Filter Brief','',
            '## 1. Logit calibration and operating points','',
            'The four Qwen3.5-2B adapters used the [same held-out sentences](../held_out_test.jsonl) '
            '(3,135 total, 641 positive and 2,494 negative). '
            f"The [manifest](logits_four/manifest.json) records {m['model']} revision {m['revision']} on a Tesla T4 in FP16. "
            'Each adapter ran separately with the v4 prompt and chat template, thinking disabled and greedy decoding capped at eight tokens. '
            'The [independent audit](logits_four/independent_audit.json) found zero changed raw answers or greedy labels '
            'among all 12,540 predictions versus [version 4](../kaggle_four/eval_predictions.jsonl).','',
            'The first-token score is softmax over the two bare label logits. Yes and No token IDs are 9175 and 2665. '
            'The leading-space variants (7179, 2233) were excluded. All first tokens were bare labels. '
            'The [four prediction files](logits_four/) retain both raw logits, their margin, the log normalizer and raw Yes + No mass. '
            'AP is non-interpolated average precision. ECE uses ten equal-width bins of predicted positive probability. '
            'Lower Brier and ECE values are better.','',
            'The last three columns report precision at the indicated recall targets. '
            'These retrospective thresholds use the evaluation labels and can overstate attainable performance. '
            '[Metric records](logits_four/metrics.json)','']
    table(result,['Qwen','AUROC','AP','Brier','ECE','Min mass','Mean mass','P@80','P@85','P@90'],[
        [MODEL[k],*(f(x[m]) for m in ['auroc','auprc','brier','ece']),
         f(qa['v4_checks'][k]['mass_min']),f(qa['v4_checks'][k]['mass_mean']),
         *(f(x['oracle'][t]['precision']) for t in TARGETS)] for k,x in q['conditions'].items()])
    result+=['### Paired differences','',
             'First condition minus second. Percentile intervals use 10,000 paired sentence resamples with seed 42. '
             'They are unadjusted for multiple comparisons and conditional on the fitted checkpoints.','']
    delta=[]
    for k,pair in q['bootstrap']['comparisons'].items():
        label=k.replace('random_control','random control').replace('_vs_',' vs ').capitalize()
        row=[label]
        for metric in ('auroc','auprc'):
            s=pair[metric]
            row.extend([plus(s['delta']),f"[{plus(s['ci_95_lower'])}, {plus(s['ci_95_upper'])}]"])
        delta.append(row)
    table(result,['Comparison','ΔAUROC','95% CI','ΔAP','95% CI'],delta)
    result+=['### Full-test thresholds and five-fold cross-fitted thresholds','',
             'The highest inclusive cutoff attaining the target on the fitting rows was used. Each cross-fitted cutoff was '
             'selected on four folds and evaluated on the remaining fold. Pooled held-out performance can miss the target. '
             'The [operating-point export](operating_points.csv) includes full-precision cutoffs, all five stratified fold thresholds '
             'and every count. Use the full precision shown. Rounding a cutoff can exclude tied scores. '
             'These are internal retrospective estimates. Clinical use would require independent validation.','']
    points=[]
    for family,data in [('Qwen',q),('BiomedBERT',b)]:
        for k,x in data['conditions'].items():
            for t in TARGETS:
                for method in ('oracle','oof'):
                    v=x[method][t]
                    points.append(dict(model=family,condition=k,target=t,method=method,
                                       tau=v.get('tau'),**{f'tau_fold_{i}':v.get('tau_by_fold',[None]*5)[i] for i in range(5)},
                                       **{field:v[field] for field in ['precision','recall','specificity','fp','fn','tn','tp']},
                                       attained=v['recall']>=float(t)))
    export('operating_points.csv',points)
    verify_cutoffs()
    for method,title in [('oracle','Oracle, full test'),('oof','Cross-fitted, pooled held-out folds')]:
        result+=['**'+title+'**','']
        table(result,['Qwen','Target','τ' if method=='oracle' else 'τ range','Recall','Precision','Specificity','FP','FN','Reached'],[
            [MODEL[r['condition']],r['target'],repr(r['tau']) if method=='oracle' else
             '–'.join(repr(fn(r[f'tau_fold_{i}'] for i in range(5))) for fn in (min,max)),
             *(f(r[m]) for m in ('recall','precision','specificity')),r['fp'],r['fn'],'Yes' if r['attained'] else 'No']
            for r in points if r['method']==method and r['model']=='Qwen'])
    misses=', '.join(f"{MODEL[p['condition']]} at {p['target']} ({f(p['recall'])})"
                    for p in points if p['model']=='Qwen' and p['method']=='oof' and not p['attained'])
    result+=[f'The following cross-fitted recall targets were missed by Qwen adapters — {misses}. '
             'The 0.90 target produced 505 false positives and 64 false negatives with verified training, '
             'compared with 718 and 62 for noisy training. The two achieved recalls differ slightly.','',
             '## 2. PHEE external validation','',
             'Blocked. The [named repository](https://huggingface.co/datasets/sarus-tech/phee) and its dataset server returned HTTP 401. '
             'The indexed viewer showed three splits and fields id (string), context (string), is_mult_event (bool) and annotations (list). '
             'One annotations[].events[].event_type example showed Adverse_event. The live schema, splits, negative event definition '
             'and negation/speculation annotations could not be verified. No alternative source or invented labels were used. '
             '[Schema and access record](external_phee/schema_manifest.json)','']
    table(result,['Model','Greedy and ranking metrics','Indication-trap FPR','Negation and speculation','Overlap'],[
        [n,'Unavailable','Unavailable','Unavailable','Unknown'] for n in MODEL.values()])
    result+=['## 3. BiomedBERT vs Qwen3.5-2B','',
             f"{enc['model']} used full supervised fine-tuning, two epochs, constant learning rate 2e-5, seed 42, batch 32 and FP16 mixed precision "
             'on a Tesla T4. The [training manifest](biomedbert_four/manifest.json) records the pinned revision, inputs and epoch traces. '
             'The Qwen runs used the existing LoRA checkpoints. The systems differ in training protocol, model family and prediction rule. '
             'The comparison cannot identify a causal architecture effect. [BiomedBERT metrics](biomedbert_four/metrics.json) '
             'and [independent audit](biomedbert_four/independent_audit.json). '
             'F1 uses the actual greedy Qwen answers and BiomedBERT argmax. All 60 Qwen ties at p_yes = 0.5 decoded No.','']
    table(result,['Model','Condition','F1','Precision','Recall','Specificity','AUROC','AP','Brier','ECE'],[
        [family,MODEL[k],*(f(x['greedy'][m]) for m in ('f1','precision','recall','specificity')),
         *(f(x[m]) for m in ('auroc','auprc','brier','ece'))]
        for family,data in [('Qwen',q),('BiomedBERT',b)] for k,x in data['conditions'].items()])
    result+=['Both systems gained F1 from noisy to verified training. Recall decreased for Qwen and increased for BiomedBERT. '
             'The original verified condition exploited the equivalence of the two corpus annotations. '
             'The clean condition still had higher Qwen AUROC and AP. Single training runs cannot quantify between-run variation. '
             'Sentence resampling also cannot account for possible dependence within source reports.','']
    summary=stage.read(D/'phase_b_datasets/filter_audit.json')
    independent=stage.read(D/'phase_b_datasets/independent_audit.json')
    if independent['filter_audit_sha256']!=stage.sha(D/'phase_b_datasets/filter_audit.json'):
        raise ValueError('Candidate audit stale')
    result+=['## 4. Candidate training sets and filter audit','',
             'A filter true positive is a removed row whose label was deliberately flipped. '
             'Residual noise uses the retained count as denominator. Every candidate preserves the observed labels of retained rows. '
             'Prior matching samples by observed label with seed 777. Its removal statistics are descriptive. '
             'Asymmetric corruption flips 1,089 positive and 283 negative labels using seed 42. '
             '[Filter metrics and exact overlaps](phase_b_datasets/filter_audit.json) and [independent audit](phase_b_datasets/independent_audit.json).','']
    rows=[]
    for k in ('prior_matched_noisy','cleanlab_verified','causal_evidence_verified',
              'asymmetric_fn_noisy','asymmetric_fn_cleanlab','asymmetric_fn_causal'):
        if k not in summary['candidates']:
            continue
        x=summary['candidates'][k]
        link=f'[{k}](phase_b_datasets/{k}.jsonl)'
        rows.append([link,x['rows_retained'],pct(x['positive_prevalence']),x['corrupted_retained'],
                     pct(x['residual_noise_rate']),*(f(x[t]) for t in ('filter_precision','filter_recall','filter_f1')),
                     pct(x['invalid_parse_rate'])])
    table(result,['Upload','Retained','Positive','Errors left','Noise','Filter P','Filter R','Filter F1','Invalid verdict'],rows)
    if summary['pending']:
        result+=['Awaiting '+', '.join(summary['pending'])+'.', '']
    return result


def filter_details():
    base=D/'phase_b_datasets'
    summary=stage.read(base/'filter_audit.json')
    audit=stage.read(base/'independent_audit.json')
    all_names=('prior_matched_noisy','cleanlab_verified','causal_evidence_verified',
               'asymmetric_fn_noisy','asymmetric_fn_cleanlab','asymmetric_fn_causal')
    values=summary['candidates']
    if (summary['pending'] or audit['pending'] or set(values)!=set(all_names)
            or not audit['overlaps_verified'] or audit['normalized_held_out_matches']!=0):
        raise ValueError('All six uploads require complete audits')
    for name in all_names:
        v=values[name]
        if (v['upload_sha256']!=stage.sha(base/(name+'.jsonl')) or
                any(v[k]!=x for k,x in audit['reconstructed'][name].items())):
            raise ValueError('Filter audit mismatch for '+name)
    for root,mapping in [(base,summary['audit_sha256']),(stage.DATA,summary['source_sha256'])]:
        for path,h in mapping.items():
            if stage.sha(root/path)!=h:
                raise ValueError('Changed input '+path)
    for job in ('oof_noise','oof_asym'):
        item=audit['oof'][job]
        if item['cross_fold_overlap'] or item['cleanlab_replay']!='Passed with cleanlab 2.9.0':
            raise ValueError('Missing local replay for '+job)
    a,b=(stage.rows(D/job/'oof.jsonl') for job in ('oof_noise','oof_asym'))
    if any(x['id']!=y['id'] or x['token_sha256']!=y['token_sha256'] for x,y in zip(a,b,strict=True)):
        raise ValueError('OOF input token sequence drift')
    c=stage.read(D/'causal/manifest.json')
    raw=stage.rows(D/'causal/verdicts.jsonl')
    invalid=Counter(r['raw'] for r in raw if not r['valid'])
    malformed=sum(r['verdict'] is None for r in raw)
    if len(raw)!=c['n'] or sum(invalid.values())!=c['invalid'] or malformed>c['invalid']:
        raise ValueError('Causal validity totals')
    reasons=dict(total=len(raw),invalid=c['invalid'],invalid_rate=c['invalid']/len(raw),
                 syntax_failures=malformed,syntax_failure_rate=malformed/len(raw),
                 logical_inconsistencies=c['invalid']-malformed,invalid_raw_counts=dict(invalid),
                 input_sha256=stage.sha(D/'causal/verdicts.jsonl'))
    (D/'causal/response_audit.json').write_text(json.dumps(reasons,indent=2)+'\n',encoding='utf8')
    prior=values['prior_matched_noisy']
    overlap=prior['overlap']
    details=[
        f"Prior matching retained {prior['positives']:,} positive and {prior['negatives']:,} negative observed labels. "
        f"Of those rows, {prior['corrupted_retained']:,} were flipped. The matched subset shares "
        f"{overlap['verified']['exact_text']:,} exact texts with verified, {overlap['random_control']['exact_text']:,} "
        f"with random control, and {overlap['noisy']['exact_text']:,} with noisy. "
        "All six candidates have zero exact or normalized held-out text matches. Normalization used Unicode NFKC, "
        "case folding and collapsed whitespace.",'',
        "The two BiomedBERT filters each received one text and observed-label file. Five stratified folds grouped "
        "identical token sequences together. Local Cleanlab 2.9.0 replay of default prune_by_noise_rate matched every "
        "flag on both [20% noise](oof_noise/oof.jsonl) and [asymmetric noise](oof_asym/oof.jsonl). "
        "Clean labels and relation tables were excluded from the model inputs. "
        "The [asymmetric audit](phase_b_datasets/asymmetric_fn_noise_injection_audit.jsonl) and "
        "[selection record](phase_b_datasets/selection_audit.jsonl) allow row-by-row reconstruction.",'',
        f"The frozen {c['model']} model (revision {c['revision']}) processed {c['n']:,} ID and text pairs once "
        f"on {c['gpu']} in FP16 with thinking disabled. The [manifest](causal/manifest.json) records "
        f"{c['inference_seconds']:.2f} s for inference and {c['total_seconds']:.2f} s including setup. "
        "Each [response](causal/verdicts.jsonl) specifies drug, adverse effect, explicit link and ADE or NON_ADE. "
        f"The [response audit](causal/response_audit.json) found {malformed:,} syntax failures and "
        f"{c['invalid']-malformed:,} internal contradictions. All {c['invalid']:,} invalid verdicts were treated as "
        "abstentions and the source rows retained in both noise regimes. "
        "Only contradictions between a valid verdict and an observed label led to removal.",'',
        '### Removal errors by direction','',
        'An injected positive-to-negative flip simulates a missed ADE. A negative-to-positive flip simulates a false report. '
        'Counts below show flips removed over flips injected. These are simulated label errors. '
        'The filter audit does not measure downstream held-out performance.','']
    comparisons=[]
    decisions=stage.rows(base/'selection_audit.jsonl')
    errors={False:stage.rows(stage.DATA/'noise_injection_audit.jsonl'),
            True:stage.rows(base/'asymmetric_fn_noise_injection_audit.jsonl')}
    for k in all_names:
        x=values[k]
        asym=k.startswith('asymmetric_fn_')
        fn,fp=(1089,283) if asym else (707,2845)
        removed_fn=fn-x['retained_positive_to_negative']
        removed_fp=fp-x['retained_negative_to_positive']
        removed=Counter((row['original_label'],row['label']) for row,pick in
                        zip(errors[asym],decisions,strict=True) if not pick['retained'][k])
        if (removed[1,0]!=removed_fn or removed[0,1]!=removed_fp or
                removed_fn+removed_fp!=x['filter_confusion']['tp'] or
                removed[0,0]+removed[1,1]!=x['filter_confusion']['fp']):
            raise ValueError('Direction totals differ')
        comparisons.append([k,f'{removed_fn:,}/{fn:,}',f'{removed_fp:,}/{fp:,}',
                            removed[1,1],removed[0,0]])
    table(details,['Condition','Positive → negative removed','Negative → positive removed',
                   'Unflipped ADEs lost','Unflipped negatives lost'],comparisons)
    a=values['asymmetric_fn_cleanlab']
    details+=[f"Of {a['corrupted_retained']} residual asymmetric Cleanlab errors, "
              f"{a['retained_positive_to_negative']} were missed ADEs. Its retained positive fraction fell from "
              f"{pct(values['asymmetric_fn_noisy']['positive_prevalence'])} to {pct(a['positive_prevalence'])}. "
              "Dropping errors cannot restore their missing positive supervision. Measure downstream sensitivity explicitly.",'']
    return details


def verify_handoff():
    count=protected_files()
    receipts={}
    for job in stage.TARGETS:
        folder,manifest=verify_job(job)
        receipt=stage.read(D/'staging'/job/'receipt.json')
        receipts[job]=dict(ref=receipt['ref'],finished=manifest['finished'],gpu=manifest['gpu'],
                           directory=folder.name,files=receipt['files'])
    q=stage.read(D/'logits_four/metrics.json')['conditions']
    old=stage.read(stage.DATA/'kaggle_four/final_results.json')
    for key,x in q.items():
        historical=old['baseline' if key=='noisy' else key]
        for metric in ('f1','precision','recall','specificity','accuracy','invalid_count'):
            if abs(historical[metric]-x['greedy'][metric])>1e-12:
                raise ValueError('Archived metric difference '+key+' '+metric)
    bert=stage.read(D/'biomedbert_four/manifest.json')
    for job in ('oof_noise','oof_asym'):
        cv=stage.read(D/job/'manifest.json')
        for field in ('checkpoint','seed','lr','epochs','batch_size','optimizer','weight_decay','scheduler',
                      'tokenizer','max_length','truncation','deterministic_algorithms'):
            if cv[field]!=bert[field]:
                raise ValueError(job+' changed '+field)
    tied=[r for name in MODEL for r in stage.rows(D/'logits_four'/(name+'.jsonl')) if r['p_yes']==0.5]
    if len(tied)!=60 or any(r['greedy_pred']!=0 for r in tied):
        raise ValueError('Check greedy tie rule')
    if [(q[k]['oof']['0.90']['fp'],q[k]['oof']['0.90']['fn']) for k in ('verified','noisy')]!=[(505,64),(718,62)]:
        raise ValueError('Cross-fitted thresholds changed')
    return dict(checked=datetime.datetime.now().astimezone().isoformat(),
                protected_files_unchanged=count,jobs=receipts,greedy_ties_decoded_no=len(tied),
                original_greedy_metrics='matched',bert_settings_across_jobs='matched',
                threshold_tables_replayed=verify_cutoffs(),external_phee=stage.read(D/'external_phee/schema_manifest.json')['status'])


def publish(lines):
    handoff=verify_handoff()
    lines+=['### Verification record','',
            'The five private Kaggle T4 runs have locally checked source snapshots, input hashes and download receipts. '
            'Both model score audits passed. Replaying the exported cutoffs reproduced all 48 confusion matrices. '
            f"The {handoff['protected_files_unchanged']} protected files retained their recorded hashes and modification times. "
            'See the [handoff checks](handoff_checks.json), [protected file inventory](immutable_reference.json) '
            'and [timestamped work log](PROGRESS.md).','']
    body='\n'.join(lines)
    for path in re.findall(r'\]\(([^)]+)\)',body):
        if path!='handoff_checks.json' and not path.startswith('https://') and not (D/path).exists():
            raise ValueError('Broken handoff link '+path)
    target=D/'PHASE_A_AND_ZERO_ORACLE_FILTER_BRIEF.md'
    target.write_text(body,encoding='utf8',newline='\n')
    handoff['sha256']={p.relative_to(D).as_posix():stage.sha(p) for p in [
        target,D/'operating_points.csv',D/'external_phee/schema_manifest.json',D/'causal/response_audit.json',
        D/'phase_b_datasets/filter_audit.json',D/'phase_b_datasets/independent_audit.json',
        *[D/sub/f for sub in ('biomedbert_four','logits_four') for f in ('metrics.json','independent_audit.json')]]}
    (D/'handoff_checks.json').write_text(json.dumps(handoff,indent=2)+'\n',encoding='utf8')
    stage.log('Checked all five job receipts and the protected inventory. Saved '+target.name+
              ' and handoff_checks.json. PHEE remains blocked. No Adaption operation.')


def recommendations():
    return [
        '## 5. Recommended Phase B runs','',
        'I recommend four future Qwen LoRA runs, in this order. None was submitted or trained in this phase. '
        'Use the original training settings and test protocol. Keep positive-class F1 as the primary outcome and '
        'report precision, recall and calibration alongside it.','',
        '1. **prior_matched_noisy** — Compare with verified at identical row and observed class counts. '
        'The texts still differ and matching alone reduced residual corruption to 14.8568%.',
        '2. **cleanlab_verified** — Compare with noisy, random control and the original verified reference. '
        'This tests how much of the gain persists when filtering uses only noisy training data.',
        '3. **asymmetric_fn_noisy** — Establish the unfiltered baseline for the missed-ADE simulation.',
        '4. **asymmetric_fn_cleanlab** — Compare with run 3, particularly the number of missed ADEs. '
        'The training subset lost 274 unflipped positives, so lower training noise does not guarantee better recall.','',
        'Defer both causal subsets. The frozen model discarded 1,786 unflipped ADEs under the original noise and '
        '1,513 under asymmetric noise. In the latter case it caught only 229 of 1,089 missed ADEs and left '
        'a positive fraction of 6.7142%. These are measured selection effects. Downstream results remain unknown.','',
        'These six files already contain prompt and completion fields. A future launcher must accept that format directly '
        'and keep the original four runs and their records intact. Each training submission requires separate approval.','']


if __name__=='__main__':
    publish(build()+filter_details()+recommendations())

