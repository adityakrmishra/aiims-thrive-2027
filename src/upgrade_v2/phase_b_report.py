"""Generate paper tables solely from the already audited Phase B files."""
import csv
import json
import re
from statistics import median
from datetime import datetime
from pathlib import Path

from report import protected_files, table
from stage import OUT, DATA, read, rows, sha, log
from phase_b_train import STATE, SELECTED, TEST_SHA, require, SOURCE

D=OUT/'kaggle_phase_b'
ORIGINAL=('clean','noisy','random_control','verified')
NAMES=ORIGINAL+SELECTED
TARGETS=('0.80','0.85','0.90')
LABEL=dict(zip(NAMES,['Clean','Noisy','Random removal','Oracle verified','Prior matched',
                       'Cleanlab','FN-heavy noisy','FN-heavy Cleanlab'],strict=True))


def export(name,entries):
    with (D/name).open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=entries[0].keys())
        w.writeheader()
        w.writerows(entries)


def exact(x):
    return f'{x:.5f}'


def interval(x):
    return f"{x['delta']:+.5f} [{x['ci_95_lower']:+.5f}, {x['ci_95_upper']:+.5f}]"


def raw(k):
    return (OUT/'logits_four' if k in ORIGINAL else D)/(k+'.jsonl')


def verify():
    count=protected_files()
    audit=read(D/'independent_audit.json')
    m=read(D/'metrics.json')
    c=read(D/'comparisons.json')
    state=read(STATE)
    a=read(OUT/'phase_b_checkpoint_audit.json')
    require(sha(STATE)==a['metadata_sha256'] and set(a['phase_b'])==set(SELECTED),'Training state drift')
    require(audit['status']=='passed' and audit['n_predictions']==25080 and
            tuple(m['conditions'])==NAMES and tuple(state['selected_conditions'])==SELECTED and
            set(c['comparisons'])==set(audit['comparisons_checked']) and
            len(c['comparisons'])==8 and c['seed']==42 and c['n_bootstrap']==10000,
            'Incomplete or unaudited tables')
    for name,h in audit['input_sha256'].items():
        p=raw(Path(name).stem) if Path(name).stem in NAMES else DATA/name if name=='held_out_test.jsonl' else D/name
        require(sha(p)==h,'Scoring input changed '+name)
    receipt=read(D/'download_receipt.json')
    for name,h in receipt['files'].items():
        require(sha(D/name)==h,'Retrieved file changed '+name)
    require(sha(DATA/'held_out_test.jsonl')==TEST_SHA,'Test changed')
    original=read(DATA/'trained_models.json')
    for k in SOURCE:
        require(sha(DATA.parent/original[k]['checkpoint_archive'])==original[k]['checkpoint_sha256'],k)
    for k,e in state['runs'].items():
        require(e['verified_at'] and sha(OUT/e['checkpoint_archive'])==a['phase_b'][k]['archive_sha256']
                and e['tensors']==192,k+' verification')
    return count,audit,m,c,state


def diagnostic(m,man,state):
    """Post-hoc check of identical confusion counts in two distinct conditions."""
    keys=('prior_matched_noisy','asymmetric_fn_noisy')
    batch={k:rows(raw(k)) for k in keys}
    u,v=keys
    paired=list(zip(batch[u],batch[v],strict=True))
    require(all((a['id'],a['gold'])==(b['id'],b['gold']) for a,b in paired),'Pair alignment')
    report=dict(conditions={},n=len(paired),
                greedy_disagreements=[a['id'] for a,b in paired if a['greedy_pred']!=b['greedy_pred']],
                raw_disagreements=sum(a['raw']!=b['raw'] for a,b in paired),
                probability_disagreements=sum(a['p_yes']!=b['p_yes'] for a,b in paired),
                common_positive_predictions=[a['id'] for a,b in paired if a['greedy_pred']==b['greedy_pred']==1])
    for k,samples in batch.items():
        e=state['runs'][k]
        g=m['conditions'][k]['greedy']
        ids=[r['id'] for r in samples if r['raw']=='Yes']
        require(len(ids)==g['tp']+g['fp'] and
                all(r['greedy_pred']==int(r['yes_logit']>r['no_logit']) for r in samples),'Response agreement')
        report['conditions'][k]=dict(archive_sha256=e['archive_sha256'],training_sha256=state['inputs'][k]['sha256'],
                   experiment_id=e['experiment_id'],inference_fp16_sha256=man['loaded_adapter_sha256'][k],
                   predictions_sha256=sha(raw(k)),positive_ids=ids,median_p_yes=median(x['p_yes'] for x in samples),
                   tied_logits=sum(x['yes_logit']==x['no_logit'] for x in samples),
                   true_positives=g['tp'],false_positives=g['fp'],false_negatives=g['fn'])
    for field in ('archive_sha256','training_sha256','experiment_id','inference_fp16_sha256','predictions_sha256'):
        require(report['conditions'][u][field]!=report['conditions'][v][field],'Duplicate '+field)
    (D/'greedy_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return report


def main():
    count,audit,m,c,s=verify()
    x=m['conditions']
    man=read(D/'manifest.json')
    diag=diagnostic(m,man,s)
    base=x['noisy']['greedy']
    cl=x['cleanlab_verified']['greedy']
    fn=x['asymmetric_fn_cleanlab']['greedy']
    pair=c['comparisons']['cleanlab_verified_vs_noisy']
    intro=['# Phase B complete results brief','',
           '## Scope and training','',
           'Four new Qwen3.5-2B LoRA adapters and four previously evaluated controls were compared on '
           'the same [3,135 ADE sentences](../../held_out_test.jsonl), including 641 positives and 2,494 negatives. '
           'All four original prediction files were reused, with their Phase A hashes checked. '
           'The external analysis is blocked.','',
           'The [training record](../trained_models_phase_b.json) and [checkpoint audit](../phase_b_checkpoint_audit.json) '
           'record the exact settings, IDs, archive digests and tensor counts. Each run used the original all-linear request '
           'resolved to q/k/v/o/gate/up/down, rank 16, alpha 32, dropout 0, one epoch, learning rate 1e-5, cosine schedule, '
           'warmup 0.1, weight decay 0, no synthetic augmentation and one AutoScientist iteration. '
           'The server selected the batch size. [Selection and error audit](../phase_b_datasets/filter_audit.json).','']
    intro[2:2]=['## Main finding','',
          f"Under 20% injected label noise, out-of-fold Cleanlab filtering raised greedy ADE F1 from "
          f"{exact(base['f1'])} to {exact(cl['f1'])} (paired ΔF1 and 95% CI {interval(pair['f1'])}). "
          f"False positives fell from {base['fp']} to {cl['fp']}, while missed ADEs rose from {base['fn']} to {cl['fn']}. "
          f"Under asymmetric noise, filtered training still missed {fn['fn']} of 641 ADEs. "
          "The direction and size of the effect depend on the noise regime and decision rule. "
          "[Held-out outcomes](metrics.json) and [paired estimates](comparisons.json).",'']
    table(intro,['New condition','Training rows','Positive','Optimizer steps','Tensors','Archive SHA-256'],[
        [f"[{k}](../phase_b_datasets/{k}.jsonl)",r['num_rows'],s['inputs'][k]['positives'],
         r['steps'],r['tensors'],r['archive_sha256']] for k,r in s['runs'].items()])
    intro+=['The first request for asymmetric_fn_cleanlab returned HTTP 429. After a cooldown, '
            'fresh duplicate checks and explicit authorization, one additional request used the same dataset and key. '
            'The [work log](../PROGRESS.md) records the sequence.','',
            '## Held-out ADE performance','',
            f"The [evaluation manifest](manifest.json) records {man['model']} revision {man['revision']}, "
            f"{man['gpu']}, FP16, the original prompt and chat template, thinking disabled and greedy decoding capped at "
            'eight tokens. Each model was unloaded before the next was loaded. The on-device adapter fingerprints are distinct. '
            'Greedy scores use the decoded answer, including invalid responses as errors. '
            'Condition links open the raw prediction files. [Full metric records](metrics.json) and [CSV](ade_metrics.csv).','']
    values=[]
    for k,r in x.items():
        g=r['greedy']
        values.append(dict(condition=k,**{f:g[f] for f in ('f1','precision','recall','specificity','accuracy',
                          'balanced_accuracy','invalid_count','tp','tn','fp','fn')},
                        **{f:r[f] for f in ('auroc','auprc','brier','ece')}))
    export('ade_metrics.csv',values)
    table(intro,['Condition','F1','Precision','Recall','Specificity','Accuracy','Balanced accuracy','Invalid','TP','TN','FP','FN'],
        [[f"[{r['condition']}](" + ('../logits_four/' if r['condition'] in ORIGINAL else '')+r['condition']+'.jsonl)',
          *[exact(r[f]) for f in ('f1','precision','recall','specificity','accuracy','balanced_accuracy')],
          *[r[f] for f in ('invalid_count','tp','tn','fp','fn')]] for r in values])
    intro+=['### Ranking, calibration and sensitivity targets','',
            'First-token logits for bare Yes (9175) and No (2665) were renormalized over those two tokens. '
            'AP denotes non-interpolated average precision. Positive-class ECE uses ten equal-width bins. '
            'Lower Brier scores and ECE are better. The last three columns use the highest inclusive threshold '
            'reaching the target on the full test set. These values are retrospective. [Source](metrics.json).','']
    table(intro,['Condition','AUROC','AP','Brier','ECE','P@80','P@85','P@90'],
          [[LABEL[k],*[exact(r[t]) for t in ('auroc','auprc','brier','ece')],
            *[exact(r['oracle'][t]['precision']) for t in TARGETS]] for k,r in x.items()])
    points=[]
    for k,r in x.items():
        for approach in ('oracle','oof'):
            for t in TARGETS:
                v=r[approach][t]
                points.append(dict(condition=k,approach=approach,target=t,tau=v.get('tau'),
                      **{f'tau_fold_{i}':z for i,z in enumerate(v.get('tau_by_fold',[None]*5))},
                      **{f:v[f] for f in ('precision','recall','specificity','fp','fn','tp','tn')},
                      reached=v['recall']>=float(t)))
    export('thresholds.csv',points)
    with (D/'thresholds.csv').open(encoding='utf8',newline='') as fp:
        decoded=list(csv.DictReader(fp))
    require(len(decoded)==48,'Cutoff table incomplete')
    samples={k:rows(raw(k)) for k in NAMES}
    for p in decoded:
        tp=fp=0
        for item,fold in zip(samples[p['condition']],m['fold_by_id'],strict=True):
            decision=item['p_yes']>=float(p['tau'] or p[f'tau_fold_{fold}'])
            tp+=int(decision and item['gold']==1)
            fp+=int(decision and item['gold']==0)
        require((tp,fp,641-tp,2494-fp)==tuple(int(p[f]) for f in ('tp','fp','fn','tn')),'Threshold export drift')
    intro+=['Five-fold cross-fitting selected cutoffs on the other four folds, then pooled held-out decisions. '
            'Cells show precision / achieved recall. An asterisk marks a missed target. '
            '[All 48 operating points](thresholds.csv) include the exact cutoffs, specificities and error counts.','']
    def cell(v,target):
        return f"{v['precision']:.5f} / {v['recall']:.5f}"+('∗' if v['recall']<float(target) else '')
    table(intro,['Condition','Target 0.80','Target 0.85','Target 0.90'],
          [[LABEL[k],*[cell(r['oof'][t],t) for t in TARGETS]] for k,r in x.items()])
    intro+=['## Paired contrasts','',
            'First condition minus second. Percentile 95% intervals use 10,000 paired sentence resamples with seed 42. '
            'Exact two-sided McNemar p-values test discordant greedy correctness, a different outcome from F1 and ranking. '
            'Discordances are first-only correct / second-only correct. All intervals and tests are unadjusted. '
            '[Full comparisons and missing contrasts](comparisons.json) and [CSV](paired_contrasts.csv).','']
    pairs=[]
    entries=[]
    for name,z in c['comparisons'].items():
        a,b=name.split('_vs_')
        v=z['mcnemar']
        pairs.append([LABEL[a]+' vs '+LABEL[b],*[interval(z[f]) for f in ('f1','auroc','auprc')],
                      f"{v['first_only_correct']} / {v['second_only_correct']}",f"{v['p_value']:.7g}"])
        entries.append(dict(first=a,second=b,
                     **{f+'_'+key:val for f in ('f1','auroc','auprc') for key,val in z[f].items()},**v))
    export('paired_contrasts.csv',entries)
    table(intro,['Contrast','ΔF1 [95% CI]','ΔAUROC [95% CI]','ΔAP [95% CI]','Discordances','McNemar p'],pairs)

    phee=read(OUT/'phase_b_phee_access.json')
    require(phee['api']==phee['parquet']==401 and man['external_phee']['status']=='BLOCKED','PHEE access changed')
    intro+=['## Interpretation and limits','',
           '### Identical confusion counts in two conditions','',
           'Prior-matched and unfiltered FN-heavy training each produced eight Yes answers, including seven true positives. '
           f"They shared {len(diag['common_positive_predictions'])} positive predictions. "
           f"The greedy answers differed on {len(diag['greedy_disagreements'])} rows and the probabilities differed on "
           f"{diag['probability_disagreements']:,} rows. The training files, experiments, archive hashes, FP16 weight "
           'fingerprints and raw prediction files are distinct. Both models ranked many positives above negatives '
           'while rarely emitting Yes. The low greedy recall is real. Its training-level cause remains unresolved. '
           '[Row IDs and fingerprints](greedy_diagnostic.json).','',
           '### Sensitivity and study design','',
           'Cleanlab on the original noise had the highest observed F1 among these eight Qwen conditions. '
           'Compared with oracle verification, it detected 65 more ADEs and generated 69 more false positives. '
           'F1 weights the positive class, while McNemar counts corrections and regressions across both classes. '
           'This distinction explains why the positive F1 interval can coexist with similar overall accuracy. '
           'At the cross-fitted 0.90 recall target, Cleanlab reached only 0.89392. '
           '[Greedy confusion counts](ade_metrics.csv), [cutoff results](thresholds.csv) and [paired comparisons](comparisons.json).','',
           'The prior-matched and oracle-verified conditions both have 14,209 training examples with 2,923 observed '
           'positives. They share 12,098 exact texts. The matched control retains 2,111 injected label errors. '
           'This controls size and observed prevalence, while sentence composition remains different. '
           'The oracle uses the known agreement between corpus annotations. Cleanlab instead used out-of-fold '
           'BiomedBERT probabilities with access only to noisy labels and text. '
           '[Training subset evidence](../phase_b_datasets/filter_audit.json).','',
           'FN-heavy noise was simulated by flipping 1,089 positive labels and 283 negative labels. '
           'The FN-heavy Cleanlab condition is a separate observed-label filter. The asymmetric oracle and causal-evidence '
           'adapters were outside the authorized selection. Their seven unavailable comparisons are listed in '
           '[comparisons.json](comparisons.json). The two contrasts involving FN-heavy Cleanlab are exploratory.','',
           'Each condition represents one training run. The intervals describe sentence sampling variability conditional '
           'on these checkpoints. They omit training variability and possible dependence within publication. '
           'Repeated use of the same held-out split also limits confirmatory interpretation.','',
           '### External PHEE evaluation','',
           'Blocked for all conditions. Phase A produced only a [schema and access record](../external_phee/schema_manifest.json). '
           'The [new check](../phase_b_phee_access.json) again returned HTTP 401 for the Hub and parquet endpoints. '
           'No external scores, overlap counts, indication-trap or negation estimates are available. '
           'Generalization outside ADE Corpus V2 remains untested.','',
           '## Audit trail','',
           f"The [independent score audit](independent_audit.json) verified {audit['n_predictions']:,} raw predictions "
           f"and {audit['checked_numeric_values']:,} numeric entries across eight adapters. Maximum absolute error "
           f"was {audit['max_absolute_error']:.5g}. All 48 exported threshold decisions reproduced the recorded confusion counts. "
           f"The [protected inventory](../immutable_reference.json) still matches all {count} original files by digest and modification time. "
           "The [download receipt](download_receipt.json) identifies the private Kaggle version and file hashes. "
           "The [archived manifest](../logits_four/manifest.json) records original model settings and hashes.",'']
    body='\n'.join(intro)
    for link in re.findall(r'\]\(([^)]+)\)',body):
        require((D/link).is_file(),'Broken path '+link)
    path=D/'PHASE_B_COMPLETE_RESULTS_BRIEF.md'
    path.write_text(body,encoding='utf8',newline='\n')
    data=dict(verified=datetime.now().astimezone().isoformat(),protected=count,
              files={p.name:sha(p) for p in D.iterdir() if p.is_file() and p.name!='brief_checks.json'})
    (D/'brief_checks.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    log('Phase B saved Markdown and full-precision CSVs. Checked file links, thresholds, score audit, receipts and protected files.')


if __name__=='__main__':
    main()
