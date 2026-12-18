"""Offline checks only. Uses no training client or network credentials."""
import json
import tempfile
import sys
import unittest
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'/'upgrade_v2'))
import candidates as c
import stage
import metrics
import audit_metrics
import causal_job
import report
from unittest.mock import patch


class TestDesign(unittest.TestCase):
    def test_exact_priors_and_disjoint_sets(self):
        noisy,keep,clean,asym,audit,test=c.prepare()
        held={c.normalize(x['text']) for x in test}
        self.assertEqual(Counter(x['label'] for x in test),{1:641,0:2494})
        for x in [clean,noisy,asym,c.read(c.DATA/'random_control_train.jsonl'),c.read(c.DATA/'verified_train.jsonl')]:
            self.assertTrue(held.isdisjoint(c.normalize(r['text']) for r in x))
        self.assertEqual(len(keep),14209)
        self.assertEqual(Counter(noisy[i]['label'] for i in keep),{1:2923,0:11286})
        self.assertEqual(keep,c.prior_matched_ids(noisy))
        self.assertEqual(Counter(r['original_label'] for r in audit if r['was_flipped']),{1:1089,0:283})
        self.assertEqual(c.read(c.OUT/'prior_matched_noisy.jsonl'),[c.upload(noisy[i]) for i in sorted(keep)])
        self.assertEqual(c.read(c.OUT/'asymmetric_fn_noisy.jsonl'),[c.upload(r) for r in asym])

    def test_isolated_payloads(self):
        for job in ('oof_noise','oof_asym','causal'):
            mapping=stage.private_input(job)
            blind=job=='causal'
            fname='sentences.jsonl' if blind else 'train.jsonl'
            self.assertEqual(list(mapping),[fname])
            data=list(map(json.loads,mapping[fname].splitlines()))
            self.assertEqual(len(data),17761)
            self.assertTrue(all(set(r)==({'id','text'} if blind else {'label','text'}) for r in data))
            dataset=stage.OUT/'staging'/job/'dataset'
            if dataset.exists():
                self.assertEqual({x.name for x in dataset.iterdir()},{fname,'dataset-metadata.json'})
                self.assertEqual((dataset/fname).read_bytes(),mapping[fname])
        for extra in ('original_label','drug','effect','relation','was_flipped','flagged'):
            with self.assertRaises(ValueError):
                c.check_rows([{'text':'blinded','label':1,extra:False}])

    def test_reject_oof_leakage(self):
        xs=[dict(text=str(i),label=i%2) for i in range(10)]
        scores=[dict(id=i,label=i%2,p_yes=.52,fold=i//2,flagged=False,token_sha256=f'{i:064x}')
                for i in range(10)]
        self.assertEqual(c.oof_flags(xs,scores),set())
        scores[3]['token_sha256']=scores[0]['token_sha256']
        with self.assertRaises(ValueError):c.oof_flags(xs,scores)

    def test_causal_invalid_output_abstains(self):
        parse=causal_job.parse
        raw=['1,1,1,ADE','1,0,0,NON_ADE','0,0,1,ADE','???','1,1,1,NON_ADE']
        xs=[dict(text=str(i),label=int(i!=0)) for i in range(len(raw))]
        self.assertEqual(c.causal_flags(xs,[parse(i,r) for i,r in enumerate(raw)]),({0,1},{2,3,4}))

    def test_reconstruction(self):
        with tempfile.TemporaryDirectory(dir=stage.OUT) as tmp:
            p=Path(tmp)
            for k,cond in enumerate(metrics.CONDITIONS):
                batch=[dict(id=i,gold=int(i%3==0),greedy_pred=None if i==k else i%2,
                            p_yes=((i*7+k)%11)/10) for i in range(45)]
                (p/(cond+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in batch))
            report=metrics.analyze(p)
            self.assertEqual(audit_metrics.audit(p)['status'],'passed')
            for row in report['conditions'].values():
                self.assertEqual(row['greedy']['invalid_count'],1)
                for target,stats in row['oracle'].items():
                    self.assertGreaterEqual(stats['recall'],float(target))
                    self.assertEqual(len(row['oof'][target]['tau_by_fold']),5)
            report['conditions']['clean']['auprc']+=.01
            (p/'metrics.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):audit_metrics.audit(p)

    def test_ece_bins(self):
        p=np.array([0.,.1,.5,np.nextafter(.9,0.),.9,1.])
        counts=[r['n'] for r in metrics._calibration(np.array([0,0,0,1,1,1]),p)['bins']]
        self.assertEqual(counts,[1,1,0,0,0,1,0,0,1,2])

    def test_export_precision_and_score_ties(self):
        with tempfile.TemporaryDirectory(dir=stage.OUT) as tmp, patch.object(report,'D',Path(tmp)):
            for folder in ('logits_four','biomedbert_four'):
                p=Path(tmp)/folder
                p.mkdir()
                # Greedy ties decode No. All scores are exactly on an inclusive cutoff.
                for cond in metrics.CONDITIONS:
                    prob=0.5 if cond=='clean' else 0.22000709974589314
                    batch=[dict(id=i,gold=i%2,greedy_pred=0,p_yes=prob) for i in range(20)]
                    (p/(cond+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in batch))
                data=metrics.analyze(p,bootstrap=False)
                self.assertEqual(data['conditions']['clean']['greedy']['tp'],0)
                self.assertEqual(data['conditions']['clean']['oracle']['0.90']['tp'],10)
            rows=[]
            for family in ('Qwen','BiomedBERT'):
                for cond,x in data['conditions'].items():
                    for method in ('oracle','oof'):
                        for target,pt in x[method].items():
                            rows.append(dict(model=family,condition=cond,method=method,target=target,
                                             tau=pt.get('tau'),**{f'tau_fold_{i}':v for i,v in
                                             enumerate(pt.get('tau_by_fold',[None]*5))},
                                             **{k:pt[k] for k in ('tp','tn','fp','fn')}))
            report.export('operating_points.csv',rows)
            self.assertEqual(report.verify_cutoffs(),48)
            for r in rows:
                if r['method']=='oracle':
                    r['tau']=round(r['tau'],5)
            report.export('operating_points.csv',rows)
            with self.assertRaisesRegex(ValueError,'Precision lost'):
                report.verify_cutoffs()

    def test_filter_rejects_wrong_ids_and_ground_truth(self):
        xs=[dict(text='example',label=0)]
        r=causal_job.parse(0,'1,1,1,ADE')
        for invalid in ([],[r,r],[dict(r,id=1)],[dict(r,original_label=1)],[dict(r,relation=True)]):
            with self.assertRaises(ValueError):
                c.causal_flags(xs,invalid)


if __name__=='__main__':
    unittest.main()
