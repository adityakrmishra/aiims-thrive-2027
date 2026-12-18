"""Offline preflight. Run from the external_phee directory with Python -B."""
from collections import Counter
import sys,unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import build_dataset as ds
import stage_external as runner
import score_external as score
import audit_external as audit
import numpy as np

class TestPHEE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=ds.lines(ds.ROOT/'evaluation.jsonl')
        cls.manifest=ds.read(ds.ROOT/'dataset_manifest.json')

    def test_source_reconstruction(self):
        # Re-index independently of the dataset builder, exclude any ADE match first.
        fmt=lambda t:' '.join(t.casefold().split())
        ade={fmt(r['text']) for k in ('baseline_train','held_out_test')
             for r in ds.lines(ds.DATA/(k+'.jsonl'))}
        seen=set()
        expected=[]
        counts=Counter()
        for split in ['train','dev','test']:
            for x in ds.lines(ds.OFFICIAL/(split+'.json')):
                events=[e for a in x['annotations'] for e in a['events']]
                kinds={e['event_type'] for e in events}
                text=x['context']
                if fmt(text) in ade:
                    counts['ade']+=1
                elif len(kinds)!=1:
                    counts['mixed']+=1
                elif fmt(text) not in seen:
                    seen.add(fmt(text))
                    expected.append(dict(id=len(expected),text=text,label=int(kinds=={'Adverse_event'}),
                        negated=any(e.get('Negated',{}).get('value') for e in events),
                        speculative=any(e.get('Speculated',{}).get('value') for e in events),
                        source_id=x['id'],split=split))
        self.assertEqual(expected,self.records)
        self.assertEqual(counts,{'ade':4180,'mixed':13})
        self.assertEqual(len(seen),634)
        self.assertTrue(ade.isdisjoint(seen))
        self.assertEqual(Counter(r['label'] for r in expected),{1:444,0:190})
        self.assertEqual([sum(r[k] for r in expected) for k in ('negated','speculative')],[27,128])

    def test_manifest_replay(self):
        ds.build()
        self.assertEqual(ds.sha(ds.ROOT/'evaluation.jsonl'),self.manifest['evaluation_sha256'])
        self.assertEqual(self.manifest['source']['event_counts'],
                         {'Adverse_event':4485,'Potential_therapeutic_event':534})
        self.assertEqual(self.manifest['source']['mixed'],110)
        self.assertEqual(self.manifest['overlapping_mixed'],97)

    def test_unknown_schema(self):
        e=ds.lines(ds.OFFICIAL/'dev.json')[0]
        e['annotations'][0]['events'][0]['event_type']='unknown'
        with self.assertRaises(ValueError):ds.parse_json(e)

    def test_staged_only_text(self):
        inputs=ds.lines(runner.DATASET/runner.BLIND)
        self.assertEqual(inputs,[dict(id=r['id'],text=r['text']) for r in self.records])
        self.assertEqual(len(set(ds.read(runner.STAGING/'plan.json')['weights'].values())),8)
        self.assertTrue(ds.read(runner.KERNEL/'kernel-metadata.json')['is_private'])
        for k in ('id','text'):
            with self.assertRaises(ValueError):
                runner.blind_records([dict(x,**{k:0 if k=='id' else 'duplicate'}) for x in self.records])

    def test_metric_reconstruction(self):
        y=np.array([1,0,0,1,1,0,1,0,0,1,0,1])
        pred={k:np.roll(y,i).copy() for i,k in enumerate(score.NAMES)}
        pred['clean'][1]=-1
        p={k:np.clip(.2+.4*v,.1,.9) for k,v in pred.items()}
        flags={'negated':y==0,'speculative':y==1}
        out=score.summarize(y,pred,p,flags,{})
        self.assertEqual(out['conditions']['clean']['greedy']['invalid_count'],1)
        self.assertAlmostEqual(out['conditions']['clean']['subgroups']['indication_trap']['fpr'],1/6)
        pairs=score.contrasts(y,pred,p,out,replicates=400)['comparisons']
        other=audit.compare_pairs(y,{k:np.where(v==-1,1-y,v) for k,v in pred.items()},p,repeats=400)
        if 'comparisons' in other:other=other['comparisons']
        self.assertEqual(len(pairs),6)
        for k,v in pairs.items():
            for stat in ('f1','auroc','auprc','mcnemar'):
                for name,num in v[stat].items():
                    self.assertAlmostEqual(num,other[k][stat][name],places=12)

if __name__=='__main__':
    unittest.main()
