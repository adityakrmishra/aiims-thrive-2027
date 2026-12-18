"""Derive the frozen binary PHEE evaluation set, without model predictions."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import hashlib,json,re,zipfile

DATA=Path(__file__).resolve().parents[3]/'data'
ROOT=DATA/'upgrade_v2/external_phee_github'
OFFICIAL=ROOT/'official'
POS='Adverse_event'
NEG='Potential_therapeutic_event'
SPLITS=('train','dev','test')
FLAGS={'negated':'Negated','speculative':'Speculated'}
REV='41489b08675d0b63a1eb7cd4f2d1946952833eb1'


def check(ok,msg):
    if not ok:raise ValueError(msg)


def normalize(text):
    return ' '.join(text.casefold().split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(b) for b in path.read_bytes().splitlines()]


def write(path,data):
    if path.exists():
        check(path.read_bytes()==data,'Changed file '+str(path))
    else:
        with path.open('xb') as fp:fp.write(data)


def jsonl(path,entries):
    write(path,b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in entries))


def repository():
    src=read(ROOT/'source_tree.json')
    check(src['commit']==REV and not src['tree']['truncated'],'Unexpected release')
    return {x['path']:x['sha'] for x in src['tree']['tree'] if x['type']=='blob'}


def git_check(tree,path,data):
    header=b'blob '+str(len(data)).encode()+b'\0'
    check(hashlib.sha1(header+data).hexdigest()==tree[path],'Git SHA mismatch '+path)


def parse_json(x):
    check(set(x)=={'id','context','is_mult_event','annotations'} and x['context'].strip(),'Record schema')
    check(len(x['annotations'])==1 and set(x['annotations'][0])=={'events'},'Annotation schema')
    events=x['annotations'][0]['events']
    kinds=Counter(e['event_type'] for e in events)
    check(kinds and set(kinds)<={POS,NEG},'Missing or unknown event type')
    tags={}
    for field,key in FLAGS.items():
        for e in events:
            if key in e:check(type(e[key]['value']) is bool,'Nonboolean attribute')
        tags[field]=any(e.get(key,{}).get('value',False) for e in events)
    return events,kinds,tags


def brat(zipdata,tree,split,x,kinds):
    root='data/clean/'+split+'/'+x['id']
    def text(suffix):
        path=root+suffix
        data=zipdata.read(path)
        git_check(tree,path,data)
        return data.decode('utf8')
    check(x['context']==text('.txt').strip(),'Context discrepancy')
    annotations=text('.ann').splitlines()
    ids={s.split('\t')[0]:s.split('\t')[1].split(':')[0] for s in annotations if s.startswith('E')}
    check(Counter(t for t in ids.values() if t!='Combination')==kinds,'Event types disagree')
    check((len(ids)>1)==x['is_mult_event'],'BRAT multi-event flag mismatch')
    attrs=[s.split('\t')[1].split() for s in annotations if s.startswith(('A','M'))]
    raw_flags={k:any(a[0]==v and ids.get(a[1]) in (POS,NEG) for a in attrs) for k,v in FLAGS.items()}
    return list(ids.values()).count('Combination'),raw_flags,Counter(a[0] for a in attrs)


def ade():
    refs={'train':DATA/'baseline_train.jsonl','test':DATA/'held_out_test.jsonl'}
    text={name:{x['text'] for x in lines(p)} for name,p in refs.items()}
    check(len(text['train'])==17761 and len(text['test'])==3135 and
          not text['train']&text['test'],'ADE counts')
    text['all']=text['train']|text['test']
    check({r['text'] for r in lines(DATA/'drug_ade_relations.jsonl')}<=text['all'],'ADE relation-only texts')
    check({r['text'] for r in lines(DATA/'noisy_train.jsonl')}==text['train'],'Noisy membership changed')
    folded={name:set(map(normalize,v)) for name,v in text.items()}
    return refs,text,folded


def summarize(seq):
    count=lambda f:sum(int(f(r)) for r in seq)
    pure={t:count(lambda r:r['kind']==t) for t in ('adverse_only','therapeutic_only','mixed')}
    return dict(sentences=len(seq),event_counts=dict(sum((Counter(r['event_counts']) for r in seq),Counter())),
                **pure,official_is_mult_event=count(lambda r:r['official_multi']),
                multi_binary_events=count(lambda r:sum(r['event_counts'].values())>1),
                binary_events_per_row=dict(Counter(sum(r['event_counts'].values()) for r in seq)),
                raw_combinations=sum(r['combinations'] for r in seq),
                json_flag_events={k:sum(r['flag_events'][k] for r in seq) for k in FLAGS},
                json_flag_sentences={k:count(lambda r:r[k]) for k in FLAGS},
                both_flags=count(lambda r:r['negated'] and r['speculative']),
                raw_brat_flags={k:count(lambda r:r['brat'][k]) for k in FLAGS},
                flag_disagreements={k:count(lambda r:r[k]!=r['brat'][k]) for k in FLAGS},
                overlap={part:{mode:count(lambda r:r[mode][part]) for mode in ('exact','normalized')}
                         for part in ('train','test','all')},
                exclusive_disposition=dict(Counter(r['disposition'] for r in seq)))


def build():
    refs,exact,norm=ade()
    tree=repository()
    git_check(tree,'LICENSE',(OFFICIAL/'LICENSE').read_bytes())
    git_check(tree,'README.md',(OFFICIAL/'README.md').read_bytes())
    sequence=[]
    by_text=defaultdict(list)
    ids=set()
    attributes=Counter()
    event_fields=Counter()
    with zipfile.ZipFile(OFFICIAL/'clean.zip') as raw:
        for split in SPLITS:
            f=OFFICIAL/(split+'.json')
            git_check(tree,'data/json/'+f.name,f.read_bytes())
            for x in lines(f):
                i=x['id']
                check(i not in ids and re.fullmatch(r'\d+_\d+',i),'Invalid ID')
                ids.add(i)
                ev,kinds,tags=parse_json(x)
                event_fields.update(k for e in ev for k in e)
                combos,brat_flags,attrs=brat(raw,tree,split,x,kinds)
                attributes.update(attrs)
                text=x['context']
                normtext=normalize(text)
                kind='mixed' if len(kinds)>1 else 'adverse_only' if POS in kinds else 'therapeutic_only'
                record=dict(source_id=i,split=split,kind=kind,official_multi=x['is_mult_event'],
                        event_counts=dict(kinds),combinations=combos,brat=brat_flags,**tags,
                        flag_events={k:sum(e.get(v,{}).get('value',False) for e in ev) for k,v in FLAGS.items()},
                        exact={n:text in subset for n,subset in exact.items()},
                        normalized={n:normtext in subset for n,subset in norm.items()})
                sequence.append((record,text))
                by_text[normtext].append(record)
        check(len(raw.namelist())==2*len(ids),'Unexpected raw file count')
    selected=[]
    seen=set()
    prefix=lambda r:r['source_id'].split('_')[0]
    ledger=[r for r,_ in sequence]
    overlapping_prefixes={p:{prefix(r) for r in ledger if r['normalized'][p]} for p in norm}
    for r,text in sequence:
        n=normalize(text)
        r['shared_prefix']={p:prefix(r) in v for p,v in overlapping_prefixes.items()}
        if r['normalized']['all']:
            reason='ade_exact' if r['exact']['all'] else 'ade_normalized_only'
        elif r['kind']=='mixed':reason='mixed_only'
        elif len({(x['kind'],x['negated'],x['speculative']) for x in by_text[n]})>1:
            reason='conflicting_duplicates'
        elif n in seen:reason='duplicate'
        else:
            seen.add(n)
            reason='retained'
            r['id']=len(selected)
            selected.append(dict(id=r['id'],text=text,label=int(r['kind']=='adverse_only'),
                **{k:r[k] for k in ('source_id','split','negated','speculative')}))
        r['disposition']=reason
    check({x['label'] for x in selected}=={0,1},'No clean binary separation after exclusions')
    check(not seen&norm['all'] and len(selected)==len(seen),'Leakage')
    kept=[r for r in ledger if r['disposition']=='retained']
    heavier=lambda s:re.sub(r'[\W_]+','',s.casefold())
    stripped={heavier(t) for t in exact['all']}
    jsonl(ROOT/'evaluation.jsonl',selected)
    jsonl(ROOT/'selection_audit.jsonl',ledger)
    report=dict(repository='https://github.com/ZhaoyueSun/PHEE',commit=REV,license='MIT (repository LICENSE)',
        files={f.name:sha(f) for f in OFFICIAL.iterdir() if f.is_file()},
        ade_files={k:dict(sha256=sha(f),sentences=len(exact[k])) for k,f in refs.items()},
        ade_distinct_texts=len(exact['all']),ade_distinct_normalized=len(norm['all']),
        schema='One JSON object per line. Use context and annotations[0].events[].event_type. '
               'Any true Negated.value or Speculated.value marks a sentence for that subgroup, without changing its class. '
               'BRAT Combination describes treatment structure and is absent from the JSON event type list.',
        event_fields=dict(event_fields),raw_attributes=dict(attributes),
        rule='Pool train/dev/test in source line order. Exclude ADE exact or casefold + collapsed whitespace matches first, '
             'then mixed types, conflicting normalized duplicates, then equivalent duplicates after first. No tuning.',
        source=summarize(ledger),by_split={s:summarize([r for r in ledger if r['split']==s]) for s in SPLITS},
        exact_unique=len({t for _,t in sequence}),normalized_unique=len(by_text),
        overlapping_mixed=sum(r['kind']=='mixed' and r['normalized']['all'] for r in ledger),
        normalized_duplicate_groups=sum(len(v)>1 for v in by_text.values()),
        duplicate_excess=len(sequence)-len(by_text),
        final=summarize(kept),evaluation_sha256=sha(ROOT/'evaluation.jsonl'),
        selection_audit_sha256=sha(ROOT/'selection_audit.jsonl'),
        punctuation_ignored_remaining_overlap=sum(heavier(x['text']) in stripped for x in selected),
        retained_rows_sharing_id_prefix_with_excluded_ade_matches={k:sum(r['shared_prefix'][k] for r in kept) for k in norm},
        retained_distinct_id_prefixes=len({prefix(r) for r in kept}),
        flag_classes={k:dict(Counter(r['label'] for r in selected if r[k])) for k in FLAGS})
    write(ROOT/'dataset_manifest.json',(json.dumps(report,indent=2)+'\n').encode())
    return report


if __name__=='__main__':
    m=build()
    print(m['source'],m['final'],m['retained_rows_sharing_id_prefix_with_excluded_ade_matches'])
    with (ROOT/'PROGRESS.md').open('a',encoding='utf8') as log:
        log.write(f"- **{datetime.now().astimezone().isoformat()}** Matched official JSON to raw events and text. "
                  f"Froze {m['final']['sentences']} PHEE records at SHA-256 {m['evaluation_sha256']}.\n")
