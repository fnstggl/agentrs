"""Retrospective G2 intervention on the frozen acquisition transcripts."""
from time import process_time_ns
from pathlib import Path
import json,sys
import numpy as np
from .graph import check
from .fieldgate import world,words,proposals,digest,geometry,refit,Meter,quality,coldmerge
from .witness import solve,possible_labels
from .retain import build,replay
from .field_panel import KINDS

def trial(row):
    kind,key=row['kind'],row['seed']
    base,run,data,truth=world(key,kind)
    path=row['path']
    for turn in range(8):
        word=proposals(key,turn)[(path[turn] if turn<len(path) else None) or 0]
        data.append((word,run(word)))
    check(digest(data)==row['observed'])
    more=[(w,run(w)) for w in words(key,7,16)]
    allrows=data+more
    old=row['graphs']['live']
    work={}
    def attempt(name,rows,prior=(),limit=3000):
        t=process_time_ns()
        if name=='merge':
            g,bill=coldmerge.solve(base,rows,key)
            bank=[]
        else:
            g,bank,bill=solve(base,rows,prior,limit)
        work[name]=dict(bill,cpu_ns=process_time_ns()-t)
        return g,bank
    first,past=attempt('first',data)
    # A masked information branch repeats the known traces once.
    repeat,_=attempt('repeat',data+data,past)
    warm,_=attempt('warm',allrows,past)
    cold,_=attempt('cold',allrows)
    long,_=attempt('long',allrows,limit=6000)
    merge,_=attempt('merge',allrows)
    # If a later trace contradicts the selected program even after refit,
    # reopen it. Otherwise the original program stays intact.
    violated=not possible_labels(old,allrows)
    guarded=warm if violated and possible_labels(warm,allrows) else old
    tokens=build(base,guarded)
    restored=replay(base,tokens)
    cut=[r[:] for r in guarded]
    if tokens:
        _,s,j,*_=tokens[0]
        cut[s][j]=base['graph'][s][j]
    check(guarded==restored)
    graphs=dict(locked=old,first=first,repeat=repeat,warm=warm,cold=cold,long=long,
                merge=merge,guarded=guarded,restored=restored,cut=cut)
    m=Meter()
    scores={}
    for arm,g in graphs.items():
        fit=data if arm=='first' else allrows
        model=refit(geometry(dict(graph=g)),fit,m)
        q,e=quality(model,truth)
        scores[arm]=dict(q=q,exact=e,consistent=possible_labels(g,fit))
    check(scores['locked']['q']==row['live']['q32'])
    check(scores['guarded']==scores['restored'])
    return dict(seed=key,kind=kind,original=digest(row),graphs=graphs,edits=tokens,
                scores=scores,work=work,contradiction=violated)

def batch(root,i):
    for kind in KINDS:
        for row in map(json.loads,(Path(root)/f'pg2_{i}_{kind}.jsonl').open()):
            print(json.dumps(trial(row),separators=(',',':')),flush=True)

def panel(root):
    ix=np.random.default_rng(730).integers(8,size=(20000,8))
    rec=[json.loads(l) for i in range(8) for l in (Path(root)/f'reopen_{i}.jsonl').open()]
    out={}
    for kind in KINDS:
        rows=[r for r in rec if r['kind']==kind]
        check([r['seed'] for r in rows]==[760000+i*100+j for i in range(8) for j in range(16)])
        def bound(x):
            x=np.array(x).reshape(8,16).mean(1)
            return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]
        s={a:np.array([r['scores'][a]['q'] for r in rows]) for a in rows[0]['scores']}
        out[kind]=dict(contradictions=sum(r['contradiction'] for r in rows),
            changed=sum(r['graphs']['guarded']!=r['graphs']['locked'] for r in rows),
            stats={a:dict(quality=bound(v),exact=sum(r['scores'][a]['exact'] for r in rows),
                    consistent=sum(r['scores'][a]['consistent'] for r in rows),
                    wins=int((v>s['locked']).sum()),losses=int((v<s['locked']).sum())) for a,v in s.items()},
            work={a:{n:sum(r['work'][a].get(n,0) for r in rows) for n in sorted(set().union(*(r['work'][a] for r in rows)))} for a in rows[0]['work']},
            effects={a:{b:bound(s[a]-v) for b,v in s.items()} for a in ('guarded','warm')})
    return out

if __name__=='__main__':
    if len(sys.argv)>2:
        batch(sys.argv[1],int(sys.argv[2]))
    else:
        print(json.dumps(panel(sys.argv[1]),indent=2))
