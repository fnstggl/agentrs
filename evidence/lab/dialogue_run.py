"""A fresh development screen of disagreement probes on the G2 protocol domain."""
import json,sys
from pathlib import Path
import numpy as np
from .fieldgate import world,words,geometry,refit,Meter,quality,digest
from .field_panel import KINDS
from .retain import replay
from .dialogue import teach,session,solve,check

ARMS=('learned','blind','fixed','pool','cover','chance')


def practice(i):
    for j in range(16):
        seed=651000+100*i+j
        b,r,d,_=world(seed,'practice')
        yield b,d,r,words(seed,9,64)


def trial(seed,kind,w):
    base,ask,prefix,target=world(seed,kind)
    tail=[(v,ask(v)) for v in words(seed,7,16)]
    m=Meter()
    def grade(g,d):
        a=refit(geometry(dict(graph=g)),d,m)
        return quality(a,target)
    def assess(g,d):
        return dict(g=g,start=grade(g,d),late=grade(g,d+tail))
    out=dict(key=seed,kind=kind)
    for name in ARMS:
        t,data=session(base,prefix,ask,seed,w,name)
        g=t.pop('graph')
        initial=t.pop('initial')
        if name=='learned':
            out['first']=dict(g=initial,q=grade(initial,prefix))
        check(initial==out['first']['g'])
        out[name]=dict(**t,**assess(g,data))
        if name in ('learned','fixed'):
            # Cold re-synthesis receives all records; no stored belief.
            restart,_,b=solve(base,data,limit=15000)
            again,_,c=solve(base,data+tail,limit=15000)
            broken=[r[:] for r in g]
            if t['edits']:
                _,s,a,*_=t['edits'][0]
                broken[s][a]=base['graph'][s][a]
            restored=replay(base,t['edits'])
            check(g==restored)
            out[name]['checks']=dict(restart=assess(restart,data),restart_work=b,
                revised=dict(g=again,q=grade(again,data+tail)),revised_work=c,
                cut=assess(broken,data),restored=assess(restored,data))
    return out


def group(i,root):
    fit=teach(practice(i))
    for k in KINDS:
        with (Path(root)/f'dialogue_{i}_{k}.jsonl').open('x') as f:
            for j in range(16):
                r=trial(862000+100*i+j,k,fit['weights'])
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
    return dict(i=i,**fit)


def panel(root):
    idx=np.random.default_rng(889).integers(8,size=(20000,8))
    def stat(x):
        s=np.asarray(x).reshape(8,16).mean(1)
        return [float(s.mean()),*np.quantile(s[idx].mean(1),[.025,.975]).tolist()]
    out={}
    for k in KINDS:
        rows=[]
        for i in range(8):
            rows.extend(map(json.loads,(Path(root)/f'dialogue_{i}_{k}.jsonl').open()))
        check([r['key'] for r in rows]==[862000+100*i+j for i in range(8) for j in range(16)])
        out[k]=o=dict(initial=stat([r['first']['q'][0] for r in rows]))
        for a in ARMS:
            arms=[r[a] for r in rows]
            work={v:sum(s['bill'].get(v,0) for s in arms) for v in sorted(set().union(*(s['bill'] for s in arms)))}
            o[a]=dict(work=work,generated=sum(0<=e['j']<e['generated'] for s in arms for e in s['events']),
                edited=sum(bool(s['edits']) for s in arms))
            for phase in ('start','late'):
                y=[s[phase] for s in arms]
                q=np.array([t[0] for t in y])
                o[a][phase]=dict(accuracy=stat(q),exact=sum(t[1] for t in y))
                if a not in ('fixed','learned'):
                    continue
                rivals={b:np.array([r[b][phase][0] for r in rows]) for b in ARMS}
                for name in ('cut','restored','restart'):
                    rivals[name]=np.array([s['checks'][name][phase][0] for s in arms])
                if phase=='late':
                    rivals['revised']=np.array([s['checks']['revised']['q'][0] for s in arms])
                o[a][phase]['effects']={b:stat(q-v) for b,v in rivals.items()}
                check(np.array_equal(q,rivals['restored']))
    return out

if __name__=='__main__':
    print(json.dumps(group(int(sys.argv[2]),sys.argv[1]) if len(sys.argv)>2 else panel(sys.argv[1])))
