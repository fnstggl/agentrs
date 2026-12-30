"""Same-author reconstruction, independent of SQL, hypothesis evaluation and buyer."""
import sys,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]/'relation_lab'))
from bundle import unpack

def digest(a):
    return hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()

def gate(t,x):
    while isinstance(t,list):
        j,l,r=t
        t=r if x>>j&1 else l
    return t

def answers(record,rows,t=None):
    kind=record.get('kind',record.get('variant'))
    def key(x):
        if t is not None:
            return gate(t,x)
        a,b,c,d,e=[x>>j&1 for j in record['cols']]
        if kind=='switch':
            return (b*c if a else max(d,e))
        if kind=='range':
            return int(a+b+c+d+e in (2,3))
        return 0
    def stream(w):
        state=[0,0]
        ys=[]
        for i,x in enumerate(w,1):
            k=key(x)
            if record['system']=='prior':
                out=state[k]
                state[k]=i
            else:
                state[k]+=i
                out=state[k]
            ys.append(-out if kind=='relabel' else out)
        return ys
    return [stream(w) for w in rows]

def validate(rec,counts,recipient=False,pilot=False):
    if pilot:
        rec.update(cols=rec['fields'],scores=rec['results'],tests=rec['grade'],logs=rec['paid'])
    rng=np.random.default_rng(rec['seed']+(9000 if recipient else 0))
    assert rec['cols']==rng.choice(10,5,replace=False).tolist()
    if recipient:
        w=[[int(rng.integers(1024))]*8]+[[0]+v for v in rng.integers(1024,size=(7,7)).tolist()]
        assert rec['tape']==[[x,y] for x,y in zip(w,answers(rec,w))]
        assert rec['digests']['intact']==rec['digests']['restored']
        assert rec['digests']['none']==rec['digests']['deleted']
    else:
        start=[[int(i)]*8 for i in rng.choice(1024,8,replace=False)]
        assert rec['prefix']==[[x,y] for x,y in zip(start,answers(rec,start))]
        sched=[[0]+w for w in rng.integers(1024,size=(24,7)).tolist()]
        assert rec['late']==[[x,y] for x,y in zip(sched[8:],answers(rec,sched[8:]))]
        for name,log in rec['logs'].items():
            assert len(log['events'])==8
            stopped=name=='passive'
            for i,(act,w,y) in enumerate(log['events']):
                assert y==answers(rec,[w])[0]
                counts['replies']+=1
                if stopped:
                    assert act is None and w==sched[i]
                    continue
                stopped=act['stop']
                j=act['chosen' if pilot else 'choice']
                assert int(np.argmax(act['values' if pilot else 'scores']))==j
                assert w==(sched[i] if stopped else act['menu'][j])
                choices=act['graphs' if pilot else 'candidates']
                forecasts=act['pred' if pilot else 'forecasts']
                assert len(choices)==len(forecasts)
                for candidate,v in zip(choices,forecasts):
                    assert v==answers(rec,[act['menu'][j]],candidate)[0]
                    counts['forecasts']+=1
        assert len(set(rec['digests'][i] for i in ['live','lock16','lock32','restore16','restore32']))==1
        assert rec['digests']['staged16' if pilot else 'cold16']==rec['digests']['live']
    rows=rng.integers(1024,size=(96,12)).tolist()
    truth=answers(rec,rows)
    assert digest(rows)==rec['tests'] and digest(truth)==rec['truth']
    counts['deployments']+=rec['deployments']
    counts['cases']+=1
    for name,t in rec['trees'].items():
        if name in ('cutedge16','cutedge32','cut16','cut32'):
            t=0
        out=answers(rec,rows,t)
        ok=np.array(out)==truth
        assert rec['scores'][name]==[int(ok.sum()),int(ok.all(1).sum())]
        counts['scores']+=1

def load_data(prefix):
    raw=unpack(prefix) if not prefix.endswith('.jsonl') else Path(prefix).read_bytes()
    return list(map(json.loads,raw.splitlines()))

if __name__=='__main__':
    p=Counter()
    for rec in load_data('pilotdata'):
        validate(rec,p,pilot=True)
    print('pilot',dict(p))
    blocks=load_data(sys.argv[1])
    assert [b['seed'] for b in blocks]==list(range(90510,90516))
    c=Counter()
    for b in blocks:
        assert len(b['rows'])==8
        for rec in b['rows']:
            validate(rec,c)
            if 'recipient' in rec:
                validate(rec['recipient'],c,True)
        for offset in (0,4):
            panel=b['rows'][offset:offset+4]
            assert len({digest(r['prefix']) for r in panel if r['kind']!='relabel'})==1
            assert len({digest(r['logs']['live']['events'][0][0]) for r in panel if r['kind']!='relabel'})==1
            assert len({digest([a[1] for a in r['logs']['blind']['events']]) for r in panel})==1
    print('final',dict(c))
