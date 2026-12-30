"""Independent implementation for every measured forecast and sign refit."""
import numpy as np
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'relation_lab'))
from bundle import unpack

def simulate(g,words):
    before=[np.zeros(len(words),int)]*13
    result=[]
    for x in words.T:
        current=[x]+[np.full(len(x),c) for c in [0,1,4,8]]
        for op,a,b in np.reshape(g,(8,3)):
            v,w=[before[j-13] if j>=13 else current[j] for j in (a,b)]
            if op==0:t=np.where(v<w,v,w)
            elif op==1:t=np.where(v>w,v,w)
            elif op==2:t=np.clip(v+w,0,8)
            elif op==3:t=np.clip(v-w,0,8)
            elif op==4:t=(v+w)>>1
            else:raise ValueError(op)
            current.append(t)
        result.append(current[-1])
        before=current
    return np.array(result).T

def refit(v,z):
    return min([v,8-v],key=lambda u:np.sum(np.abs(z-u)+2*(z!=u)))

def inputs(r):
    return np.random.default_rng(178491+r['id']).integers(0,9,size=(96,14),dtype=np.int32)

def check(r):
    x=inputs(r)
    x[:8]=0
    y=simulate(r['target'],x)
    for name,arm in r['arms'].items():
        n,g,meta,events=arm['log'][-1]
        pred=simulate(g,x)
        for i,k in enumerate((n,32)):
            orientation=refit(pred[:k],y[:k])
            s=-1 if not np.array_equal(orientation,pred[:k]) else 1
            if i==0:
                assert meta[4]==s and meta[1]==(orientation!=y[:k]).sum()
            ok=(pred if s==1 else 8-pred)[32:]==y[32:]
            assert [int(ok.sum()),int(ok.all(1).sum())]==arm['scores'][i]
        assert arm['bill']==sum(k*14*sum(b[:6]) for k,_,_,b in arm['log'])

def load():
    return [json.loads(x) for x in unpack('raw').splitlines()]

def report(a):
    assert [r['id'] for r in a]==list(range(64))
    base=np.array([r['arms']['online']['scores'][0][0] for r in a])
    print('arm correct/57344 accuracy% exact_of_64 W/T/L_vs_live late_refit_correct CPU_seconds ticks')
    for name in a[0]['arms']:
        arms=[r['arms'][name] for r in a]
        v=np.array([m['scores'][0][0] for m in arms])
        print(name,v.sum(),round(100*v.mean()/896,3),int((v==896).sum()),
              [int(t.sum()) for t in (v>base,v==base,v<base)],
              sum(m['scores'][1][0] for m in arms),round(sum(m['cpu'] for m in arms),3),arms[0]['bill'])
    print('identical online and reverse winners',sum(r['arms']['online']['log'][-1][1]==r['arms']['reverse']['log'][-1][1] for r in a))
    print('zero error by phase',np.sum([[v[2][0]==0 for v in r['arms']['online']['log']] for r in a],0))
    print('proposals duplicates',sum(sum(b[:6]) for r in a for arm in r['arms'].values() for k,g,m,b in arm['log']),
          sum(b[12] for r in a for arm in r['arms'].values() for k,g,m,b in arm['log']))
if __name__=='__main__':
    data=load()
    for r in data:check(r)
    report(data)
