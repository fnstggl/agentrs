"""Reconstruct the transactions and certify fitted behavior using only the tables."""
from pathlib import Path
import json,random,hashlib
import numpy as np
from lab.delayed_residual import emit

def require(test):
    if not test:raise ValueError('audit mismatch')

def step(m,s,x,cut=-1):
    ts,g=m
    out=[]
    for j,t in enumerate(ts):
        z=t[x+8*(s%(1<<j))]
        if j+1<len(ts):
            # Decode an arbitrary 2-bit opcode independently of Program.
            z=(g>>(z+2*(j!=cut)*((s>>j)%2)))%2
        out.append(z)
    return sum(b<<i for i,b in enumerate(out[1:])),out[0]

def certify(m,w,h=2,cut=-1):
    pending={(0,0)}
    seen=set()
    while pending:
        s,c=pending.pop()
        if (s,c) in seen:continue
        seen.add((s,c))
        for x in range(8):
            nc,t=divmod(c+sum(v for i,v in enumerate(w) if x&(1<<i)),2)
            ns,y=step(m,s,x,cut)
            if ((h>>y)&1)!=t:return False
            pending.add((ns,nc))
    return True

def checkcase(d):
    s,w=d['seed'],d['weights']
    m=d['model']
    rng=random.Random(s)
    require(hashlib.sha256(emit(m).encode()).hexdigest()==d['arms']['live']['sha'])
    errors=[0]*4
    require(d['fixed']==[w])
    count=0
    fits=[]
    for j in range(32):
        x=[j%8]+[rng.randrange(8) for _ in range(23)]
        probe=d['probes'][j-12] if 12<=j<16 else None
        if probe:
            p,preds,cell=probe
            count+=1
            x[:len(p)]=p
            require(preds[0]!=preds[1])
        state=total=0
        ys=[]
        for letter in x:
            total,y=divmod(total+sum(a*((letter>>b)%2) for b,a in enumerate(w)),2)
            ys.append(y)
            state,z=step(m,state,letter)
            for h in range(4):errors[h]+=(h>>z&1)!=y
        if probe:require(ys[:len(p)] in preds)
        if j in (15,31):
            h=min([2,1,0,3],key=lambda i:errors[i])
            require([h,errors[h]]==d['refit'][j//16])
            fits.append(certify(m,w,h))
    require(certify(m,w)==d['arms']['live']['exact'])
    require([certify(m,w,2,j) for j in range(len(m[0])-1)]==[v is None for v in d['cut']])
    return count,fits

def main():
    data=[json.loads(a) for a in (Path(__file__).parent/'main.jsonl').read_text().splitlines()]
    require(len(data)==80)
    for d in data:d['p'],d['fits']=checkcase(d)
    weights=[(1,2,1),(1,1,-1),(1,3,0),(1,1,1),(1,0,0)]
    require([(q['seed'],tuple(q['weights'])) for q in data]==[(s,k) for s in range(572080,572096) for k in weights])
    idx=np.random.default_rng(152).integers(16,size=(20000,16))
    result={}
    for k in weights+['changed']:
        group=[d for d in data if (tuple(d['weights'])!=weights[-1] if k=='changed' else tuple(d['weights'])==k)]
        arms={a:np.array([d['arms'][a]['exact'] for d in group],float).reshape(16,-1) for a in ('live','passive','cold','full')}
        def interval(a):
            v=(arms['live']-arms[a]).mean(1)
            return [v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
        result[str(k)]=dict(n=len(group),exact={a:int(y.sum()) for a,y in arms.items()},
           fitted=np.sum([d['fits'] for d in group],0).tolist(),
           identical_cold=sum(d['arms']['live']['sha']==d['arms']['cold']['sha'] for d in group),
           fixed=sum(d['fixed']==[d['weights']] for d in group),
           cut=[sum(v is not None for d in group for v in d['cut']),sum(len(d['cut']) for d in group)],
           recipients_probed=sum(d['p']>0 for d in group),probes=sum(d['p'] for d in group),
           cpu=np.sum([d['cpu'] for d in group],0).tolist(),contrasts={a:interval(a) for a in ('passive','cold','full')})
    return result
if __name__=='__main__':print(json.dumps(main(),indent=1))
