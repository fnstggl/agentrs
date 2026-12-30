"""Read only. Recreate all membership assignments in the typed interpreter."""
from lab.graph import Program
from lab.integer_batch import run
from sklearn.datasets import load_iris,load_wine
import numpy as np
from grammar import compile_graph
from collections import Counter,defaultdict
import hashlib,json,sys

def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def reference(case):
    raw=(load_iris if case['name']=='iris' else load_wine)()
    rng=np.random.default_rng(case['seed'])
    ix=rng.permutation(len(raw.target))
    x=raw.data[ix][:,rng.permutation(raw.data.shape[1])]
    y=rng.permutation(3)[raw.target[ix]]
    inputs=[]
    for col in x.T:
        q=np.round((col-np.mean(col[:72]))/np.std(col[:72])*5).clip(-15,15).astype(int)
        inputs.append(q+15+len(inputs)*31)
    return np.array(inputs).T,y

def check(case):
    inputs,y=reference(case)
    total=0
    for a,z in case['outputs'].items():
        g=z['g']
        p=Program.load(compile_graph(g).dump())
        slots=run(p,inputs)[:,-1].tolist()
        for n in (16,32):
            if str(n) not in z:continue
            metrics=z[str(n)]
            data=case.get('idx',list(range(32)))[:n]
            counts=[Counter(int(y[i]) for i in data if slots[i]==k) for k in range(3)]
            f=[max(range(3),key=c.__getitem__) for c in counts]
            assert f==metrics['labels']
            code=compile_graph(g,f).dump()
            assert digest(code)==metrics['program']
            assert len(code)==metrics['bytes']
            vm=Program.load(code)
            out=run(vm,inputs[72:])[:,-1].tolist()
            assert vm.run(inputs[72].tolist())[-1]==out[0]
            assert digest(out)==metrics['predictions']
            assert sum(v==k for v,k in zip(out,y[72:],strict=True))==metrics['hits']
            tab=[[0]*3 for _ in range(3)]
            for s,t in zip(slots[72:],y[72:],strict=True):tab[s][t]+=1
            assert tab==metrics['confusion'] and sum(map(max,tab))==metrics['bound']
            assert sum(f[slots[i]]==y[i] for i in data)==metrics['fit']
            total+=1
    return total

def report(path):
    allrows=[z for z in map(json.loads,open(path)) if 'outputs' in z]
    assert [(z['name'],z['seed']) for z in allrows]==[(k,s) for k in ('iris','wine') for s in range(700,704)]
    for k in ['iris','wine']:
        group=[x for x in allrows if x['name']==k]
        print(k,sum(z['total'] for z in group))
        for a in group[0]['outputs']:
            out=[x['outputs'][a] for x in group]
            scored=[(sum(z[n]['hits'] for z in out),sum(z[n]['bound'] for z in out)) if n in out[0] else None for n in ('16','32')]
            print(a,*scored,'ns',sum(z['ns'] for z in out))
        for z in group:
            x=z['outputs']['live']
            print(z['seed'],len(x['g']['code'][0]),'new nodes',x['16']['hits'],x['32']['hits'],
                  'same structure as',[a for a,t in z['outputs'].items() if t['g']==x['g']])
    print('verified fresh heads',sum(check(case) for case in allrows))
if __name__=='__main__':report(sys.argv[1])
