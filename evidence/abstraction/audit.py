"""Fresh interpreter, direct integer reference without SciPy or the learning code."""
from itertools import combinations
import json,hashlib
from functools import lru_cache
import numpy as np
from induced import frozen,machine
from lab.graph import Program
from lab.integer_batch import run

PROGRAMS=sorted(frozen())

def val(kind,x,left):
    u,v=left
    d=[abs(int(a[u])-int(a[v])) for a in x]
    return (sum(d),max(d),sum(i*i for i in d))[kind]

def replay(index):
    rng=np.random.default_rng(87100+index)
    xs=[rng.integers(8,size=(int(rng.integers(low,high)),4))
        for n,low,high in [(128,2,6),(128,6,17)] for i in range(n)]
    k=index%18//6
    left=list(combinations(range(4),2))[index%6]
    right=sorted(set(range(4))-set(left))
    y=np.array([int(val(k,x,left)>val(k,x,right))^(index//18) for x in xs])
    words=[[sum(int(u)<<(3*a) for a,u in enumerate(row)) for row in x] for x in xs]
    pad=np.array([v+[0]*(16-len(v)) for v in words])
    return y,words,pad

def digest(p):return hashlib.sha256(p.dump().encode()).hexdigest()

@lru_cache(maxsize=640)
def compiler(j,labels=None,cut='none'):
    return machine(PROGRAMS[j],labels,cut).dump()

def verify(index,rows):
    y,words,pad=replay(index)
    size=np.array(list(map(len,words)))-1
    def apply(vm):
        z=run(vm,pad)[np.arange(len(size)),size]
        for i in [index%64,64+index,128+index]:
            assert vm.run(words[i])[-1]==int(z[i])
        return z
    def count(z):return [int(np.sum(z[o:e]==y[o:e])) for o,e in [(64,128),(128,256)]]
    @lru_cache(None)
    def partition(j):
        return apply(Program.load(compiler(j)))
    def fitted(j,t):
        s=partition(j)
        return tuple(int(sum((1 if y[i] else -1) for i in t if s[i]==a)>0) for a in range(2))
    assert len(rows)==4 and set(r['policy'] for r in rows)=={'planned','split','passive','blind'}
    for r in rows:
        assert r['index']==index
        paid=r['paid']
        assert len(paid)==len(set(paid))==32 and paid[:8]==list(range(8))
        assert paid[16:]==sorted(set(range(64))-set(paid[:16]))[:16]
        assert r['parts']==[sum(4*len(words[i]) for i in paid[:n]) for n in [8,16,32]]
        last=r['fresh']['8']
        assert last==rows[0]['fresh']['8']
        for i,(before,ask,plan,bit,after) in enumerate(r['path'],8):
            assert before==last and ask==paid[i] and bit==y[ask]
            if plan is not None:assert plan[0]==ask and after==plan[2+bit]
            last=after
        assert last==r['locked']['live']
        for name,j in r['locked'].items():
            assert hashlib.sha256(compiler(j).encode()).hexdigest()==r['hashes'][name]
        for n in ('8','16','32'):
            t=paid[:int(n)]
            keys={'live':r['fresh']['8']} if n=='8' else r['locked']
            for key,j in dict(keys,restart=r['fresh'][n]).items():
                h=fitted(j,t)
                z=np.array(h)[partition(j)]
                assert count(z)==r['counts'][n][key],(index,n,key)
                if key!='live':continue
                assert list(h)==r['heads'][n]
                vm=Program.load(compiler(j,h))
                actual=apply(vm)
                assert np.array_equal(actual,z)
                if n=='8' or r['policy']!='planned':continue
                cut=Program.load(compiler(j,h,'cut'))
                sham=Program.load(compiler(j,h,'sham'))
                change=apply(cut)
                assert not np.any(change!=actual) or cut.dump()!=vm.dump()
                assert np.array_equal(apply(sham),actual)
                restored=Program.load(machine(PROGRAMS[j],h).dump())
                assert digest(restored)==digest(vm)
                assert np.array_equal(apply(restored),actual)
                yield dict(index=index,n=int(n),cut=count(change),live=count(actual),
                           changed=int((actual[128:]!=change[128:]).sum()),
                           program=PROGRAMS[j],hash=digest(vm))

if __name__=='__main__':
    r=list(map(json.loads,open('records.jsonl')))
    assert len(r)==146
    assert r[1]['witness']==[[1,0]]*3
    for i in range(36):
        for d in verify(i,r[2+4*i:6+4*i]):print(json.dumps(d),flush=True)
