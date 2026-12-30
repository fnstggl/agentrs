"""Independent integer regrading. No imports of the experiment, model,
VM, host or scorer. Only layout seed, tree, receipt, label and hash records.
"""
import hashlib,json,sys,base64,lzma
from pathlib import Path
import numpy as np

def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def load(path):
    p=Path(path)
    raw=p.read_bytes()
    if p.suffix=='.b64': raw=lzma.decompress(base64.b64decode(raw))
    return list(map(json.loads,raw.splitlines()))

X=np.array([[(j//4**b)%4 for b in range(6)] for j in range(4096)])
def truth(seed):
    w=np.random.default_rng(seed).permutation(6)
    a,b,c,d,e,f=X.T[w]
    hi=lambda a,b:np.where(a>b,a,b)
    lo=lambda a,b:np.where(a<b,a,b)
    u=hi(a,b);v=lo(c,d)
    p=hi(a,e);q=lo(c,f)
    r=u+v
    return dict(keep=r,reverse=9-r,reroute=p+q,join=hi(r,p+q),
                mixed=hi(a,lo(b,e))+lo(c,hi(d,f)),double=hi(u,e)+lo(v,f),
                delay=r+hi(abs(p-u),abs(f-d)),nested=r+abs(b-e)+abs(d-f)),np.nonzero((e==b)&(f==d))[0]

def eval_tree(t,broken=False):
    if type(t) is int:
        assert 0<=t<6
        return X[:,t]
    op,l,r=t
    a,b=eval_tree(l),eval_tree(r)
    if broken:a=0
    # Recover max/min by sum and difference, independently of lookup lowering.
    return (a+b,(a+b+abs(a-b))//2,(a+b-abs(a-b))//2,abs(a-b))[op]

def check(r):
    seed=r['seed']
    T,allowed=truth(seed)
    y=T[r['kind']]
    first=r['start']
    ids=[j for j,_ in first]
    assert ids==np.random.default_rng(seed+72000).choice(allowed,8,replace=False).tolist()
    rest=np.random.default_rng(seed+55555).permutation([j for j in range(4096) if j not in set(ids)])
    tail=r['later']
    assert [i for i,v in tail]==rest[256:272].tolist()
    ask=rest[-1024:]
    for name,b in r['buy'].items():
        assert len(b['rows'])==len(b['receipts'])==8
        ended=False
        for a,((j,v),rec) in enumerate(zip(b['rows'],b['receipts'])):
            assert j in rest[a*32:(a+1)*32] and j==rec['row'] and rec['rivals']
            if ended:assert rec['passive']
            ended=rec['passive']
            if ended:assert j==rest[a*32]
        paid=first+b['rows']+tail
        assert len(set(i for i,v in paid))==32
        assert all(y[i]==v for i,v in paid)
    count=0
    for n in ('16','32'):
        s=r[n]
        assert s['live']==s['restore']
        assert s['live']['vm']==r['16']['live']['vm']
        for name,entry in s.items():
            arm=name if name in r['buy'] else 'live'
            rows=first+r['buy'][arm]['rows']+(tail if n=='32' else [])
            tree=name
            if tree in ('cut','restore'):tree='live'
            if tree.endswith('_lock'):
                assert entry['vm']==r['16'][tree[:-5]]['vm']
                tree=tree[:-5]+'16'
            elif tree not in r['graphs']:tree+=n
            p=eval_tree(r['graphs'][tree],name=='cut')
            # Compare both signed residual sums of squares in exact integers.
            def loss(a):
                u=[v-a*int(p[j]) for j,v in rows]
                return len(u)*sum(q*q for q in u)-sum(u)**2
            a=min([1,-1],key=loss)
            b=sum(v-a*int(p[j]) for j,v in rows)/len(rows)
            assert entry['head']==[a,b]
            pred=np.rint(a*p+b).astype(int)
            assert digest(json.dumps(pred.tolist()))==entry['output']
            assert int((pred==y).sum())==entry['all']
            assert int((pred[ask]==y[ask]).sum())==entry['correct']
            if name in ('four','five','full'):
                j=('four','five','full').index(name)
                assert loss(a)==r['cost']['full'+n][1][j][-1]
            count+=1
    return count

def check_history(path):
    head,*rows=load(path)
    h=head['history']
    assert len(rows)==16
    assert {(r['seed'],r['kind']) for r in rows}=={(100*h+j,k) for j in range(2) for k in truth(100*h+j)[0]}
    for seed in [100*h,100*h+1]:
        twin=[r for r in rows if r['seed']==seed and r['kind']!='reverse']
        for r in twin:
            assert r['start']==twin[0]['start']
            assert r['buy']['live']['receipts'][0]==twin[0]['buy']['live']['receipts'][0]
    return dict(history=h,verified=sum(check(r) for r in rows),cases=len(rows))
if __name__=='__main__':
    for p in sys.argv[1:]:print(json.dumps(check_history(p)),flush=True)
