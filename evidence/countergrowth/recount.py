"""Second calculation of the locked decisions from tape, raw pixels and expressions."""
from itertools import combinations
from collections import Counter
import numpy as np
import json
from sklearn.datasets import load_sample_images

def source(im,seed,law):
    r=np.random.default_rng(seed)
    rows=list(range(1,len(im)-1,4))
    cols=list(range(1,im.shape[1]-1,4))
    positions=r.choice(len(rows)*len(cols),(200,4),replace=False)
    assert len(set(positions.flatten()))==800
    i,j=np.divmod(positions,len(cols))
    y=np.array(rows)[i];x=np.array(cols)[j]
    pix=lambda dy,dx: im[y+dy,x+dx].astype(float)@np.array([.299,.587,.114])
    u,v,w,z=pix(0,0).T
    inp=np.stack([pix(*a) for a in [(0,1),(0,-1),(1,0),(-1,0)]],-1).reshape(200,16)
    signals=np.rint(inp[:,r.permutation(16)]*30/255).astype(int)
    ans=(np.abs(u-v)>np.abs(w-z)).astype(int)^int(r.integers(2))
    if law!='hard':ans=(signals[:,0]>signals[:,1]).astype(int)^int(law=='relabel')
    return signals,ans

def patterns():
    l=[(a,) for a in range(4)]
    for a in range(4):
        for b in range(a+1,4):
            l += [(a,b,k) for k in range(6)]+[(b,a,1)]
    return [None]+[(a,b) for a,b in combinations(l,2) if not set(a[:2])&set(b[:2])]

def decode(g,x):
    assert sorted(sum(g,[]))==list(range(16))
    groups=[(x[:,s].sum(1)*4+len(s)//2)//len(s) for s in g]
    def val(t):
        a=groups[t[0]]
        if len(t)==1:return a
        b=groups[t[1]]
        return [(a+b+1)//2,(a+121-b)//2,np.abs(b-a),np.maximum(b,a),
                np.minimum(b,a),(b*a+60)//120][t[-1]]
    pats=patterns()
    def pair(i):return (x[:,0]*4,x[:,1]*4) if not i else tuple(map(val,pats[i]))
    return pair

def refit(pair,j,y,t,cut=False):
    a,b=pair(j)
    s=(a>b).astype(int)
    h=[int(np.sum(2*y[t][s[t]==k]-1)>0) for k in range(2)]
    return np.array(h)[(a>0).astype(int) if cut else s]

def audit(r,images):
    x,y=source(images[r['site']],r['seed'],r['law'])
    pair=decode(r['groups'],x)
    tape=r['tape']
    assert tape[:8]==list(range(8)) and len(set(tape))==len(tape)==32 and 0<=min(tape)<=max(tape)<72
    assert sorted(set(range(72))-set(tape[:16]))[:16]==tape[16:]
    current=r['path'][0][0]
    for i,(j,a,p,opts,adv,bv,guess,ba,ans,nxt) in enumerate(r['path'],8):
        assert j==current and a==tape[i] and y[a]==ans and 0<=p<=1
        assert guess==refit(pair,j,y,tape[:i])[a]
        current=nxt
    assert current==r['programs']['live']==r['cold']['16']
    assert r['report']['16'][1]==r['report']['32'][1]
    checks=0
    for n in (16,32):
        scores=r['report'][str(n)][0]
        for key,j in dict(r['programs'],cold=r['cold'][str(n)],cut=current,sham=current).items():
            if key not in scores:continue
            output=refit(pair,j,y,tape[:n],key=='cut')
            assert int((output[72:]==y[72:]).sum())==scores[key],(key,r['seed'])
            checks+=1
        if 'old_ceiling' in scores:
            a,b=pair(r['programs']['deprived'])
            partition=a[72:]>b[72:]
            ceiling=sum(max(Counter(y[72:][partition==bit]).values(),default=0) for bit in [True,False])
            assert ceiling==scores['old_ceiling']
    return checks

if __name__=='__main__':
    records=[json.loads(t) for t in open('study.jsonl')][3:]
    assert len(records)==len(set((r['seed'],r['site'],r['policy'],r['law']) for r in records))==192
    images=load_sample_images().images
    print('recounted',sum(audit(r,images) for r in records),'paired counts')
    for law in ('hard','keep','relabel'):
        for policy in ['active','blind','disagree','passive']:
            q=[r for r in records if r['law']==law and r['policy']==policy]
            if not q:continue
            print(law,policy,len(q),'tasks')
            for n in ['16','32']:
                count=Counter()
                for r in q:count.update(r['report'][n][0])
                print(n,dict(count))
            if policy!='active':continue
            for price in ['0','0.02']:
                print(price,'n and correct totals',np.sum([r['price'][price] for r in q],0))
            print('changed since eight',sum(r['programs']['deprived']!=r['programs']['live'] for r in q))
            path=sum([r['path'] for r in q],[])
            print('real revisions',sum(j[0]!=j[-1] for j in path),'projected forks',
                  sum(j[3][0]!=j[3][1] for j in path),'correct branch',
                  sum(j[3][j[-2]]==j[-1] for j in path))
            for site in [0,1]:
                subset=[r['report']['16'][0] for r in q if r['site']==site]
                print(site,{k:sum(a[k] for a in subset) for k in ['live','deprived','pool','clustervote','best_archive']})
    print('cpu diagnostic',sum(r['cpu_total'] for r in records))
