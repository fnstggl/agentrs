"""Audit without using learner arithmetic for grading."""
from count import fixed
from photo import process,examples
from itertools import product
from collections import Counter
import numpy as np,json

def source(i,side):
    a,b,c,d,e,f,g,h=map(int,np.random.default_rng([991,i]).permutation(8))
    if side:a,h=h,a
    if i%3==0:return (2,h,(5,g,(0,f,(5,e,(1,d,(5,c,(2,a,b)))))))
    if i%3==1:return (5,h,(2,g,(1,f,(0,e,(5,d,(2,c,(5,a,b)))))))
    return (2,h,(5,g,(2,f,(5,e,(2,d,(4,(3,a,b),c))))))

def canonical(g):
    if type(g)==int:return g
    k,l,r=g
    a,b=canonical(l),canonical(r)
    if k!=4 and str(a)>str(b):a,b=b,a
    return (k,a,b)

def direct(p,w):
    if type(p)==int:return w[p]
    k,u,v=p
    a,b=direct(u,w),direct(v,w)
    return (min(a,b),max(a,b),abs(a-b),min(a+b,255),max(0,a-b),(a+b)//2)[k]

def essential(i,k):
    r=np.random.default_rng([151,i,k])
    x=r.integers(0,256,(1024,8))
    y=np.array(process(i,k,x))
    pairs=[]
    for j in range(8):
        z=x.copy()
        z[:,j]=255-x[:,j]
        b=np.array(process(i,k,z))
        n=int(np.flatnonzero(b!=y)[0])
        pairs.append([x[n].tolist(),int(y[n]),j,int(b[n])])
    return pairs

def main():
    cases=list(map(json.loads,open('photo.jsonl')))
    assert [(r['i'],r['side']) for r in cases]==list(product(range(4050,4056),range(2)))
    total,same,fail,cpu,nodes=Counter(),Counter(),Counter(),Counter(),Counter()
    pairs={}
    forecasts=0
    for r in cases:
        i,s=r['i'],r['side']
        root=source(i,s)
        init,late,q=examples(i)
        gold=process(i,s,q)
        assert [direct(root,w) for w in q]==gold
        assert r['first']==[list(z) for z in zip(init,process(i,s,init))]
        assert r['extra']==[list(z) for z in zip(late,process(i,s,late))]
        if not s:pairs[i]=r['trace'][0]['offer']
        else:assert r['trace'][0]['offer']==pairs[i]
        for arm in ['trace','default']:
            for t in r[arm][:-1]:
                o=t['offer']
                assert [direct(root,w) for w in o['words']]==t['reply']
                for p,pred in zip(o['hypotheses'],o['forecast'],strict=True):
                    assert [direct(p,w) for w in o['words']]==pred
                    forecasts+=len(pred)
        for k,score in r['scores'].items():
            a=r['arms'].get(k,r['arms']['live'])
            g=a['chosen']
            if k=='cut' and type(g)!=int:g=g[1]
            hits=sum(direct(g,w)==y for w,y in zip(q,gold))
            assert score==[hits,hits]
            total[k]+=hits
            same[k]+=canonical(g)==canonical(root)
            fail[k]+=a.get('stats',{}).get('fallback',0)
            cpu[k]+=a['cpu']
            nodes[k]+=a.get('stats',{}).get('visited',0)
        print(i,s,'hits',*(r['scores'][k][0] for k in ('live','passive','pooled','mass','full','full_mass')),
              'matched',canonical(root)==canonical(r['arms']['live']['chosen']))
        print('witness',json.dumps(essential(i,s),separators=(',',':')))
    print('forecasts',forecasts,'total /3072, same formula, fallback, terminal search CPU, contexts')
    for k in total:print(k,total[k],same[k],fail[k],round(cpu[k],3),nodes[k])
    print('all stages CPU',sum(r['t'] for r in cases),sum(r['td'] for r in cases))
if __name__=='__main__':main()
