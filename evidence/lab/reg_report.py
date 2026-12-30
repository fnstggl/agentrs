"""Reconstruct all support/refit and grading labels independently of the search.
Run with a decoded panel on stdin. Never use this evaluator in search.
"""
import json,sys
from collections import Counter,deque
from random import Random
import numpy as np
from .latch_verify import _deploy

KINDS=('queue','counter','keep','relabel')

def check(ok):
    if not ok:
        raise ValueError('bad register record')

def truth(k,kind):
    r=Random(f'register-installation/{k}')
    alphabet=r.sample(range(16),16)
    if kind in ('keep','relabel'):
        return [[a%2 for a in range(16)]]*2,[int(kind=='relabel'),int(kind=='keep')]
    n=2 if kind=='queue' else 3
    labels=list(range(4))*(1 if n==2 else 2)
    r.shuffle(labels)
    t=[]
    for s in range(1<<n):
        row=[s]*16
        for i in range(n):
            row[alphabet[2*i]]=s|(1<<i)
            row[alphabet[2*i+1]]=s&~(1<<i)
        if n==3:
            row[alphabet[-1]]=0
            row[alphabet[-2]]=s^2
        t.append(row)
    return t,labels

def transitions(g):
    check(len(g)<=4 and all(len(m)==16 and set(m)<=set(range(4)) for m in g))
    t=[]
    for s in range(1<<len(g)):
        row=[s]*16
        for i,m in enumerate(g):
            b=1<<i
            for x,v in enumerate(m):
                row[x]=(row[x],row[x]|b,row[x]&~b,row[x]^b)[v]
        t.append(row)
    return t

def walk(t,w,s=0):
    for a in w:
        s=t[s][a]
        yield s

def refitted(t,data):
    counts=[[0]*4 for _ in t]
    for w,y in data:
        for u,v in zip(walk(t,w),y,strict=True):
            counts[u][v]+=1
    return [c.index(max(c)) for c in counts],sum(sum(c)-max(c) for c in counts)

def exact(t,l,u,v):
    # Simultaneously traverse both machines, testing outputs after each step.
    frontier=deque([(0,0)])
    visited=set(frontier)
    while frontier:
        a,b=frontier.popleft()
        for x,y in zip(t[a],u[b],strict=True):
            if l[x]!=v[y]:
                return False
            if (x,y) not in visited:
                visited.add((x,y))
                frontier.append((x,y))
    return True

def audit(row,clean=True):
    k,kind=row['k'],row['kind']
    u,v=truth(k,kind)
    def words(name,n,m):
        r=Random(f'{k}/{name}')
        return [[r.randrange(16) for _ in range(m)] for _ in range(n)]
    data=row['data']
    expected=words('start',8,8)
    for j,e in enumerate(row['events']):
        expected.append(words(f'offer/{j//2}/{j%2}',48,10)[e['j']])
    expected+=words('passive',8,10)[len(row['events']):]+words('late',16,12)
    check(len(data)==32 and expected==[w for w,_ in data])
    for w,y in data:
        check(y==[v[z] for z in walk(u,w)])
    Q=words('heldout',256,15)
    gold=[v[list(walk(u,w))[-1]] for w in Q]
    g=row['graphs']
    cut=[m.copy() for m in g['live']]
    if row['edge']:
        i,j,old=row['edge']
        check(old==cut[i][j] and old in [1,3])
        cut[i][j]=0
    check(cut==g['cut'] and g['live']==g['restored'])
    out={}
    for n in (16,32):
        scores=row['scores'][str(n)]
        arms=dict(g)
        if n==32:
            arms['restart32']=row['restart32']['graph']
            scores=dict(scores,restart32=row['restart32']['score'])
        z={}
        for name,h in arms.items():
            t=transitions(h)
            l,miss=refitted(t,data[:n])
            pred=[[l[x] for x in walk(t,w)] for w in Q]
            if name=='live':
                check(_deploy(row['programs'][str(n)],Q,clean)==pred)
            check(scores[name]==sum(a[-1]==b for a,b in zip(pred,gold))/256)
            z[name]=[scores[name],exact(t,l,u,v),miss,len(h)]
        table=row['tables'][str(n)]
        check(scores['markov']==sum(list(walk(table,w,4))[-1]==a for w,a in zip(Q,gold))/256)
        z['markov']=[scores['markov']]
        out[n]=z
    return out

def describe(rows,seeds):
    check({(r['k'],r['kind']) for r in rows}=={(k,c) for k in seeds for c in KINDS})
    check(len(rows)==4*len(seeds))
    results={}
    for kind in KINDS:
        records=sorted((r for r in rows if r['kind']==kind),key=lambda r:r['k'])
        stats=[audit(r) for r in records]
        res=results[kind]={}
        res['paid_mean']=np.mean([len(r['events']) for r in records])
        res['work_total']={key:dict(sum((Counter(r['bill'][key]) for r in records),Counter()))
                            for key in records[0]['bill']}
        ix=np.random.default_rng(9502).integers(len(stats),size=(20000,len(stats)))
        for n in [16,32]:
            arms=res[str(n)]={}
            live=np.array([s[n]['live'][0] for s in stats])
            for a in stats[0][n]:
                x=np.array([s[n][a] for s in stats])
                d=live-x[:,0]
                arms[a]=dict(acc=x[:,0].mean(),live_minus=d.mean(),
                              ci=np.quantile(d[ix].mean(1),[.025,.975]).tolist())
                if x.shape[1]==4:
                    arms[a].update(exact=int(x[:,1].sum()),fits=int(sum(x[:,2]==0)),
                                   misses=x[:,2].mean(),registers=x[:,3].mean())
    return results

if __name__=='__main__':
    print(json.dumps(describe([json.loads(t) for t in sys.stdin],range(9400,9432)),indent=2))
