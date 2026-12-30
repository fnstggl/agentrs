"""Independent behavioral score and receipt checks. Only public device records."""
import json,sys,hashlib
from random import Random
import numpy as np
from .reg_report import check,truth,walk,refitted,transitions,exact
from .latch_verify import _deploy

KINDS=('counter','compound','keep','relabel')

def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()

def environment(k,kind):
    if kind!='compound':
        return truth(k,kind)
    t,y=truth(k,'counter')
    symbols=Random(f'register-installation/{k}').sample(range(16),16)
    for s,row in enumerate(t):
        row[symbols[13]]=s^4
        row[symbols[12]]=s|5
    return t,y

def score(g,training):
    t=transitions(g)
    miss=refitted(t,training)[1]
    count=len({s for w,_ in training for s in walk(t,w)})
    return miss+.22*sum(a>0 for m in g for a in m)+.32*count

def verify(r,clean=True):
    k,kind=r['k'],r['kind']
    check(r['h']==(k-13000)//4)
    truth_t,truth_l=environment(k,kind)
    def words(which,n,m):
        rng=Random(f'{k}/{which}')
        return [[rng.randrange(16) for _ in range(m)] for _ in range(n)]
    data=r['data']
    expected=words('start',8,8)
    for j,e in enumerate(r['events']):
        check(0<=e['j']<48 and e['worth']>.001)
        expected.append(words(f'offer/{j//2}/{j%2}',48,10)[e['j']])
    expected+=words('passive',8,10)[len(r['events']):]+words('middle',8,12)+words('last',8,12)
    check(len(data)==32 and expected==[w for w,_ in data])
    for w,y in data:
        check(y==[truth_l[s] for s in walk(truth_t,w)])
    g=r['graphs']
    check(g['live']==g['restored'] and g['updated']==g['restore32'])
    cut=[m.copy() for m in g['live']]
    if r['edge']:
        i,j,v=r['edge']
        check(cut[i][j]==v and v in [1,3])
        cut[i][j]=0
    check(cut==g['cut'])
    p=r['pools']
    check(p['updated']==p['restore32'])
    groups=[data[:8],data[8:16],data[16:24]]
    shifted=[[w,data[24+(i+1)%8][1]] for i,(w,_) in enumerate(data[24:])]
    for arm,log in r['log'].items():
        last={'crossed':shifted,'repeat':groups[-1]}.get(arm,data[24:])
        check([x[0] for x in log]==[16,24,32] and log[:2]==r['log']['updated'][:2])
        check([x[1] for x in log]==[digest(groups[:2]),digest(groups),digest(groups+[last])])
        check(log[-1][2]==digest(p[arm]) and log[1][2]==digest(p['stale']))
    for a,pool in p.items():
        check(g[a]==min(pool,key=lambda h:score(h,data)))
    check(r['bill']['updated']['proposals']==r['bill']['repeat']['proposals']==r['bill']['crossed']['proposals'])
    Q=words('heldout',256,15)
    gold=[truth_l[list(walk(truth_t,w))[-1]] for w in Q]
    results={}
    for n in (16,32):
        z=results[str(n)]={}
        for a,h in g.items():
            if n==16 and (a in p or a=='full32'):
                continue
            t=transitions(h)
            labels,miss=refitted(t,data[:n])
            pred=[[labels[x] for x in walk(t,w)] for w in Q]
            if a=='live' or a in p:
                raw=r['programs'][str(n) if a=='live' else a]
                check(_deploy(raw,Q,clean)==pred)
            z[a]=[sum(q[-1]==y for q,y in zip(pred,gold))/len(Q),
                  int(exact(t,labels,truth_t,truth_l)),int(miss==0),miss]
    return dict(k=k,kind=kind,history=r['h'],paid=len(r['events']),scores=results,
                changed=g['updated']!=g['stale'],prior_ranks=[len(x[0]) for x in r['bank']])

def summary(rows):
    check(len(rows)==128 and {(r['k'],r['kind']) for r in rows}==
          {(i,c) for c in KINDS for i in range(13000,13032)})
    idx=np.random.default_rng(9502).integers(8,size=(20000,8))
    def diff(x):
        m=x.reshape(8,4).mean(1)
        return dict(mean=m.mean(),ci=np.quantile(m[idx].mean(1),[.025,.975]).tolist(),
                    by_history=m.tolist())
    out={}
    for c in KINDS:
        sub=sorted((r for r in rows if r['kind']==c),key=lambda r:r['k'])
        entry=out[c]=dict(paid=np.mean([r['paid'] for r in sub]),
                          changed=sum(r['changed'] for r in sub))
        for n in ('16','32'):
            d=entry[n]={}
            arms={a:np.array([r['scores'][n][a] for r in sub]) for a in sub[0]['scores'][n]}
            for a,z in arms.items():
                d[a]=dict(accuracy=z[:,0].mean(),exact=int(z[:,1].sum()),fits=int(z[:,2].sum()),
                          live_minus=diff(arms['live'][:,0]-z[:,0]))
                if n=='32':
                    d[a]['updated_minus']=diff(arms['updated'][:,0]-z[:,0])
            d['memory_cold_minus_empty']=diff(arms['cold'][:,0]-arms['empty'][:,0])
    return out

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':
        print(json.dumps(summary(list(map(json.loads,sys.stdin))),indent=2))
    else:
        for line in sys.stdin:
            print(json.dumps(verify(json.loads(line))),flush=True)
