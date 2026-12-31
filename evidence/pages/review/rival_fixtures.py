"""Independent engineering examples for the balanced-partition rival."""
import json
import resource
import sys
import time
import numpy as np

if __package__:
    from . import rival, rival_buyer
else:
    import rival, rival_buyer


def render(spec,words):
    m,b,groups=spec
    palette=[0]*28
    for label,subset in enumerate(groups):
        for v in subset:
            palette[v]=label
    outputs=[]
    for x in words:
        breaks=[]
        left=12
        for z in x:
            i=z//8
            height=z%8+1
            gap=(i==b if m==1 else False if not m or left==12 else
                 palette[i]!=palette[prev if m==2 else first])
            fee=4 if left<12 and gap else 0
            need=height+fee
            over=need>left
            if over or left==12:
                first=i
            left=12-height if over else left-need
            prev=i
            breaks.append(int(over))
        outputs.append(breaks)
    return np.array(outputs,'i4')


def session(seed,k,strategy,timing):
    rnd=np.random.default_rng(seed)
    marker=int(rnd.integers(1,28))
    flip=int(rnd.integers(2)) if k else 0
    if k==-1:
        flip=1
    colors=rnd.permutation(28)//7
    target=[max(0,k),marker if k==1 else 0,
            sorted(np.flatnonzero(colors==i).tolist()for i in range(4))if k>=2 else []]
    noise=(rnd.random((32,6))<.05).astype(int)
    observed=[]
    def ask(word):
        assert type(word)is list and len(word)==6 and all(type(t)is int and 0<=t<224 for t in word)
        reply=(render(target,[word])[0]^flip^noise[len(observed)]).tolist()
        observed.append((word[:],reply[:]))
        return reply
    if strategy=='active':
        t=time.process_time()
        record=rival.buyer(ask)
        timing['buyer'].append(time.process_time()-t)
        x,y,events=record['x'],record['y'],record['events']
        assert list(zip(x,y))==observed and len(observed)==len(events)==32
        for i,e in enumerate(events):
            assert i==e['n'] and e['before']==rival_buyer.digest([x[:i],y[:i],x[i]])
            assert len(e['forecast'])==6 and all(.05-1.e-10<=v<=.95+1.e-10 for v in e['forecast'])
    else:
        z=np.random.default_rng(53981+seed).integers(224,size=(30,6))
        if strategy=='direct':
            z=z//8*8+[0,7,0,7,0,7]
        x=rival.OPEN+z.tolist()
        y=[ask(w)for w in x]
        record=dict(x=x,y=y)
    out=dict(seed=seed,kind=k,strategy=strategy,digest=rival_buyer.digest(record))
    plans={}
    for n in (16,32):
        t=time.process_time()
        s,w=rival.solve(x[:n],y[:n])
        timing[str(n)].append(time.process_time()-t)
        assert all(type(i)is int for i in s[:2]+sum(s[2],[]))
        if s[0]>1:
            assert len(s[2])==4 and all(len(row)==7 for row in s[2])
            assert sorted(sum(s[2],[]))==list(range(28))
            assert s[2]==sorted(sorted(v)for v in s[2])
        for field in ('peak','medoid'):
            assert w[field][0] in range(4)
        orig=int(noise[:n].sum())
        if w['least_complete']:
            assert w['min_error']<=min(orig,6*n-orig)
        if w['outside_lb']>min(orig,6*n-orig) and w['ties']==1 and w['min_error']==min(orig,6*n-orig):
            assert w['peak']==target
        plans[n]=[s,w['medoid'],w['peak']]
        out[str(n)]=dict(match=s==target,peak=w['peak']==target,original=orig,
                      lower=w['outside_lb'],best=w['min_error'],ties=w['ties'],
                      calls=sum(a['branches']for a in w['search']),hash=rival_buyer.digest([s,w]))
    rg=np.random.default_rng(seed+752561)
    u=rg.integers(224,size=(256,24))
    carry=rg.random((128,24))<.60
    for j in range(1,24):
        u[128:,j]=np.where(carry[:,j],u[128:,j-1]//8*8+u[128:,j]%8,u[128:,j])
    truth=render(target,u.tolist())^flip
    for name,age,n in (('16',16,16),('frozen',16,32),('32',32,32)):
        hits=[]
        for spec in plans[age]:
            raw=render(spec,x[:n])
            sign=int(np.count_nonzero(raw!=y[:n])>3*n)
            correct=(render(spec,u.tolist())^sign)==truth
            hits.append([int(correct[:128,1:].sum()),int(correct[128:,1:].sum())])
        out.setdefault(name,{})['hits']=hits
    return out


def run():
    times={k:[]for k in ('buyer','16','32')}
    rows=[session(seed,g,strategy,times)for strategy,count in (('active',8),('random',2),('direct',2))
          for seed in range(100982,100982+count)for g in (2,3)]
    rows.extend(session(seed,g,'active',times)for seed in range(100982,100990)for g in (-1,0,1))
    print(json.dumps(rows,separators=(',',':'),sort_keys=True))
    summary={k:dict(n=len(v),peak=round(max(v),5),mean=round(sum(v)/len(v),5))for k,v in times.items()}
    summary['peak_kib']=resource.getrusage(0).ru_maxrss
    print(json.dumps(summary,sort_keys=True),file=sys.stderr)


if __name__=='__main__':
    run()
