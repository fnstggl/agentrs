"""Paired engineering trials on disjoint invented fixtures, with no task imports."""
import json
import resource
import sys
import time

import numpy as np
if __package__:
    from . import rival, rival_buyer
else:
    import rival, rival_buyer


def direct(model,commands):
    u=np.lib.stride_tricks.sliding_window_view(commands,32,axis=-1)
    a=np.take(u,31-np.array(model),axis=-1)
    b=np.median(a,axis=-1)
    return np.median(b,axis=-1).astype('i4')


def example(g,seed):
    rng=np.random.default_rng(seed)
    a=rng.permutation(32)[:15]
    sign=int(rng.integers(2))
    if g<=1:
        return [[0]],g
    if g==2:
        return [[int(rng.integers(1,32))]],sign
    return sorted(sorted(c) for c in a.reshape(g,-1).tolist()),sign


def fixed(seed,kind):
    rng=np.random.default_rng(seed)
    rng.permutation(32)
    rng.integers(2)
    x=rng.integers(8,size=(32,35))
    if kind in ('spread','isolate'):
        for i in range(2,32):
            v=(np.repeat(np.arange(8),4) if kind=='spread' else
               [0]*13+list(range(1,7))+[7]*13)
            p=rng.permutation(v)
            x[i]=np.r_[p,p[:3]]
    x[:2]=rival.OPEN
    return x.tolist(),(rng.random((32,4))<.05)*rng.integers(1,8,(32,4))


def session(seed,g,kind,clocks):
    model,sign=example(g,seed)
    def truth(commands):
        raw=direct(model,commands)
        return 7-raw if sign else raw

    if kind=='feedback':
        rng=np.random.default_rng(seed+90710)
        contamination=(rng.random((32,4))<.05)*rng.integers(1,8,(32,4))
        history=[]
        def ask(word):
            assert type(word)is list and len(word)==35
            assert all(type(i)is int and i in range(8) for i in word)
            reply=((truth([word])[0]+contamination[len(history)])%8).tolist()
            history.append((word[:],reply[:]))
            return reply
        start=time.process_time()
        receipt=rival.buyer(ask)
        clocks['buyer'].append(time.process_time()-start)
        x,y=receipt['x'],receipt['y']
        assert len(history)==32 and history==list(zip(x,y))
        for i,e in enumerate(receipt['events']):
            assert e['before']==rival_buyer.sha([x[:i],y[:i],x[i]])
            p=np.asarray(e['forecast'])
            assert p.shape==(4,8) and p.min()>0 and np.max(abs(p.sum(1)-1))<1.e-11
            assert e['prediction']==p.argmax(1).tolist()
    else:
        x,noise=fixed(seed,kind)
        y=((truth(x)+noise)%8).tolist()
        receipt=dict(x=x,y=y)
    out=dict(seed=seed,kind=kind,g=g,digest=rival_buyer.sha(receipt))
    decisions={}
    for n in (16,32):
        start=time.process_time()
        s,w=rival.solve(x[:n],y[:n])
        clocks[str(n)].append(time.process_time()-start)
        assert w['selected_error']>=w['minimum']
        assert s==sorted(sorted(q)for q in s)
        assert len(set(sum(s,[])))==sum(map(len,s))
        assert abs(sum(w['masses'])-1)<1.e-10
        assert all(type(i)is int and i in range(32) for u in s for i in u)
        decisions[n]=[s,w['peak']]
        out[str(n)]=dict(selected=s==model,peak=w['peak']==model,minimum=w['minimum'],
               ties=w['ties'],errors=int(np.count_nonzero(truth(x[:n])!=y[:n])),
               effort=sum(t['partial_trials']+t['final_trials'] for t in w['searches']),
               release=rival_buyer.sha([s,w]))
    # Fresh fixture streams are scored only after both choices have been fixed.
    rr=np.random.default_rng(seed+24510)
    words=rr.integers(8,size=(128,63))
    hold=rr.random((64,63))<.65
    for i in range(1,63):
        words[64:,i]=np.where(hold[:,i],words[64:,i-1],words[64:,i])
    goal=truth(words)
    for cap,n,label in ((16,16,'16'),(32,16,'frozen'),(32,32,'32')):
        hits=[]
        for s in decisions[n]:
            a=direct(s,x[:cap])
            head=(np.count_nonzero(a!=y[:cap])>np.count_nonzero(7-a!=y[:cap]))
            b=direct(s,words)
            correct=(7-b if head else b)==goal
            hits.append([int(correct[:64].sum()),int(correct[64:].sum())])
        out.setdefault(label,{})['hits']=hits
    return out


if __name__=='__main__':
    clock={k:[] for k in ('buyer','16','32')}
    rows=[session(s,g,b,clock)for b,m in (('spread',8),('plain',2),('isolate',2),('feedback',4))
          for s in range(1100,1100+m)for g in (3,5)]
    rows.extend(session(1100,g,'feedback',clock)for g in range(3))
    print(json.dumps(rows,separators=(',',':'),sort_keys=True))
    bill={k:dict(peak=round(max(v),5),mean=round(sum(v)/len(v),5),n=len(v))for k,v in clock.items()}
    bill.update(peak_kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(bill,sort_keys=True),file=sys.stderr)
