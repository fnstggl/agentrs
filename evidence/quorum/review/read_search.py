"""Additional prefix-only reconstruction on the two end groups fixed before replay."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import FIRST,FULL,archive,digest,require
    from .read_tape import FIXED,verify
    from .read_row import bits,options
else:
    from read_world import FIRST,FULL,archive,digest,require
    from read_tape import FIXED,verify
    from read_row import bits,options

DISTINCT=(FIRST,FIRST+7)


@lru_cache(None)
def redraw():
    func=ct.CDLL(os.environ['QUORUM_ROW_CHECK']).redraw
    func.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
    func.restype=None
    return func


def run(mode,rows,x,n):
    # x is a matrix of bit sets indexed by source. Axis zero of
    # the working state indexes candidates, axis one indexes sites.
    batch=np.arange(len(rows))[:,None]
    prior=state=np.broadcast_to(x,(len(rows),*x.shape))
    for _ in range(1 if mode==1 else n):
        a=(prior if mode==3 else state)[batch,rows[:,:,0]]
        b=state[batch,rows[:,:,1]]
        c=state[batch,rows[:,:,2]]
        prior,state=state,(c&(a^b))|(a&b)
    return state


def packed(x,y):
    require(len(x)==len(y) and 2<=len(x)<=32 and y[0] in (0,FULL))
    return (np.array(bits(x),dtype='<u4'),np.array(bits([v^y[0] for v in y]),dtype='<u4'))


def board(rows,n_per_method,idx):
    return [1+idx//n_per_method,rows[idx].tolist()]


def field(bank,w,n):
    # One Python integer per column before splitting into groups of eight bits.
    buf=np.frombuffer(b''.join(int(z).to_bytes((len(w)+7)//8,'little')
                              for z in bits(w)),dtype='u1').reshape(12,-1)
    ans=np.vstack([run(i,rows,buf,n) for i,rows in enumerate(bank,1)])
    result=np.unpackbits(ans,axis=2,count=len(w),bitorder='little')
    return np.moveaxis(result,2,1)


def residual(mode,rows,x,y):
    return np.bitwise_count(run(mode,rows,x,2)^y).sum(1)


@lru_cache(3)
def proposals(name,n):
    size=4096 if name=='library' else 32768
    r=np.random.default_rng(435105 if name=='library' else [435106,n])
    parts=[]
    for mode in (1,2,3):
        menu=np.array([options(mode,i) for i in range(12)],dtype='<i4')
        choice=r.integers(menu.shape[1],size=(size,12))
        parts.append(menu[np.arange(12),choice])
    return parts


def blind(name,n,x,y,s,r):
    pool=proposals(name,n if name=='random' else 0)
    losses=np.hstack([residual(i,states,x,y) for i,states in enumerate(pool,1)])
    require(digest(np.vstack(pool).tobytes())==r['rows'])
    require(digest(losses.tobytes())==r['loss'])
    first=int(np.argmin(losses))
    require((first,losses[first])==(r['index'],r['best']))
    expected=[0,[]] if r['base']<=r['best'] else board(np.vstack(pool),len(pool[0]),first)
    require(s==expected)
    return len(losses)


def pool(x,y,reps,steps):
    parts=[]
    losses=[]
    logs=[]
    for mode in range(1,4):
        t=steps if mode!=1 else 1
        a=np.empty((reps,38),dtype='<i4')
        redraw()(mode,reps,t,x.ctypes.data,y.ctypes.data,a.ctypes.data)
        rows=a[:,2:].reshape(-1,12,3)
        errors=residual(mode,rows,x,y)
        require(np.array_equal(errors,a[:,0]))
        losses.extend(map(int,errors))
        logs.append(dict(seed=435107+mode,passes=t,starts=reps,losses=errors.tolist(),
                         steps=a[:,1].tolist(),path=digest(a.tobytes()),
                         evaluations=reps*t*12*(495 if mode==3 else 165)))
        parts.append(rows)
    errors=np.array(losses,dtype='i4')
    if errors.min():
        q=np.exp(-2.*(errors-errors.min()))
    else:
        q=(errors==0).astype(float)
    return parts,errors,q/q.sum(),logs


def select(t,u,n):
    suf='-cold' if n==32 else ''
    arms={name:u['arms'][name+suf] for name in ('random','library','minimum','sweep','identity')}
    x,y=packed(t['x'][:n],t['y'][:n])
    base=int(np.bitwise_count(x^y).sum())
    require(all(base==v['work']['base'] for v in arms.values()))
    bill=Counter(prefixes=1)
    if not base:
        require(all(v['s']==[0,[]] for v in arms.values()))
        bill['literal']=1
        return bill
    for key in ('random','library'):
        v=arms[key]
        bill[key]=blind(key,n,x,y,v['s'],v['work'])
    bank,losses,weight,logs=pool(x,y,48,28)
    rec=arms['sweep']['work']
    require(logs==rec['work'],'visited optima or stochastic path')
    bill['row_proposals']=sum(z['evaluations'] for z in logs)
    seeds=np.random.default_rng(435110).integers(4096,size=384)
    bits3, bits5=(field(bank,seeds,time) for time in (3,5))
    outcomes=np.concatenate([bits3,bits5],axis=1)
    require(digest(outcomes.tobytes())==rec['synthetic'],'forecast')
    raw=outcomes.reshape(len(losses),-1).astype(float)
    scores=np.round(raw@(2*(weight@raw)-1),8)
    require(digest(scores.tobytes())==rec['agreements'],'agreement arithmetic')
    best=int(losses.argmin())
    eligible=losses==losses[best]
    index=int(np.argmax(np.where(eligible,scores,-np.inf)))
    require(index==rec['index'])
    candidates=np.vstack(bank)
    minimum=[0,[]] if base<=losses[best] else board(candidates,48,best)
    require(minimum==rec['minimum']==arms['minimum']['s'])
    require(arms['sweep']['s']==board(candidates,48,index)==arms['identity']['s'])
    bill.update(terminal_rows=144,synthetic_predictions=144*768,different_choice=int(index!=best))
    return bill


def prequential(t,whole):
    x,y=t['x'],t['y']
    require(len(t['events'])==32 and t['events'][:2]==[[0,0],[FULL,FULL^y[0]]])
    prng=np.random.default_rng(435111)
    designs=np.array([m for m in range(2048) if m.bit_count()==6])
    budget=Counter()
    for j in range(2,32):
        observed=t['events'][j]
        choices=prng.choice(designs,160,replace=False)
        options=choices[[q not in x[:j] for q in choices]]
        require(observed['options']==digest(options.tobytes()))
        require(observed['w']==x[j] and x[j] in options)
        expected=120*(165+15*(165+495))
        require(observed['work']==expected)
        post=observed['prob']
        require(len(post)==12 and all(-1e-15<=v<=1+1e-15 for v in post))
        bad=sum(not 0<=v<=1 for v in post)
        budget.update(roundoff_entries=bad,roundoff_events=int(bool(bad)))
        require(abs(sum(q*(1-q) for q in post)-observed['score'])<1e-12)
        estimate=sum((1<<k) for k,p in enumerate(post) if p>=.5)
        require(observed['estimate']==estimate^y[0])
        budget.update(events=1,options=len(options))
        if whole:
            bank,loss,weight,logs=pool(*packed(x[:j],y[:j]),10,15)
            require(observed['candidates']==[r['path'] for r in logs])
            predictions=field(bank,options,2).reshape(len(loss),-1)
            rate=(weight@predictions).reshape(-1,12)
            utilities=np.round(np.sum(rate*(1-rate),axis=1),12)
            require(digest(utilities.tobytes())==observed['logits'])
            pick=utilities.argmax()
            require(x[j]==options[pick] and post==rate[pick].tolist())
            budget.update(replayed=1,replayed_proposals=expected)
    return budget


def audit(root,name):
    measures=Counter()
    for tape,rel in zip(archive(root,'buy-'+name),archive(root,'base-'+name),strict=True):
        verify(tape,name)
        require(tape['sha']==rel['sha'])
        selected=tape['g'] in DISTINCT
        if name=='active':
            measures.update(prequential(tape,selected))
        if selected:
            for n in (16,32):
                measures.update(select(tape,rel,n))
    return dict(measures)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('buyers',nargs='*',default=[*FIXED,'active'])
    a=p.parse_args()
    print(json.dumps({name:audit(a.root,name) for name in a.buyers},sort_keys=True,indent=2))
