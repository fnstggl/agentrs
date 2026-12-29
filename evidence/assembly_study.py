"""Test shared computation under recurring and changed mechanisms."""
import argparse
import json
import time
import numpy as np
import replay as r
import torch
from swm2.v3gpu import assembly as A
from summarize import paired


def law(rng,family):
    # Real coefficients differ across training histories.
    a,b,c=rng.uniform(.85,1.15,3)
    if family==0:
        return lambda x,y: np.tanh(1.45*a*x-.9*b*y+1.3*c*x*y+.22)
    if family==1:
        return lambda x,y: np.cos(2.4*a*x+1.75*b*y-.6*c)
    if family==2:
        return lambda x,y: np.sin(1.55*a*x+.85*b*y-.8*c*x*y-.42)
    if family==3:
        return lambda x,y: np.tanh(-.6*a*x+1.4*b*y-1.6*c*x*y-.75*y*y+.12)
    if family==4:
        return lambda x,y: np.where(x>0,np.tanh(a*x+b*y),np.tanh(c*x-y))
    raise ValueError(family)


def task(seed,f,d,k,n):
    rng=np.random.default_rng(seed)
    g=rng.choice(d,k,replace=False)
    X=rng.uniform(-1,1,(n,d))
    y=X[:,g[0]]
    for j in g[1:]:
        y=f(y,X[:,j])
    y=y*rng.choice([-1,1])*rng.uniform(.7,1.4)+rng.uniform(-.5,.5)+rng.normal(0,.03,n)
    return torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.float32),tuple(map(int,g))


def history(seed,op,n=16):
    return tuple(torch.stack(z) for z in zip(*(task(seed+i,op,4,2+i%2,32)[:2] for i in range(n))))


def host(x,y):
    sold=set()
    def reveal(i):
        assert 0<=i<48 and i not in sold
        sold.add(i)
        return y[8+i]
    return A.Host(x[:8],y[:8],x[8:56],reveal)


def trial(bank,x,y,policy=A.Policy(),budget=24):
    h=host(x,y)
    art,tr,s=r.E.research_episode(bank,h,budget,None,policy=policy)
    assert len(h.y)==8+budget and len(tr)==budget
    return h,art,tr,s


def mse(art,h,x,y,inner=None):
    pred=r.E.deploy(art,h,None,None,x[56:],inner=inner)
    return float((pred-y[56:]).square().mean())


def quick():
    for i in range(5):
        start=time.process_time()
        seed=789020+i*200
        op=law(np.random.default_rng(seed),i)
        X,Y=history(seed,op)
        pool,l=A.propose(X,Y,seed)
        bank=pool.take(l.argmin())
        losses=[]
        for j in range(6):
            x,y,truth=task(seed+45+j,op,6,4,152)
            h,art,tr,s=trial(bank,x,y)
            losses.append(mse(art,h,x,y))
        print(i, time.process_time()-start, l, np.mean(losses),flush=True)

def paired_episode(banks,seed,f,label,rep):
    x,y,truth=task(seed,f,6,4,152)
    rec={'scenario':label,'id':seed,'arms':{}}
    times={}
    def call(name,B,policy=A.Policy()):
        start=time.process_time()
        h,art,tr,state=trial(B,x,y,policy)
        times[name]=time.process_time()-start
        losses=[]
        for n in [8,12,16,24,32]:
            z=A.Host(h.X[:n],h.y[:n],h.offers,None)
            losses.append(round(mse(tr[n-8]['before'] if n<32 else art,z,x,y),7))
        rec['arms'][name]=losses
        return h,art,tr,state
    b=banks['new']
    h,art,tr,s=call('new',b)
    ix=tuple(t['row'] for t in tr)
    paired=A.Policy(forced=ix)
    for name in ('replay','tanh','old','overwrite'):
        call(name,banks[name],paired)
    call('independent_replay',banks['replay'])
    call('passive',b,A.Policy(buyer='passive'))
    # Deliberately mismatched responses are only used for selection.
    # Restore actual rows before scoring any exported structure.
    cross=host(x,y)
    foreign_y=task(seed+500000,f,6,4,152)[1]
    cross.reveal=lambda j:foreign_y[8+j]
    wrong,_,_=r.E.research_episode(b,cross,24,None,policy=paired)
    _,again,_,_=trial(b,x,y,paired)
    final=rec['arms']['new'][-1]
    assert abs(mse(again,h,x,y)-final)<1e-6
    assert again.inputs==art.inputs and torch.equal(again.op.weights,art.op.weights)
    rec['end']={k:round(mse(a,h,x,y),7) for k,a in [('cross',wrong),('locked',tr[0]['before'])]}
    rec['end']['inner_cut']=round(mse(art,h,x,y,b.take(1-s['bank'])),7)
    rec['used']=s['bank']
    rec['correct']=[int(v.inputs==truth) for v in (tr[0]['before'],art)]
    rec['cost']=times
    if rep==0:
        rec['trace']=[(t['row'],round(t['forecast'],5),round(t['error'],5),t['bank'],t['before'].inputs) for t in tr]
        rec['selected']=art.inputs
        rec['truth']=truth
    return rec


def block(seed,i,n=6):
    start=time.process_time()
    rng=np.random.default_rng(seed+500)
    old,new=law(rng,(0,3)[i%2]),law(rng,(1,2)[(i//2)%2])
    other=law(rng,4)
    def train(f,s,replay=False):
        x,y=history(s,f,4 if replay else 16)
        if replay:
            x,y=x.repeat(4,1,1),y.repeat(4,1)
        W,L=A.propose(x,y,s+90)
        return W.take(L.argmin()),W.take(L.masked_fill(W.oscillating,torch.inf).argmin()),float(L.min())
    prior,_,u=train(old,seed)
    after1=time.process_time()
    add,constrained,v=train(new,seed+100)
    after2=time.process_time()
    replay,_,w=train(new,seed+100,True)
    after3=time.process_time()
    banks=dict(new=prior.join(add),replay=prior.join(replay),old=prior,
               overwrite=add,tanh=prior.join(constrained))
    results=[]
    for j,(f,label) in enumerate([(old,'return'),(new,'shift'),(other,'alien')]):
        for rep in range(n):
            results.append(paired_episode(banks,seed+200+j*50+rep,f,label,rep))
    return dict(seed=seed,kind=i%4,train=[u,v,w],seconds=[after1-start,after2-after1,after3-after2,time.process_time()-after3],
                oscillating=[bool(b.oscillating[0]) for b in (prior,add,replay)],results=results)


def report(blocks):
    out={}
    for label in ['return','shift','alien']:
        items=[[r for r in b['results'] if r['scenario']==label] for b in blocks]
        arm=lambda k:np.array([np.mean([r['arms'][k] for r in row],0) for row in items])
        end=lambda k:np.array([np.mean([r['end'][k] for r in row]) for row in items])
        a=arm('new')
        out[label]=dict(curves={k:arm(k).mean(0).round(6).tolist() for k in items[0][0]['arms']},
              final_deltas={k:paired(arm(k)[:,-1]-a[:,-1]) for k in items[0][0]['arms']},
              cuts={k:paired(end(k)-a[:,-1]) for k in items[0][0]['end']},
              selected_new=np.mean([r['used'] for row in items for r in row]),
              exact=np.mean([r['correct'] for row in items for r in row],0).tolist(),
              mean_call_s={k:float(np.mean([r['cost'][k] for row in items for r in row])) for k in items[0][0]['cost']},
              extra_gain=paired((arm('replay')-a)[:,-1]-(arm('replay')-a)[:,0]))
    out['cpu_seconds']=np.sum([b['seconds'] for b in blocks],0).tolist()
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest')
    parser.add_argument('--seed',type=int,default=795000)
    parser.add_argument('--blocks',type=int,default=12)
    args=parser.parse_args()
    blocks=[]
    with open(args.dest+'.jsonl','x') as fp:
        for i in range(args.blocks):
            b=block(args.seed+1000*i,i)
            print(json.dumps(b,separators=(',',':'),allow_nan=False),file=fp,flush=True)
            blocks.append(b)
            print(b['seed'],b['train'],sum(b['seconds']),flush=True)
    result=report(blocks)
    with open(args.dest+'.json','x') as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
