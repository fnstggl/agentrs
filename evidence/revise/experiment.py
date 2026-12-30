"""Development runner. From evidence/ use python -m revise.experiment <new output directory>."""
import argparse,json,os,resource,time,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from lab.graph import Program
from lab.scoped import make_word
from work import document
from . import cold, host
from .discovery import Space,candidate,pick,export,train,cube
from .program import compile_graph,rebind,leaves,value,pos

def load_episode(domain,k,seed):
    if domain=='event':
        return host.episode(k,seed)
    X=cube(6)[:,::-1].copy()
    return X,np.array([document.buy(k,make_word(x)) for x in range(64)]),[9*i for i in range(8)]

def terminal(X,tree,ids,y):
    z=value(tree,X)^int(pos(tree)[1])
    votes=np.bincount(z[ids],weights=2.*np.asarray(y)-1,minlength=2)
    return (votes[z]>0).astype('uint8')

def lesion(t):
    # Same operation at a pre-specified leaf (first occurrence). Sham changes
    # its syntax, retaining its function. Both are fresh fits.
    def change(x,sham):
        if type(x) is int:
            return ('!',('!',x)) if sham else ('^',x,x)
        return (x[0],change(x[1],sham),*x[2:])
    return change(t,False),change(t,True)

def episode(X,first,read,model,shuffled,policy='variance',selector=None):
    """Only a charged scalar port is available here, never the host or case ID."""
    s=Space(X)
    ids=list(first)
    y=[read(i) for i in ids]
    trace=[]
    state={}
    stats={}
    chosen={}
    for n in range(8,33):
        res=candidate(s,ids,y,model)
        rows,out,score,z,errors=res
        if n in (16,32):
            start=time.process_time()
            best=export(s,res)
            state[n]=best
            stats[f'live{n}']=dict(compatible=len(rows),conflict=int(errors.min()),
                        tried=s.proposals,projected=s.checks,slots=list(s.cols[rows[score.argmax()]]))
            stats[f'cold{n}']={}
            other=cold.solve(X[ids],y,stats[f'cold{n}'])
            if n==16:
                cut,sham=lesion(best)
                chosen.update(live=best,cold=other,cut=cut,sham=sham,restore=best,
                      fixed=export(s,candidate(s,ids,y)),shuffled=export(s,candidate(s,ids,y,shuffled)),
                      random=export(s,res,np.random.default_rng(103).integers(len(rows))),
                      single=cold.solve(X[ids],y,max_leaves=1))
            else:
                chosen.update(revise_32=best,cold_32=other,fixed_32=export(s,candidate(s,ids,y)))
        if n==32: break
        if selector:
            x,p=selector(s,res,ids,y)
        elif policy=='blind':
            x=int(np.random.default_rng(n).choice(np.setdiff1d(np.arange(len(X)),ids)))
            p=.5
        else:
            x,p=pick(s,res,ids,alternative=policy=='entropy',legacy=True)
        if x in ids: raise ValueError('buyer repeated an experiment')
        trace.append([x,round(p,8),len(rows),int(errors[0]),int(errors.min())])
        ids.append(x)
        y.append(read(x))
    return ids,y,chosen,trace,stats

def evaluate(domain,k,seed,models,policy='variance',selector=None):
    X,Y,first=load_episode(domain,k,seed)
    charges=[]
    def read(i):
        if len(charges)>=32 or i in charges or not 0<=i<len(X): raise ValueError('unpaid')
        charges.append(i)
        return int(Y[i])
    start=time.process_time()
    ids,y,trees,trace,stats=episode(X,first,read,*models,policy,selector)
    if charges!=ids or len(charges)!=32: raise ValueError('billing')
    cpu=time.process_time()-start
    graphs={name:compile_graph(t,X.shape[1]) for name,t in trees.items()}
    scores={}
    if domain=='doc':
        Y=np.array([document.render(k,document.fresh(i,seed,1-seed%2)) for i in range(64)])
    for a,t in trees.items():
        scores[a]=[None if a.endswith('_32') and n==16 else int(np.sum(terminal(X,t,ids[:n],y[:n])==Y))
                   for n in (16,32)]
    if graphs['restore']!=graphs['live']: raise ValueError('restoration')
    return dict(domain=domain,kind=k,seed=seed,policy=policy,ids=ids,y=y,graphs=graphs,
                scores=scores,units=len(charges)*12,trees=trees,trace=trace,work=stats,cpu=cpu)

def write(path,data):
    with path.open('x') as f: json.dump(data,f,sort_keys=True,allow_nan=False)

def rows(arms,seeds,doc):
    for policy in arms:
        if doc:
            for k in range(16): yield ['doc',k,0,policy]
        for seed in seeds:
            for k in host.KINDS: yield ['event',k,seed,policy]

def run(folder,models,keys,selector=None,context=None):
    path=Path(folder)
    path.mkdir(parents=True,exist_ok=False)
    start=time.process_time()
    with (path/'units.jsonl').open('x') as f:
        for key in keys:
            row=evaluate(*key[:3],models,key[-1],selector)
            f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            f.flush()
    write(path/'manifest.json',dict(expected=keys,arms=list(row['graphs'])))
    write(path/'runtime.json',dict(cpu=time.process_time()-start,prior=context,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def fit_models(seed=41,N=600):
    t=time.process_time()
    M,r=train(seed,N)
    B,b=train(seed,N,True)
    return (M,B),dict(trained=r,shuffled=b,cpu=time.process_time()-t)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    parser.add_argument('--n',type=int,default=16)
    parser.add_argument('--seed',type=int,default=41)
    args=parser.parse_args()
    models,log=fit_models(args.seed)
    keys=list(rows(['variance','entropy','blind'],range(200,200+args.n),True))
    run(args.folder,models,keys,context=log)
