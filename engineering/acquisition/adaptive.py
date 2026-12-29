"""One policy for a stream of interventions. Models never see a task ID.
The host is responsible for separating bought signals and evaluation answers.
"""
import numpy as np
from belief import Session, norm, prior
from effect import Network, learn
from study import generate
from pathlib import Path
import json, time, sys

def information(j):
    j=j.clip(1.e-14)
    j=j/j.sum((-2,-1),keepdims=True)
    ind=j.sum(-1,keepdims=True)*j.sum(-2,keepdims=True)
    return (j*np.log(j/ind)).sum((-2,-1)).mean(-1)

class Investigator:
    """Parallel independent experiments, with slow trust shared only between batches."""
    def __init__(self,params,x,structure=None,confidence=None):
        self.net=Network(params,x)
        self.b=len(x)
        self.r=np.arange(self.b)
        self.models=[] if structure is None else [Session(xx,structure) for xx in x]
        self.options=np.tile(np.arange(20),(self.b,1))
        self.t=np.arange(20,32)
        self.w=None if not self.models else np.tile(np.ones(3)/3 if confidence is None else confidence,(self.b,1))
        self.credit=np.zeros((self.b,3))
        self.cache=None

    def forecast(self):
        n=self.net.forecast()
        if not self.models: return n
        self.cache=np.stack([n,np.stack([s.forecast() for s in self.models]),np.full_like(n,.25)],axis=1)
        return (self.cache*self.w[:,:,None,None]).sum(1)

    def ask(self,mode):
        a=self.options
        if mode=='random': return a[:,0].copy()
        p=self.net.forecast()[self.r[:,None],a]
        branch=self.net.branches(a,self.t)
        j=(p[:,:,:,None,None]*branch).transpose(0,1,3,2,4)
        if self.models:
            q=np.stack([s.joint(row,self.t) for s,row in zip(self.models,a)])
            w=self.w[:,:,None,None,None,None]
            j=w[:,0]*j+w[:,1]*q+w[:,2]/16.
        return a[self.r,information(j).argmax(1)]

    def see(self,i,y):
        keep=(self.options!=i[:,None])
        if not np.all(keep.sum(1)==self.options.shape[1]-1): raise ValueError('invalid intervention')
        self.options=self.options[keep].reshape(self.b,-1)
        if self.models:
            if self.cache is None: self.forecast()
            obs=self.cache[self.r,:,i,y].clip(1e-12)
            self.credit+=np.log(obs)
            self.w=.98*norm(self.w*obs)+.02/3
            for s,row,out in zip(self.models,i,y): s.see(int(row),int(out))
            self.cache=None
        self.net.see(i,y)

def next_trust(confidence,credit):
    # Only previous probes. Discount differences between batches, allowing regime changes.
    a=np.log(confidence)+credit.mean(0)
    return .94*norm(np.exp(a-a.max()))+.06/3

def collect(params,x,y,mode='active',structure=None,confidence=None):
    agent=Investigator(params,x,structure,confidence)
    actions=[]; pred=[]; truth=[]; trace=[]
    for j in range(9):
        prob=agent.forecast()
        pred.append(prob[:,20:])
        if j==8: break
        row=agent.ask(mode)
        reply=y[agent.r,row]
        actions.append(row)
        truth.append(reply)
        trace.append(prob[agent.r,row])
        agent.see(row,reply)
    return np.stack(pred,1),np.stack(actions,1),np.stack(truth,1),np.stack(trace,1),agent.credit

def measure(P,Y):
    Y=Y[:,None,:,None]
    p=norm(P.astype(float).clip(1.e-10))
    log=-np.log(np.take_along_axis(p,Y,axis=3)[...,0]).mean(2)
    hit=np.take_along_axis(norm((p>=p.max(3,keepdims=True)-1e-5).astype(float)),Y,axis=3)[...,0].mean(2)
    return log,hit

def assess(params,x,y,mode='active',structure=None,confidence=None,online=False,batch=8):
    start=time.process_time()
    pred=[]; weights=[]; records=[]
    for k in range(0,len(x),batch):
        ids=slice(k,k+batch)
        if confidence is not None: weights.append(confidence.tolist())
        p,i,v,f,credit=collect(params,x[ids],y[ids,:20],mode,structure,confidence)
        if online: confidence=next_trust(confidence,credit)
        pred.append(p)
        if k==0:
            records=[dict(row=int(idx),forecast=z.round(5).tolist(),reply=int(w)) for idx,z,w in zip(i[0],f[0],v[0])]
    ll,hit=measure(np.concatenate(pred),y[:,20:])
    rec=dict(nll=ll.mean(0).round(7).tolist(),accuracy=hit.mean(0).round(7).tolist(),
            cpu=time.process_time()-start,last=ll[:,-1].round(6).tolist(),trust=weights,trace=records)
    return rec,confidence

def train(seed,count=256,steps=300):
    # Same number of optimization steps and initial params at every experience level.
    # 1/2 relay + 1/4 each logic and database, interleaved. No task tags.
    X=[]; Y=[]
    for j,d in enumerate(['relay','practice','relay','sqlite']):
        x,y=generate(d,seed+30000*j,count//4)
        X.append(x[:,:16]); Y.append(y[:,:16])
    x=np.stack(X,1).reshape(count,16,8)
    y=np.stack(Y,1).reshape(count,16)
    p={}; costs={}
    for n in [4,32,count,'shuffled','no_relay']:
        start=time.process_time()
        if n=='shuffled':
            a,b=x,np.random.default_rng(seed+777).permuted(y,axis=1)
        elif n=='no_relay':
            a,b=x[1::2],y[1::2]
        else:
            a,b=x[:n],y[:n]
        p[str(n)],loss=learn(a,b,seed+500000,steps)
        costs[str(n)]=dict(cpu=time.process_time()-start,loss=loss)
    return p,costs

def run(seed,n=48):
    start=time.process_time()
    p,costs=train(seed)
    t0=time.process_time()
    structure=prior()
    record=dict(seed=seed,n=n,training=costs,cpu_fit=time.process_time()-start,sets={})
    w=wr=np.ones(3)/3
    domains=['practice','relay','absent','sqlite','noise','parity']
    order=np.random.default_rng(seed+9000).permutation(len(domains)).tolist()
    record['order']=[domains[j] for j in order]
    for i in order:
        domain=domains[i]
        x,y=generate(domain,seed+1000000+i*10000,n)
        z=record['sets'][domain]={}
        for key in ['4','32','256','shuffled','no_relay']:
            z[key],_=assess(p[key],x,y,mode='random')
        z['policy'],_=assess(p['256'],x,y)
        z['mix'],_=assess(p['256'],x,y,'active',structure)
        z['stream'],w=assess(p['256'],x,y,'active',structure,w,True)
        z['stream_random'],wr=assess(p['256'],x,y,'random',structure,wr,True)
        print(domain,{k:round(v['nll'][-1],3) for k,v in z.items()},round(time.process_time()-t0,1),flush=True)
    record['cpu']=time.process_time()-start
    return record

if __name__=='__main__':
    Path(sys.argv[3]).write_text(json.dumps(run(int(sys.argv[1]),int(sys.argv[2])))+'\n')
