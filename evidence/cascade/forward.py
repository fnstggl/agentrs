"""Public search over all stage programs. No inverse, generator or judge access."""
from itertools import product
from time import process_time
import numpy as np
from lab.graph import check
from work.route import canonical,digest

VOCAB=list(product(range(1,5),range(4),range(4)))
TOK=np.array(VOCAB)
EMPTY=64


def serialize(tokens):
    return [list(VOCAB[i]) for i in tokens if i!=EMPTY]


def words(program):
    return [VOCAB.index(tuple(v)) for v in program]


def features(tapes):
    x=np.asarray(tapes,np.int32)
    z=2*x[:,:,1:]
    r=np.zeros_like(z)
    h=np.zeros_like(z)
    for i in range(1,x.shape[1]):
        r[:,i]=z[:,i-1]
        h[:,i]=np.rint((h[:,i-1]+z[:,i-1])/2)
    bank=np.stack([z,z-r,r,h],-1).reshape(-1,16)
    return (4*x[:,:,0]).reshape(-1),bank


class Trial:
    def __init__(self,tapes):
        x,bank=features(tapes)
        self.start=x+12
        v=np.arange(-12,13)
        u=bank.T[:,:,None]
        maps=[v+u,v-u,np.rint(v*(8+u)/8),np.rint(v*(8-u)/8)]
        f=np.clip(np.stack(maps,1)+12,0,24).reshape(64,len(x),25).astype(np.int32)
        self.kernel=np.concatenate([f,np.broadcast_to(v+12,(1,len(x),25)).astype(np.int32)])
        self.position=np.arange(len(x))
        self.meter=dict(frames=len(x),entries=f.size,steps=0,candidates=0)

    def step(self,state,tokens):
        self.meter['steps']+=int(np.size(tokens)*len(self.start))
        return self.kernel[tokens[:,None],self.position,state]

    def batch(self,paths):
        paths=np.asarray(paths,dtype=np.int32)
        self.meter['candidates']+=len(paths)
        state=np.broadcast_to(self.start,(len(paths),len(self.start)))
        for col in paths.T:
            state=self.step(state,col)
        return state

    def predict(self,graphs):
        width=max(map(len,graphs))
        stack=[words(g)+[EMPTY]*(width-len(g)) for g in graphs]
        return self.batch(stack)-12


def sse(pred,y):
    return np.sum((pred-y)**2,axis=-1)


def beam(trial,y,width=16,random=False):
    rng=np.random.default_rng(274322)
    paths=np.empty((1,0),np.int32)
    value=trial.start[None,:]
    log=[]
    candidates=[]
    for depth in range(8):
        codes=np.arange(64)
        out=trial.kernel[codes[None,:,None],trial.position,value[:,None,:]].reshape(-1,len(y))
        trial.meter['steps']+=out.size
        trial.meter['candidates']+=len(out)
        error=sse(out,y)
        ranks=rng.random(len(error)) if random else error
        idx=np.argsort(ranks,kind='stable')[:width]
        paths=np.column_stack([paths[idx//64],codes[idx%64]])
        value=out[idx]
        log.append(dict(paths=paths.tolist(),error=error[idx].tolist()))
        candidates.extend(zip(error[idx].tolist(),paths.tolist()))
    return sorted(candidates,key=lambda v:v[0]),log


def neighbors(path):
    k=len(path)
    p=tuple(path)
    out={}
    for j in range(k):
        q=p[:j]+p[j+1:]
        out[q]=1
        for t in range(64):
            out[q[:j]+(t,)+q[j:]]=1
        for i in range(k):
            out[q[:i]+p[j:j+1]+q[i:]]=1
        for i in range(j):
            pair=list(p)
            pair[i],pair[j]=pair[j],pair[i]
            out[tuple(pair)]=1
    if k<8:
        for i in range(k+1):
            for t in range(64):
                out[p[:i]+(t,)+p[i:]]=1
    out.pop(p,None)
    return list(out)


def climb(trial,y,seed):
    loss,path=seed
    history=[(int(loss),path)]
    for j in range(12):
        if not loss:
            break
        choices=neighbors(path)
        width=max(map(len,choices))
        pred=trial.batch([list(k)+[EMPTY]*(width-len(k)) for k in choices])
        error=sse(pred,y)
        best=int(np.argmin(error))
        history.append((int(error[best]),choices[best],len(choices)))
        if error[best]>=loss:
            break
        loss,path=int(error[best]),choices[best]
    return (int(loss),list(path)),history


def library(trial,y):
    codes=np.arange(64)
    first=trial.step(trial.start,codes)
    second=trial.kernel[codes[None,:,None],trial.position,first[:,None,:]].reshape(-1,len(y))
    trial.meter['steps']+=second.size
    trial.meter['candidates']+=1+64+len(second)
    costs=sse(np.vstack([trial.start,first,second]),y)
    i=int(np.argmin(costs))
    path=[] if i==0 else [i-1] if i<=64 else list(divmod(i-65,64))
    return serialize(path),dict(members=len(costs),cost=int(costs[i]),index=i,
                              slate=digest(costs.astype('<i4').tobytes()))


def forward(rows):
    tick=process_time()
    trial=Trial([x for x,v in rows])
    obs=np.asarray([v for x,v in rows])
    y=(obs[:,1:]-obs[:,:1]).ravel()+12
    old=int(sse(trial.start,y))
    stats=dict(initial=old)
    methods=('library','beam','random','local')
    if old==0:
        graphs=dict.fromkeys(methods,[])
        bank=[[]]
    else:
        graphs={}
        graphs['library'],stats['library']=library(trial,y)
        for name in ('random','beam'):
            candidates,stats[name]=beam(trial,y,random=name=='random')
            graphs[name]=serialize(candidates[0][1])
        unique={}
        for error,path in candidates:
            unique.setdefault(tuple(sorted(path)),(error,path))
        polished=[climb(trial,y,seed) for seed in list(unique.values())[:4]]
        stats['climb']=[h for q,h in polished]
        final=sorted([q for q,h in polished]+candidates,key=lambda v:v[0])
        bank=[]
        for error,path in final:
            g=serialize(path)
            if g not in bank:
                bank.append(g)
            if len(bank)==16:
                break
        graphs['local']=bank[0]
        stats['loss']=final[0][0]
    return graphs,bank,dict(stats,work=trial.meter,cpu=process_time()-tick,bank=digest(canonical(bank)))
