"""A typed, renaming-equivariant pointer editor driven by paid counterexamples."""
from dataclasses import dataclass
import numpy as np
from .graph import check
from .propose import apply


@dataclass
class Tasks:
    x: np.ndarray
    y: np.ndarray

    @staticmethod
    def pack(rows):
        limit=max(len(w) for w,y in rows)
        x=np.zeros((len(rows),limit),np.int16)
        y=np.full((len(rows),limit+1),-1,np.int16)
        for j,(w,v) in enumerate(rows):
            check(len(w)+1==len(v))
            x[j,:len(w)]=w
            y[j,:len(v)]=v
        return Tasks(x,y)


@dataclass
class Programs:
    table: np.ndarray
    lamp: np.ndarray
    count: np.ndarray
    edited: np.ndarray

    @staticmethod
    def start(base):
        n=len(base['graph'])
        edges=np.array([base['graph']+[[0]*4]],dtype=np.int16)
        lights=np.array([base['labels']+[-2]],dtype=np.int16)
        return Programs(edges,lights,np.array([n],np.int16),np.zeros_like(edges,bool))

    def take(self,i):
        return Programs(self.table[i],self.lamp[i],self.count[i],self.edited[i])

    def graph(self,i):
        return self.table[i,:self.count[i]].tolist()

    def model(self,i):
        return dict(graph=self.graph(i),labels=self.lamp[i,:self.count[i]].tolist())


def walk(bank,x):
    n=len(bank.count)
    steps=np.empty((n,len(x),x.shape[1]+1),np.int16)
    steps[:,:,0]=0
    ids=np.arange(n)[:,None]
    for j,col in enumerate(x.T):
        steps[:,:,j+1]=bank.table[ids,steps[:,:,j],col[None,:]]
    return steps


@dataclass
class Evidence:
    states: np.ndarray
    errors: np.ndarray
    head: np.ndarray
    loss: np.ndarray
    visits: np.ndarray
    off_mode: np.ndarray


def measure(bank,task):
    path=walk(bank,task.x)
    y=task.y
    n,d=bank.lamp.shape
    ids=np.arange(n)[:,None,None]
    errors=(bank.lamp[ids,path]!=y)&(y>=0)
    # Fit a fresh independent majority lamp per visited state. Padding
    # contributes to a separate dummy bin and is never an observation.
    bin_id=4*(d*ids+path)+y
    bins=np.bincount(np.where(y<0,4*n*d,bin_id).ravel(),minlength=4*n*d+1)
    c=bins[:-1].reshape(n,d,4)
    # The fitted lamp keeps D06 ties. Proposal features treat every
    # modal lamp symmetrically, including all ties.
    off_mode=(c[ids,path,y]<c.max(2)[ids,path])&(y>=0)
    return Evidence(path,errors,c.argmax(2).astype(np.int16),
        errors.sum((1,2)),c.sum(2),off_mode)


@dataclass
class Slate:
    bank: Programs
    parent: np.ndarray
    source: np.ndarray
    command: np.ndarray
    destination: np.ndarray
    copy: np.ndarray
    lag: np.ndarray

    def token(self,i):
        p=self.parent[i]
        u,a,v=map(int,(self.source[i],self.command[i],self.destination[i]))
        if self.copy[i]:
            j=self.bank.count[i]-1
            return ['state',u,a,int(self.bank.lamp[i,j]),*self.bank.table[i,j].tolist(),'end']
        return ['edge',u,a,v,'end']


def expand(bank,task,evidence):
    # One incompatible path is sufficient to locate a necessary edit.
    # Keep possible earlier causes even if their lamps were correct.
    n,d=bank.lamp.shape
    e=evidence.errors
    row,t=np.divmod(e.reshape(n,-1).argmax(1),e.shape[2])
    i,j=np.nonzero(np.arange(task.x.shape[1])[None,:]<t[:,None])
    s=evidence.states[i,row[i],j]
    a=task.x[row[i],j]
    y=task.y[row[i],j+1]
    ix,v=np.nonzero((bank.lamp[i]==y[:,None])&(~bank.edited[i,s,a,None]))
    r=i[ix]
    u,b=s[ix],a[ix]
    direct=(bank.table[r,u,b]!=v)
    fork=bank.count[r]<d
    q=np.concatenate([np.flatnonzero(direct),np.flatnonzero(fork)])
    copy=np.arange(len(q))>=int(direct.sum())
    p,u,b,v=r[q],u[q],b[q],v[q]
    lag=t[p]-j[ix[q]]-1
    # Repeated uses of an edge or indistinguishable copy donors give
    # exactly the same serialized operation. Keep one vote per opcode.
    code=bank.lamp[p,v].astype(np.int64)
    for col in bank.table[p,v].T:
        code=code*d+col
    codes=((p*d+u)*4+b)*(4*d**4+d)+np.where(copy,d+code,v)
    retain=np.sort(np.unique(codes,return_index=True)[1])
    p,u,b,v,copy,lag=(z[retain] for z in (p,u,b,v,copy,lag))
    children=bank.take(p)
    ids=np.arange(len(p))
    z=children.count[copy]
    children.table[ids[copy],z]=bank.table[p[copy],v[copy]]
    children.lamp[ids[copy],z]=bank.lamp[p[copy],v[copy]]
    children.table[ids,u,b]=np.where(copy,children.count,v)
    children.count[copy]+=1
    children.edited[ids,u,b]=True
    return Slate(children,p,u,b,v,copy,lag)


def features(before,after,slate,base,task):
    p=slate.parent
    u,b,v=slate.source,slate.command,slate.destination
    d=base.lamp.shape[1]
    old=base.table[p,u,b]
    end=slate.bank.table[np.arange(len(p)),u,b]
    valid=task.y>=0
    fixed=(before.errors[p]&~after.errors).sum((1,2))
    added=(~before.errors[p]&after.errors).sum((1,2))
    visits=(before.states[p,:,:-1]==u[:,None,None])&(task.x==b[:,None,None])&valid[:,1:]
    was=before.errors[p,:,1:]
    changed=(after.states!=before.states[p])&valid
    ids=np.arange(len(p))
    broken=after.off_mode
    # A copy carries a lamp and row, no donor identity. Pool all identical
    # donors so their arbitrary indexing cannot affect proposal features.
    equivalent=(base.lamp[p]==base.lamp[p,v,None])&(
        base.table[p]==base.table[p,v,None,:]).all(2)
    donor=np.where(slate.copy[:,None],equivalent,np.arange(d)==v[:,None])
    alpha=donor/donor.sum(1,keepdims=True)
    def count(x):
        return np.log1p(x)/4
    def traces(x):
        return x.any(2).mean(1)
    def freq(x):
        return count(x.sum((1,2)))
    # No raw task/state/command/label IDs enter a score.
    f=[slate.copy,slate.lag/7,slate.lag==0,u==d-1,end==d-1,alpha[ids,u],alpha[ids,old],
       base.lamp[p,old]==base.lamp[p,v],base.lamp[p,u]==base.lamp[p,v],
       (base.table[p,old]==base.table[p,v]).mean(1),
       count(before.visits[p,u]),count((before.visits[p]*alpha).sum(1)),count(before.visits[p,old]),
       count(after.visits[ids,end]),freq(visits),freq(visits&was),freq(visits&~was),
       traces(visits),traces(changed),freq(changed),count(before.loss[p]),count(after.loss),
       count(fixed),count(added),fixed/(1+before.loss[p]),after.loss==0,
       traces(after.errors),traces(broken),freq(broken),freq(after.errors&~broken),
       count((slate.bank.edited).sum((1,2))),base.count[p]==d]
    return np.stack(f,1).astype(np.float32)


def utility(bank,head,queries):
    last=(queries.y>=0).sum(1)-1
    ix=np.arange(len(last))
    state=walk(bank,queries.x)[:,ix,last]
    y=head[np.arange(len(head))[:,None],state]
    return (y==queries.y[ix,last]).mean(1)


def checked(base,events):
    obj=base
    for token in events:
        obj=apply(obj,token)
    return obj


def examples(base,rows,goals):
    """Paired terminal returns after one decision and a fixed continuation."""
    task=Tasks.pack(rows)
    query=Tasks.pack(goals)
    bank=Programs.start(base)
    start=measure(bank,task)
    baseline=float(utility(bank,start.head,query)[0])
    slate=expand(bank,task,start)
    n=len(slate.parent)
    if not n:
        return None,dict(first=0,second=0,initial=baseline)
    state=measure(slate.bank,task)
    f=features(start,state,slate,bank,task)
    first=utility(slate.bank,state.head,query)
    branch=expand(slate.bank,task,state)
    second=first.copy()
    if len(branch.parent):
        nxt=measure(branch.bank,task)
        # Choose continuation by measured conflict only. Include no-op,
        # which wins ties. Average all equally good improving continuations.
        least=state.loss.copy()
        np.minimum.at(least,branch.parent,nxt.loss)
        idx=np.flatnonzero((nxt.loss==least[branch.parent])&(nxt.loss<state.loss[branch.parent]))
        if len(idx):
            value=utility(branch.bank.take(idx),nxt.head[idx],query)
            parents=branch.parent[idx]
            counts=np.bincount(parents,minlength=n)
            totals=np.bincount(parents,weights=value,minlength=n)
            second[counts>0]=totals[counts>0]/counts[counts>0]
    delta=np.stack([first-baseline,second-baseline],1).astype(np.float32)
    return (f,delta),dict(first=n,second=len(branch.parent),initial=baseline)
