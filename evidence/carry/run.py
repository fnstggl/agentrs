"""Run opt-in persistence in the CPU port of the public worker's live wave path."""
from pathlib import Path
import hashlib,json,time,sys
import numpy as np
import torch
import TW,NS,FO,E,ST

def packet(folder,kind):
    expected={'public':'9105dd26c19889208cbb772a78998e61d04d80a6','replies':'5189a20c7a0cf15ed854ca19c8621ee75bbfbe2a'}
    path=Path(folder)/('toy_'+kind+'.npz')
    raw=path.read_bytes()
    if hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()!=expected[kind]:
        raise ValueError('wrong practice file')
    return dict(np.load(path,allow_pickle=False))

def digest(parts):
    h=hashlib.sha256()
    for t in parts:
        h.update(str((t.shape,t.dtype)).encode())
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def twincheck(halves):
    for parts,ev in halves:
        for t in (*parts,ev):
            assert torch.equal(t[0::2],t[1::2])
    return digest(t for parts,ev in halves for t in (*parts,ev))

class Traced(TW.Live):
    def believe(self):
        new=self.now is None
        result=super().believe()
        if new:
            self.audit.append(dict(paid=self.y.shape[1],lanes=self.who.tolist(),
                state=digest(t for parts,ev in self.halves for t in (*parts,ev)),
                work=self.meter.tolist()))
        return result
    def begin(self,shop,rng):
        super().begin(shop,rng)
        self.audit=[]
        initial_key=rng.initial_seed()
        self.believe()
        rng.manual_seed(initial_key)
        self.root=twincheck(self.halves)
        self.root_copy=[(tuple(t.clone() for t in parts),ev.clone()) for parts,ev in self.halves]
    def listen(self,j,y):
        super().listen(j,y)
        # Refresh before any export. The explicit intervention drops accumulated
        # posterior state for the next calculation but retains all observed rows.
        if self.erase:
            self.persist=False
        self.believe()
        if self.erase:
            self.persist=True

def rank(q,s,f):
    # Same fresh donor-off solve as after_fit. Reuse predictions for two risk functions.
    forecasts=torch.stack([E.deploy(q.written([t[:,i] for t in q.sixty]),f,None,None,None,donor=False)
                           for i in range(64)],1)
    utility=(q.said.exp()[:,None]*forecasts.clamp(min=np.log(1e-4))).sum(-1)
    return (utility.sum(2).argmax(1),(utility*s.outside(s.asked)[:,None]).sum(2).argmax(1)),forecasts

@torch.no_grad()
def run(z,y,idx,arm,cap,seed=11,wide=8,pool=128,target=None):
    t0=time.process_time()
    W,columns,count,memory,_=NS.problems(z,y,idx)
    B=len(idx)*2
    rows=torch.arange(24).expand(B,-1)
    heard=W['labels'].clone()
    if arm=='cross':
        heard[:,16:24]=heard[torch.arange(B)^1,16:24]
    s=ST.Ledger(**W,heard=heard)
    s.columns,s.count=columns,count
    # Same three tensors consumed by refined.packed as absent.Waves. No unused calibration.
    from types import SimpleNamespace
    g=torch.Generator().manual_seed(4300)
    lib=SimpleNamespace(W=torch.randn(65536,10,2,generator=g)*.9,p=torch.rand(65536,10,generator=g)*6.3,o=torch.randn(65536,10,generator=g))
    p=Traced(lib,None,memory['after 16'],40,rows,TW.WITH,pool,wide)
    p.persist=arm not in ('cold','batch')
    p.erase=arm=='erase'
    p.spend=target
    p.rule=lambda t,w,i: (i%4>t) if arm=='ragged' else torch.ones_like(w,dtype=torch.bool)
    lots=(cap-8,) if arm=='batch' else (8,)*((cap-8)//8)
    done,trace,_=E.research_episode(None,s,FO.Budget(lots),torch.Generator('cpu').manual_seed(seed),policy=p)
    elapsed=time.process_time()-t0
    data={'root':p.root,'events':p.audit,'released':s.book.released.tolist(),'seconds_to_end':elapsed,
          'end_work':p.meter.tolist(),'decisions':[dict(positions=v.problems.tolist(),worth=v.worth.tolist(),
                rows=v.rows.tolist(),go=v.goes_on.tolist(),forecast=v.forecast.tolist()) for v in trace]}
    if cap==32 and arm in ("warm","cold","batch","cross","erase"):
        assert all(len(v.rows[0])==(24 if arm=="batch" else 8) for v in trace)
    assert p.root==twincheck(p.root_copy)
    outputs={}
    for i,m,own in done:
        assert m.advanced==m.j.shape[1]
        n=m.advanced+8
        q=m.part(m.kinds,seed*31+n)
        q.artifact(own)
        f=own.paid(m.j)
        bests,answers=rank(q,own,f)
        for key,chosen in zip(('full','outside'),bests):
            ix=torch.arange(len(i))
            g=q.written([a[ix,chosen] for a in q.sixty])
            fresh=E.deploy(g,f,None,None,None,donor=False)
            assert torch.equal(fresh,answers[ix,chosen])
            k=key+str(n)
            outputs[k]=dict(at=i.tolist(),choice=chosen.tolist(),graph=digest([TW.fields(g)]),
                forecast=digest([fresh]),scores=fresh.numpy(),fields=TW.fields(g).numpy())
            if n==16 and arm!='ragged':
                # Refit from scratch on 32. No additional rows enter the selected graph.
                fit=s.fitted(s.open[ix[:,None],rows],W['labels'][ix[:,None],rows])
                outputs[k]['late']=E.deploy(g,fit,None,None,None,donor=False).numpy()
                outputs[k]['fit32']=rows.tolist()
    data.update(fitted=s.book.read.tolist(),all_seconds=time.process_time()-t0,
                work=p.meter.tolist(),closed=s.book.closed.tolist())
    assert bool(s.book.closed.all()) and torch.equal(s.book.read,s.book.released>0)
    return data,outputs

def collect(src,path,n,arm):
    z,y=packet(src,'public'),packet(src,'replies')['replies']
    idx=np.arange(6)
    dest=Path(path)
    tag=arm+str(n)
    target=None
    if arm=='batch':
        target=float(np.mean(json.loads((dest/('warm%d.json'%n)).read_text())['end_work']))
    data,outs=run(z,y,idx,arm,n,target=target)
    values={}
    for key,d in outs.items():
        for f in list(d):
            if isinstance(d[f],np.ndarray):
                values[key+'_'+f]=d.pop(f)
    with (dest/(tag+'.npz')).open('xb') as f:
        np.savez_compressed(f,**values)
    with (dest/(tag+'.json')).open('x') as f:
        json.dump(dict(arm=arm,cap=n,target=target,outputs=outs,**data),f)
        f.write('\n')
    print(tag,round(data['all_seconds'],2),np.mean(data['end_work']),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    collect(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
