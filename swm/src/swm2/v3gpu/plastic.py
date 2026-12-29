"""Evidence-branch investigator for noisy, reusable operation tables.

This module dispatches from episode.research_episode and episode.deploy.
All fitted classifier coefficients are discarded at export. Observations,
rather than the judge's targets, determine both the graph and readout split.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from . import bank as BK, tables as TB, solve as SO

# A graph consists of two table lookups per example with optional rerouting,
# signed linear combinations and either a single or region-specific readout.
MODES = ('keep', 'edit', 'compose', 'split', 'raw')
N = len(MODES)


class Study:
    """Host. The investigator receives public inputs and each purchased reply."""
    def __init__(self, b):
        self.inputs = SimpleNamespace(**{k: getattr(b, k) for k in
             ('B','T','dev','first','first_y','asked','slots','k','tables',
              'donor_X','donor_y','classes','lots','name','column','side')})
        self._true = b._true
        self._heard = b._heard
        self.actions = torch.zeros(b.B, 2, dtype=torch.long, device=b.dev)
        self._y = b.first_y.clone()
        self._x = b.first.clone()
        self._on = torch.ones_like(self._y, dtype=torch.bool)

    def pay(self, action, cap):
        # -1 terminates, 0 buys inside, 1 buys outside
        b = self.inputs
        assert ((action >= -1) & (action <= 1)).all()
        r = torch.arange(b.B, device=b.dev)
        valid = action >= 0
        assert ((self.actions.sum(1) < cap) | ~valid).all()
        region = action.clamp_min(0)
        j = torch.where(region == 1, b.name, 1-b.name)
        idx = 4*self.actions[r,region,None].clamp_max(5) + torch.arange(4,device=b.dev)
        x = b.lots[r,j].gather(1,idx[...,None].expand(-1,-1,b.first.shape[-1]))
        self._x = torch.cat((self._x,x),1)
        self._on = torch.cat((self._on, valid[:,None].expand_as(idx)),1)
        self._y = torch.cat((self._y, self._true[r,j].gather(1,idx).masked_fill(~valid[:,None],0)),1)
        self.actions[r,region] += valid.long()
        return x, self._heard[r,j].gather(1,idx).masked_fill(~valid[:,None],0)


def outside(b, x):
    return x.gather(2,b.column[:,None,None].expand(-1,x.size(1),1)).squeeze(2)*b.side[:,None]>0


@dataclass
class Program:
    # Actual executable tables in canonical input order. No trained classifier.
    original: torch.Tensor
    replacement: torch.Tensor
    slots: torch.Tensor
    mode: torch.Tensor

    def project(self, b, x):
        o = outside(b, x)
        edit = ((self.mode==1)|(self.mode==2))[:,None] & o
        out = []
        for j in (0,1):
            u,v = x.gather(2,self.slots[:,None,2*j:2*j+2].expand(-1,len(x[0]),-1)).unbind(2)
            t = lambda p: TB.table(p[:,j],u,v).clamp(-4,4)
            out.append(torch.where(edit,t(self.replacement),t(self.original)))
        return torch.stack(out,-1)


def fit(art,b,x,y,on,q,cv=False):
    # Solve each readout only on its own observed rows. With no data on a
    # side, use the shared readout. Never send an empty fit to SO.solve.
    o = outside(b,x)
    k = art.project(b,x)
    query = k[:,:1] if cv else art.project(b,q)
    part = (art.mode==3) & (o & on).any(1) & (~o & on).any(1)
    raw = art.mode==4
    def read(k,q,on):
        return SO.solve(k,q,y,on,b.classes)[0 if cv else 1]
    # One fixed padded width for raw and derived inputs. Zero padding
    # contributes neither distance nor variance to SO.solve.
    pad = lambda z: torch.nn.functional.pad(z,(0,x.size(-1)-z.size(-1)))
    z = torch.where(raw[:,None,None],x,pad(k))
    u = torch.where(raw[:,None,None],x[:,:1] if cv else q,pad(query))
    first = read(z,u,on & ~(part[:,None]&o))
    if part.any():
        right = read(z,u,torch.where(part[:,None],on&o,on))
        first = torch.where((part[:,None] & (o if cv else outside(b,q)))[...,None],right,first)
    return first


def deploy(art,env,judge=None):
    b = env.inputs
    p = fit(art,b,env._x,env._y,env._on,b.asked)
    return p if judge is None else -p.clamp_min(-9.21034).gather(2,judge[...,None]).squeeze(2)


class Beliefs:
    """The donor supplies a prior forecast for each possible single edit.
    A second update combines functions in proportion to evidence. Construction
    happens before deployment. No query label enters this object."""
    def __init__(self,b,memory,nodes=None):
        self.b = b
        if memory is not None:
            b.tables = memory.apply(b.tables)
        if nodes is None:
            nodes = BK.donors(b,rows=min(96,b.donor_X.size(1)))
        self.nodes = nodes
        self.r = torch.arange(b.B,device=b.dev)
        self.zero = torch.zeros_like(b.k)
        self.x,self.y = b.first,b.first_y
        self.on = torch.ones_like(self.y,dtype=torch.bool)
        self.count = torch.zeros(b.B,2,device=b.dev,dtype=torch.long)
        self.out = outside(b,b.asked).float().mean(1)
        self.old = b.tables[self.r[:,None],nodes//2]
        self.old = torch.where((nodes%2==1)[...,None,None],self.old.mT,self.old)
        self.logit = b.tables.new_full((b.B,8*b.T+2),.4/(8*b.T))
        self.logit[:,0],self.logit[:,-1]=.4,.2
        self.logit=self.logit.log()
        # Precompute forecasts from public, unlabeled offers. No replies here.
        far,near=b.lots[self.r,b.name],b.lots[self.r,1-b.name]
        self.offers=torch.stack((near,far),1)
        def old(x):
            return BK.quantities(b.tables,b.slots,nodes,self.zero,x,torch.zeros_like(x[:,:,0],dtype=torch.bool))
        n=b.T*4
        values=BK.readings(b.tables,b.slots,far)
        values=torch.stack((values,-values),4).flatten(2,4)
        q=old(far)[:,None].expand(-1,2*n+1,-1,-1).clone()
        q[:,1:n+1,:,0]=values[:,0]
        q[:,n+1:,:,1]=values[:,1]
        full=torch.cat((old(near),q.flatten(1,2)),1)
        p=TB.solved(old(b.donor_X),full,b.donor_y,torch.ones_like(b.donor_y,dtype=torch.bool),b.classes)
        self.near=p[:,:24]
        self.far=p[:,24:].view(b.B,2*n+1,24,SO.C)
        self.events=[]

    def forecast(self):
        at=4*self.count.clamp_max(5)[...,None]+torch.arange(4,device=self.b.dev)
        r=self.r
        near=self.near[r[:,None],at[:,0]]
        far=self.far.gather(2,at[:,1,None,:,None].expand(-1,self.far.size(1),-1,SO.C))
        raw=SO.solve(self.x,self.offers[r,1][r[:,None],at[:,1]],self.y,self.on,self.b.classes)[1]
        far=torch.cat((far,raw[:,None]),1)
        w=self.logit.log_softmax(1)
        pred=torch.logsumexp(w[:,:,None,None]+far,1)
        h=lambda p: -(p.exp()*p).sum(-1).mean(-1)
        inf=h(pred)-(w.exp()*h(far)).sum(1)
        return torch.stack([near,pred],1),far,torch.stack([h(near),h(pred),inf],1)

    def observe(self,a,x,y,forecasts):
        p,far,info=forecasts
        log=far.gather(3,y[:,None,:,None].expand(-1,far.size(1),-1,1)).squeeze(-1)
        inc=.6*log.clamp_min(TB.FLOOR).sum(-1)
        self.logit+=inc*(a==1)[:,None]
        m=a>=0
        self.count[self.r,a.clamp_min(0)]+=m.long()
        self.x=torch.cat((self.x,x),1)
        self.y=torch.cat((self.y,y),1)
        self.on=torch.cat((self.on,m[:,None].expand_as(y)),1)
        err=-p[self.r,a.clamp_min(0)].gather(2,y[...,None]).squeeze(-1).mean(1)
        self.events.append(dict(action=a.clone(), forecast=p, observed=y, error=err*m,
                                belief=self.logit.clone(),information=info))

    def graphs(self):
        # 2 nodes x T anonymous tables x orientation x sign
        b=self.b
        w=self.logit[:,1:-1].reshape(b.B,2,b.T,2,2)
        i=self.logit[:,1:-1].argmax(1)
        node=i//(4*b.T)
        which=torch.arange(2,device=b.dev)[None,:]==node[:,None]
        value=b.tables[self.r,(i//4)%b.T]
        value=torch.where((i%4>=2)[:,None,None],value.mT,value)
        value=value*(1-2*(i%2))[:,None,None]
        hard=torch.where(which[...,None,None],value[:,None],self.old)
        # Use the whole posterior, preserving uncertain edges to the old node.
        share=w.flatten(2).logsumexp(2).softmax(1)
        weight=w.flatten(2).softmax(2).reshape_as(w)
        signed=weight[...,0]-weight[...,1]
        mix=torch.einsum('bjt,bthw->bjhw',signed[...,0],b.tables)
        mix+=torch.einsum('bjt,btwh->bjhw',signed[...,1],b.tables)
        soft=torch.lerp(self.old,mix,share[...,None,None])
        return [Program(self.old,t,b.slots,torch.full_like(b.k,j))
                for j,t in enumerate((self.old,hard,soft,self.old,self.old))]

    def features(self,graphs,blind=False):
        b=self.b
        info=self.forecast()[-1]
        pub=torch.stack([self.out,b.k.float()/4,self.count[:,0]/6,self.count[:,1]/6],1)
        if blind:
            return torch.cat((pub,pub.new_zeros((b.B,14))),1)
        z=self.logit.log_softmax(1)
        c=torch.stack((z[:,0],z[:,1:-1].logsumexp(1),z[:,-1],z[:,1:-1].amax(1)),1)
        scores=[]
        for graph in graphs:
            yhat=fit(graph,b,self.x,self.y,self.on,None,cv=True)
            ll=yhat.gather(2,self.y[...,None]).squeeze(2).clamp_min(-8)
            scores.append((ll*self.on).sum(1)/self.on.sum(1))
        err=self.events[-1]['error'] if self.events else self.out*0
        ent=-(z.exp()*z).sum(1)
        return torch.cat([pub,info,c.clamp_min(-20)/5,torch.stack(scores,1),err[:,None],ent[:,None]/4],1)


def export(graphs,mode):
    b=graphs[0]
    t=torch.stack([g.replacement for g in graphs],1)
    return Program(b.original,t[torch.arange(len(mode),device=mode.device),mode],b.slots,mode)


@torch.no_grad()
def run(agent,env,policy,budget,memory,intervention):
    assert 0<=budget<=6 and not env.actions.any()
    s=Beliefs(env.inputs,memory)
    live=torch.ones_like(s.b.k,dtype=torch.bool)
    h=None
    for t in range(budget+1):
        p=s.forecast()
        graphs=s.graphs()
        features=s.features(graphs)
        if intervention is not None:
            features=intervention(t,features)
        if hasattr(getattr(agent,'builder',None),'record'):
            agent.builder.record(s,graphs)
        mode,action,h=agent.step(s,features,h,policy,t,budget,live)
        if t==budget:
            break
        live=live & (action>=0)
        if not live.any():
            break
        a=torch.where(live,action,-1)
        x,y=env.pay(a,budget)
        s.observe(a,x,y,p)
    if getattr(agent,'builder',None) is not None:
        return agent.builder.finish(s,graphs),s.events,s
    return export(graphs,mode),s.events,s
