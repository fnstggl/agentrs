"""Reopen an edit prior by conditioning a wider search on promising programs.

The coarse computation is shared across all modes. At a refresh, propose
many continuous changes to a few recipient graphs. Predict each offered
outcome under the current hypotheses before asking a question. Export
one executable tree, with all edits persisted in its operation weights.
"""
from dataclasses import dataclass
import torch
from . import assembly as A, combine as C, conventions as CV, edit_basis as E


@dataclass(frozen=True)
class Explore:
    direction: torch.Tensor
    mode: str='soft'
    design: str='active'
    force: tuple=()
    width: int=32
    refresh: int=4
    trust: float=.7
    controller: object=None
    carry: bool=False
    screen_once: bool=False
    inquire: object=None
    grammar: object=None
    transfer: str="both"
    exporter: object=None
    routing: object=None
    retain: object=None
    pause_after: int=None
    final_refresh: bool=True
    evidence_rule: object=None


def edits(policy):
    # 25 signed magnitudes on the learned direction plus
    # a full disk. The central ray recurs in soft and narrow search.
    v=policy.direction
    if v.shape!=(2,) or abs(v.norm().item()-1)>.0001:
        raise ValueError("invalid direction")
    if policy.mode not in ('soft','narrow','uniform'):
        raise ValueError('mode')
    t=torch.arange(100)
    angle=torch.pi*(t*.61803398875 % 1)*2
    broad=torch.stack((angle.cos(),angle.sin()),1)*(.51*((t+.5)/100).sqrt())[:,None]
    ray=torch.linspace(-.51,.51,25)[:,None]*v
    if policy.mode=='narrow':
        return torch.linspace(-.51,.51,125)[:,None]*v,torch.ones(125)/125
    if policy.mode=='uniform':
        # A fixed, history-free broad proposal.
        t=torch.arange(125)
        angle=torch.pi*(t*.61803398875 % 1)*2
        return torch.stack((angle.cos(),angle.sin()),1)*(.51*((t+.5)/125).sqrt())[:,None],torch.ones(125)/125
    w=policy.trust
    if not 0<w<1:
        raise ValueError('trust')
    return torch.cat((ray,broad)),torch.cat((torch.full((25,),w/25),torch.full((100,),(1-w)/100)))


def render(programs,X,edits_):
    # Evaluate the same wiring under every perturbation of the gate.
    # Batch slots are instructions in post-order, with empty slots padded.
    d=X.shape[1]
    def encode(t,ops):
        if isinstance(t,int):
            return t
        a=encode(t[1],ops)
        b=encode(t[2],ops)
        ops.append([t[0],a,b])
        return d+len(ops)-1
    plans=[]
    signs=[]
    for p in programs:
        seq=[]
        encode(p.tree,seq)
        plans.append(seq)
        signs.append([s.sign for s in p.ops])
    last=max(3,max(map(len,plans)))
    plans=[z+[[2,0,0]]*(last-len(z)) for z in plans]
    signs=torch.tensor(signs)
    base=programs[0].ops[0].op
    R=len(edits_.weights)
    K=len(programs)
    cols=X.T[None,None].expand(R,K,-1,-1)
    ids=torch.arange(K)
    for slot in torch.tensor(plans).transpose(0,1):
        k,i,j=slot.T
        a,b=cols[:,ids,i],cols[:,ids,j]
        f=A.step(base,a,b)*signs[:,0,None]
        g=A.step(edits_,a,b)*signs[:,1,None]
        z=torch.where(k[:,None]==0,f,torch.where(k[:,None]==1,g,cols[:,:,-1]))
        cols=torch.cat((cols,z[:,:,None]),2)
    return cols[:,:,-1].transpose(0,1).flatten(0,1)


def compile_coarse(bank,X):
    # All seven views share program order. Remove the edit index before
    # the second stage so the beam cannot fill with copies of one program.
    settings=E.policy(bank,E.universal()).settings
    views=[C.compile_all(option,X,C.Search()) for option in settings]
    n=len(views[0][1])
    def emit(i):
        k,j=divmod(i,n)
        return C.write(views[k][0],settings[k],.03,j)
    return torch.cat([z for _,z in views]).reshape(7,4*n,-1),emit


@torch.no_grad()
def run(bank,h,p,budget):
    """Default calls return an episode. A funded group can request one decision barrier."""
    it=_explore(bank,h,p,budget)
    if p.pause_after is not None:
        if type(p.pause_after) is not int or not 0<p.pause_after<budget or p.controller is not None:
            raise ValueError("invalid decision barrier")
        return it
    try:
        next(it)
    except StopIteration as done:
        return done.value
    raise RuntimeError("unexpected suspension")


@torch.no_grad()
def _explore(bank,h,p,budget):
    if budget<0 or budget>len(h.offers) or (p.force and len(p.force)!=budget):
        raise ValueError('budget')
    if p.design not in ('active','passive','open','remote','frozen_remote','design'):
        raise ValueError('design')
    x=torch.cat((h.X,h.offers))
    ix=list(range(len(h.y)))
    start=len(ix)
    used=torch.zeros(len(h.offers),dtype=torch.bool)
    delta,prior=edits(p)
    if p.routing is None:
        coarse,emit=compile_coarse(bank,x)
        bias=None if p.grammar is None else p.grammar.log_ratio(x.shape[1],p.transfer)
        def screen(X,y):
            losses=A.fit(coarse[:,:,ix],y,.03)[0]
            return losses.amin(0),losses.numel()
    else:
        if p.grammar is not None:
            raise ValueError("conflicting search spaces")
        screen,emit,bias=p.routing.prepare(bank,x.shape[1])
    if bias is not None and p.inquire is not None and not getattr(p.inquire,"uses_reweighted_predictions",False):
        raise ValueError("acquisition rule must respect the structural prior")
    ops=E.move(bank[1],delta)
    trace=[]
    fits=refreshes=proposed=0
    for k in range(budget+1):
        evicted=False
        if k==0 or (not p.screen_once and (k%p.refresh==0 or (p.final_refresh and k==budget))):
            rank,cost=screen(h.X,h.y)
            fits+=cost
            if p.routing is not None or refreshes==0:
                proposed+=cost
            refreshes+=1
            if bias is not None:
                temp=max(.005,1.6*float(rank.min())/(len(ix)-2))
                rank=rank-temp*bias
            candidates=rank.topk(p.width,largest=False).indices.tolist()
            if k and p.retain is not None:
                if p.carry:
                    raise ValueError("choose one retention rule")
                # Only the last answer is new since the posterior was computed.
                candidates=p.retain(candidates,keep,prob,pred[:,row],reply,previous_temp,selected)
                if (len(candidates)!=p.width or len(set(candidates))!=p.width or
                    not all(0<=u<len(rank) for u in candidates)):
                    raise ValueError("invalid survivors")
            keep=candidates
            if k:
                # Save only the signed wiring. Re-estimate the operation and
                # refit the readout exactly as for every competing hypothesis.
                evicted=selected not in keep
                if p.carry and evicted:
                    keep[-1]=selected
            programs=[emit(j) for j in keep]
            values=render(programs,x,ops)
            proposed+=len(values)
        loss,a,b=A.fit(values[:,ix],h.y,.03)
        fits+=len(loss)
        temp=max(.005,1.6*float(loss.min())/(len(ix)-2))
        logw=-loss/temp+prior.log().repeat(p.width)
        if bias is not None:
            logw=logw+bias[keep].repeat_interleave(len(delta))
        pred=a*values[:,start:]+b
        if p.evidence_rule is not None:
            lp=prior.log().repeat(p.width)
            if bias is not None:
                lp=lp+bias[keep].repeat_interleave(len(delta))
            logw=p.evidence_rule(values[:,ix],h.y,a,b,pred,loss,lp)
            if logw.shape!=loss.shape or not torch.isfinite(logw).all():
                raise ValueError("invalid evidence")
        prob=logw.softmax(0)
        mu=prob@pred
        # Choose a single executable program close to the predictive mean.
        risk=((pred[:,~used]-mu[~used])**2).mean(1) if not used.all() else loss*0.
        winner=int((risk+loss/len(ix)).argmin())
        j,q=divmod(winner,len(delta))
        selected=keep[j]
        base=programs[j]
        op=CV.Oriented(ops.take(q),base.ops[1].sign)
        out=C.Program(base.tree,(base.ops[0],op),base.ridge)
        torch.testing.assert_close(C.evaluate(out,h.X),values[winner,ix],atol=2e-6,rtol=2e-5)
        if p.exporter is not None:
            out=p.exporter(h.offers,programs,ops,a,b,prob,pred,winner)
        if k==budget:
            break
        var=(prob@(pred-mu).square()).clamp_min(0.)
        if p.controller is not None:
            alive=~used
            best=int(loss.argmin())
            nearest=torch.topk(loss,8,largest=False).values
            residual=(a[winner]*values[winner,ix]+b[winner]-h.y).abs()
            signal=[k,float(var[alive].max()),float(var[alive].mean()),
                    float(loss[best]/len(ix)),float(prob[winner]),float(prob.square().sum()),
                    float(nearest[-1]-nearest[0]),float((pred[winner,alive]-mu[alive]).square().mean()),
                    float(a[winner].abs()),float(h.y.std()),float(residual.max()),
                    float(residual.mean()),abs(trace[-1]['error']) if trace else 0.,
                    float((pred[winner,alive]-h.y.mean()).abs().max())]
            if p.controller(signal):
                break
        if k==0:
            first=var.clone()
        if p.design in ('remote','frozen_remote'):
            # A rank-one Gaussian update estimates how much learning the
            # result of one offer reduces uncertainty on the OTHER inputs.
            residual=pred-mu
            cov=residual.T@(prob[:,None]*residual)
            gain=cov.square()
            gain.fill_diagonal_(0)
            remote=gain[:,~used].sum(1)/(var+.001)
            if k==0:
                opening=remote.clone()
            v=remote if p.design=='remote' else opening
        elif p.design=='design':
            # Label-blind greedy log-determinant design on raw coordinates.
            u=torch.cat((torch.ones(len(h.X),1),h.X),1).double()
            v0=torch.cat((torch.ones(len(h.offers),1),h.offers),1).double()
            v=((v0@torch.linalg.inv(u.T@u+.01*torch.eye(u.shape[1])))*v0).sum(1)
        else:
            v={'active':var,'open':first,'passive':-torch.arange(len(used)).float()}[p.design]
        if p.inquire is not None:
            # The acquisition rule has no access to the host or the grading set.
            v=p.inquire(h.X,h.y,h.offers,~used,pred,prob,winner,loss,
                        values[:,ix],values[:,start:],programs,ops,prior)
            if v.shape!=var.shape or not torch.isfinite(v).all():
                raise ValueError('invalid question scores')
        row=p.force[k] if p.force else int(v.masked_fill(used,-torch.inf).argmax())
        if not 0<=row<len(used) or used[row]:
            raise ValueError('offer')
        if p.pause_after==k:
            # Nothing downstream of the barrier runs until a decision is sent.
            # Only the prices already paid and public numerical summaries leave here.
            quotes=tuple((u['forecast'],u['alternative'],u['error']) for u in trace)
            diagnostic=(float(var[~used].mean()),float(var[row]),float(prob.square().sum()),
                        float(loss.min()/len(ix)),float((risk*prob).sum()))
            go=yield (quotes,(float(pred[winner,row]),float(mu[row])),diagnostic)
            if type(go) is not bool:
                raise ValueError("expected boolean continuation")
            if not go:
                break
        trace.append(dict(before=out,row=row,evicted=evicted,selected=selected,forecast=float(pred[winner,row]),
                          alternative=float(mu[row]),variance=float(var[row]),
                          mass=float(prob.reshape(-1,len(delta))[:,:25].sum())))
        previous_temp=temp
        reply=h.buy(row)
        trace[-1]['error']=float(pred[winner,row]-reply)
        used[row]=True
        ix.append(start+row)
    return out,trace,dict(fits=fits,refreshes=refreshes,proposals=proposed)
