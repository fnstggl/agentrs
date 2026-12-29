"""Bounded contingent search. The evaluator-only codebook is a test of search,
never an input to the learner. Forecasts uses the learned simulation instead.
"""
from collections import defaultdict
from dataclasses import dataclass
from .schema import require

STOP=(1,())


@dataclass(frozen=True)
class Search:
    value:float
    best:set
    ranked:tuple


def ordinary(model,meter,beam=8,horizon=3,cap=50000):
    """Keep up to beam paid actions by immediate expected utility at each node.
    Replan conditional on the observable reply. Stop is always retained.
    Charge every discarded expansion. Abort on overrun, never return half a policy.
    """
    require(beam>0 and horizon>=0)
    used=meter.bill().simulations
    def charge():
        nonlocal used
        require(used<cap)
        used+=1
        meter.add('deployment',simulations=1,calls=1)

    def utility(state):
        meter.add('deployment',calls=model.count(state))
        return model.value(state)

    def expand(state,depth):
        scores={STOP:utility(state)}
        if depth:
            frontier=[]
            for a,cost in model.actions(state):
                if a==STOP:
                    continue
                children=model.predict(state,a,charge)
                require(abs(sum(p for p,_ in children)-1)<1e-6)
                immediate=sum(p*utility(s) for p,s in children)-cost
                frontier.append((immediate,a,cost,children))
            frontier.sort(key=lambda z:-z[0])
            for immediate,a,cost,children in frontier[:beam]:
                if depth==1:
                    scores[a]=immediate
                else:
                    scores[a]=sum(p*expand(s,depth-1).value for p,s in children)-cost
        best=max(scores.values())
        return Search(best,{a for a,v in scores.items() if abs(v-best)<1e-9},
                      tuple(sorted(scores.items(),key=lambda t:-t[1])))
    return expand(model.root,horizon)


def marginal(view):
    """Strong supplied control on direct consoles. Enumerate consistent
    signed projections and maximize the one-measurement reduction in
    identification error less cost. Assume identity actuator bindings.
    """
    col=dict(view.items)
    lamp=col[view.goal.handle]
    candidates=[(j,d) for j,z in view.items if z[0]==0 for d in (0,1)
                if all(b<0 or (a^d)==b for a,b in zip(z[1:],lamp[1:]))]
    if len(candidates)<2 or not view.legal:
        return STOP
    charges=dict(zip(view.legal,view.prices))
    read=(2,())
    scores={STOP:0.}
    for act in view.legal:
        if act==read or (act[0]==0 and view.remaining>1):
            ys={col[j][-1]^d^int(act[1]==(j,)) for j,d in candidates}
            cost=charges[read]+(charges[act] if act!=read else 0)
            scores[act]=(len(ys)-1)/len(candidates)-cost/1000
    return max(scores,key=scores.get)


class Codebook:
    """Offline exact-model unit test. All possible worlds, no true index."""
    def __init__(self,worlds):
        from .worlds.bench import Console
        ws=tuple(worlds)
        views={Console(w).reset() for w in ws}
        require(len(views)==1)
        v=views.pop()
        self.menu=tuple((a,c/1000) for a,c in zip(v.legal,v.prices))
        self.sets=[[w.position(m) for m in range(64)] for w in ws]
        self.samples=[[w.lamps(x) for x in range(64)] for w in ws]
        self.targets=[[w.correct(x) for x in range(64)] for w in ws]
        fresh=set(range(64))-set(ws[0].rows)
        diff={x for x in fresh if len({t[x] for t in self.targets})>1}
        self.root=tuple(range(len(ws))),0,frozenset(diff or fresh)

    def count(self,state):
        return len(state[0])

    def actions(self,state):
        return self.menu

    def value(self,state):
        ids,_,inputs=state
        require(inputs)
        gains=0
        for x in inputs:
            plus=sum(self.targets[j][x] for j in ids)
            gains+=max(plus,len(ids)-plus)
        return gains/(len(ids)*len(inputs))

    def predict(self,state,a,charge):
        ids,buttons,xs=state
        op,args=a
        if op==0:
            buttons^=1<<args[0]
        elif op==3:
            buttons=0
        groups=defaultdict(list)
        for j in ids:
            charge()
            x=self.sets[j][buttons]
            y=self.samples[j][x] if op==2 else None
            groups[x,y].append(j)
        return [(len(g)/len(ids),(tuple(g),buttons,xs-{x} if op==2 else xs))
                for (x,y),g in groups.items()]


class Forecasts:
    """A trajectory keeps its initially drawn hypothesis across every branch.
    Observationally identical futures are pooled before the next decision.
    """
    def __init__(self,model,view,rng,count=3):
        require(count>=1)
        self.model=model
        start=model.start(view)
        self.root=tuple((1/count,model.draw(rng),start) for _ in range(count))

    def count(self,state):
        return len(state)

    def value(self,state):
        return sum(mass*self.model.value(h,j) for mass,j,h in state)

    def actions(self,state):
        v=state[0][2].view
        return tuple((a,c/1000) for a,c in zip(v.legal,v.prices)) if v.remaining else ()

    def predict(self,state,a,charge):
        groups=defaultdict(list)
        for mass,j,h in state:
            charge()
            for prob,nxt,_ in self.model.outcomes(h,a,j):
                if prob>0:
                    groups[nxt.view].append((mass*prob,j,nxt))
        result=[]
        for g in groups.values():
            total=sum(m for m,_,_ in g)
            result.append((total,tuple((m/total,j,h) for m,j,h in g)))
        return result
