"""Generate development ceilings for a public hidden-binding task. No learner results."""
from dataclasses import replace
from itertools import permutations
import json
from .worlds.bench import World,direct,circuit
from .worlds.pairs import twins,distance
from .worlds.coupled import actuators
from .worlds.exceptions import mixed
from .worlds.pairs import unknown
from .worlds.nuisance import variants,novelty
from .oracle import plan,tree
from .twins import change_goal


def wiring():
    interaction=circuit(lambda x:(x&1)&((x>>2)&1))
    rules=[(direct(4)^delta,direct(0),direct(2)) for delta in (0,interaction)]
    for order in permutations((0,2,5)):
        mapping=tuple(sum(((m>>j)&1)<<k for j,k in enumerate(order)) for m in range(64))
        for l in rules:
            yield World(laws=l,movement=mapping,rows=(0,2,8,10,16,18,24,26))


def summary():
    ceilings=[]
    for price in (0,30,210,480):
        ws=tuple(replace(w,fees=(5,price,20)) for w in wiring())
        for k in (2,3,4):
            v,actions=plan(ws,k)
            if k<=3:
                q,b=tree(ws,k)
                assert abs(v-q)<1e-10 and b==actions
            ceilings.append(dict(price=price,horizon=k,hidden=v,known=plan(ws[:2],k)[0],
                                 choices=sorted(actions)))
    checks=[]
    for seed in range(32):
        a,b,c=change_goal(seed)
        sets=[plan(z,2)[1] for z in (a,b,c)]
        assert sets[0].isdisjoint(sets[1]) and sets[0]==sets[2]
        choices=[distance(*z) for z in
                 (twins(seed),actuators(seed),actuators(seed,3),twins(seed,locked=True))]
        assert choices==[2,3,4,None]
        checks.append(dict(seed=seed,minimum=choices,goal_choices=[sorted(z) for z in sets]))
    lure=variants(47)
    pooled=tuple(mixed(13))
    curve=[]
    for k in range(4):
        v,actions=plan(pooled,k)
        ref,opts=tree(pooled,k)
        assert abs(v-ref)<1e-10 and actions==opts
        curve.append(dict(moves=k,net=v,optimal=sorted(actions)))
    hidden,buttons=plan(tuple(unknown(75)),2)
    return dict(development=True,utility=ceilings,checks=checks,mixed=curve,
                uniform_wiring=dict(net=hidden,optimal=sorted(buttons)),
                lure=novelty(lure[0]),optimal=sorted(plan(lure,3)[1]))


if __name__=='__main__':
    print(json.dumps(summary(),separators=(',',':')))
