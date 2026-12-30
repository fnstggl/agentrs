"""Development host. A bounded editable string. No learner imports."""
from collections import deque
from random import Random

def device(seed,kind):
    rng=Random('editor/%d'%seed)
    chars=rng.sample(range(4),3)
    keys=rng.sample(range(4),4)
    a,b,x,y=keys
    source=[[1 if u==a else 2 if u==b else s for u in range(4)] for s in range(3)]
    setup=[tuple(rng.choices([a,b],k=6)) for _ in range(8)]
    setup[0]=(a,b,a,a,b,b)
    base=dict(graph=source,labels=chars)
    if kind in ('keep','relabel'):
        labels=chars if kind=='keep' else chars[1:]+chars[:1]
        return base,dict(graph=source,labels=labels),setup
    rng=Random('editor/%d/%s'%(seed,kind))
    n={'practice':2,'short':3,'long':4,'splice':4}[kind]
    if rng.randrange(2):x,y=y,x
    stride=rng.randrange(1,n)
    order=list(range(n))
    rng.shuffle(order)
    if order[0]==0:order.reverse()
    def apply(v,u):
        tape=deque(v,maxlen=n)
        if u in (a,b):
            if kind=='splice' and u==b:
                tape.rotate(-1)
                tape.appendleft(2)
            else:
                tape.appendleft(1 if u==a else 2)
        elif u==x:
            tape.popleft()
            tape.append(0)
        elif kind=='splice':
            tape=deque(tape[i] for i in order)
        else:
            tape.rotate(stride)
        return tuple(tape)
    states=[(0,)*n]
    ids={states[0]:0}
    g,l=[],[]
    for v in states:
        l.append(chars[v[0]])
        row=[]
        for u in range(4):
            t=apply(v,u)
            if t not in ids:
                ids[t]=len(states)
                states.append(t)
            row.append(ids[t])
        g.append(row)
    return base,dict(graph=g,labels=l),setup
