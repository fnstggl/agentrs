"""Judge-side shortest error trace without enumerating register states."""
from collections import deque
from lab.continuations import Circuit
from lab.polarity import Representation,read
from lab.graph import check
from .review.suffix_check import symbolic_check


def wrong_wire(c,t,y,head):
    """Track just the dependency of the final output, working backwards.

    Item (code, state, bit) asks whether the expression code on *some*
    prefix reaching state can disagree with bit. When state is reset, the
    empty prefix is allowed. A literal still has to be reachable.
    """
    a=len(c.emission)
    prev=[[] for _ in y]
    queue=deque()
    seen=set()
    def add(code,s,b,w):
        key=code,s,b
        if key not in seen:
            seen.add(key)
            queue.append((code,s,b,w))
    for j,k in enumerate(t):
        s,x=divmod(j,a)
        prev[k].append((s,x))
        add(c.emission[x],s,y[k],(x,))
    while queue:
        code,s,b,w=queue.popleft()
        if code<0:
            if read(-1-code,head)==b:
                continue
            if s==0:
                return w
            for i,x in prev[s]:
                add(code,i,b,(x,)+w)
        else:
            r=code//2
            target=b^(code&1)
            if s==0 and read(c.initial[r],head)!=target:
                return w
            for i,x in prev[s]:
                add(c.update[r][x],i,target,(x,)+w)
    return None


def wrong_flat(g,t,y,head):
    queue=[(0,0,())]
    visited={(0,0)}
    for i,j,h in queue:
        for x,(tag,f) in enumerate(g.edges[i]):
            k=t[g.letters*j+x]
            if read(tag,head)!=y[k]:
                return h+(x,)
            if (f,k) not in visited:
                visited.add((f,k))
                queue.append((f,k,h+(x,)))
    return None


def evaluate(model,vm,values,family):
    if isinstance(model,Circuit):
        symbolic_check(model,vm)
        wrong=wrong_wire
        a=len(model.emission)
    else:
        check(isinstance(model,Representation))
        a=model.letters
        for s,row in enumerate(model.edges):
            for x,(tag,k) in enumerate(row):
                check(vm.step((s,),x)==((k,),tag))
        wrong=wrong_flat
    first=None
    errors=0
    for i,(t,y) in enumerate(family):
        head=[v[i] for v in values]
        w=wrong(model,t,y,head)
        if w is not None:
            errors+=1
            j=0
            z=vm.initial
            for x in w:
                z,code=vm.step(z,x)
                j=t[a*j+x]
            actual=y[j]
            predicted=read(code,head)
            check(predicted!=actual)
            if first is None or len(w)<len(first['word']):
                first=dict(terminal=i,word=w,actual=actual,predicted=predicted)
    return dict(wrong_terminals=errors,first=first,exact=errors==0)


def anchors(g,tests):
    """Shortest reset representatives for a model composed from inferred tables."""
    hits={}
    if isinstance(g,Circuit):
        for j,q in enumerate(tests):
            hits.setdefault(g.initial[j]//2,[]).append((len(q),q,g.initial[j]))
        for q,row in zip([(),*tests],[g.emission,*g.update],strict=True):
            for x,k in enumerate(row):
                if k<0:
                    hits.setdefault((-1-k)//2,[]).append((1+len(q),(x,)+q,-1-k))
    else:
        todo=[(0,())]
        seen={0}
        for i,q in todo:
            for x,(tag,f) in enumerate(g.edges[i]):
                h=q+(x,)
                hits.setdefault(tag//2,[]).append((len(h),h,tag))
                if f not in seen:
                    seen.add(f)
                    todo.append((f,h))
    words=[]
    for j in range(g.slots):
        _,w,tag=min(hits[j])
        check(tag==2*j)
        words.append(w)
    return tuple(words)
