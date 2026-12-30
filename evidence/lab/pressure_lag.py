"""New held-out rule. After first emptying, delayed activation requires
a release, while repeating the fill cancels it. World and grader only.
"""
from .pressure_host import instrument,setup,test
from .pressure_proof import representatives,event,guess_step
from .graph import check

def fixture(seed,kind):
    b,fn,G,j=instrument(seed,kind)
    if kind!='lag':return b,fn,G,j
    def measure(words):
        full=set()
        spent=pending=False
        out=[]
        for w in words:
            for i,(a,r) in enumerate(G):
                if not w&r:
                    if i==j:
                        spent|=i in full
                        pending=False
                    full.discard(i)
                elif i==j and spent and i not in full:
                    if w&a==a:pending=not pending
                    elif pending:
                        pending=False
                        full.add(i)
                elif w&a==a:full.add(i)
            out.append(len(full))
        return out
    return b,measure,G,j

def reference(G,j,k,s,w):
    from .pressure_proof import real_step
    if k!='lag':return real_step(G,j,k,s,w)
    states=list(real_step(G,j,'basic',s,w)[0])
    states[j]=((0,1,0),(1,1,2),(2,3,2),(1,2,2))[s[j]][event(G[j],w)]
    return tuple(states),states.count(1)

def separate(G,j,k,m,h,b):
    # Counterexample on the joint alphabet. G includes donor here.
    words=representatives(tuple(sorted(set(G+list(m[0])))))
    first=((0,)*len(G),(0,)*len(m[0]))
    paths={first:[]}
    todo=[first]
    for a,c in todo:
        for w in words:
            t,v=reference(G,j,k,a,w)
            u,y=guess_step(m,c,w)
            if k=='reverse':v=len(G)-v
            if v!=h[y+int(bool(b[0][0]&w))]:return paths[a,c]+[w]
            if (t,u) not in paths:
                todo.append((t,u))
                paths[t,u]=paths[a,c]+[w]
    return None
