"""Unchanged trajectory-by-trajectory baseline from c34db37."""
from random import Random
from .spool import replace
def solve(root,seq,bill,seed,cap=160,quota=14,max_size=5):
    """Depth-first unification. Each node binds a single wire. As soon as
    two observations need distinct values at the same constant, split them
    by routing to a previously unseen memory element or reuse another one.
    """
    rng=Random(seed)
    todo=[root]
    ans=[]
    local=0
    while todo and local<cap and len(ans)<quota:
        m=todo.pop()
        local+=1
        pending={}
        bad=False
        for w,y in seq:
            s=0
            for a in w:
                t=m[s][a]
                if t is None:
                    pending.setdefault((s,a),[]).append(y)
                    break
                if t<0:
                    bad= -1-t!=y
                    break
                s=t
            else:bad=y!=0
            if bad:break
        if bad:
            bill['conflicts']+=1
            continue
        if not pending:
            ans.append(m)
            continue
        i,a=max(pending,key=lambda k: (len(set(pending[k])),len(pending[k]),rng.random()))
        obs=set(pending[i,a])
        opts=list(range(min(max_size,len(m)+1)))
        rng.shuffle(opts)
        if len(m) in opts and rng.random()<.8:
            opts.remove(len(m))
            opts.append(len(m))
        if len(obs)==1:opts.insert(0,-1-next(iter(obs)))
        todo.extend(replace(m,i,a,t) for t in reversed(opts))
    bill.update(expanded=local,frontier=len(todo),partial=len(ans))
    return ans


