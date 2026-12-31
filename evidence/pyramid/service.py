"""Sequential operating cost of the conventional diagnostic on the original Stars tapes."""
import sys
import json
import numpy as np
from .records import archive,canonical,digest,measure,require,eligible,read
from .solve import forecast,emit
from .stars import solve
from .port import prices,model

CAPS = (4,8,16,32)
METHODS = ('fresh','cache','incremental','replay')


def decode(v,carry):
    a = [t-3 for t in v]
    b = np.cumsum(a).tolist() if carry else a
    require(set(b)<=set([-1,0]),'test range')
    return [t==0 for t in b]


def project(prefix,carry):
    """Derive current assignment from comparison flags alone."""
    cursor = 0
    def divide(items,size):
        nonlocal cursor
        parts = []
        for _ in range(2):
            root,*others = items
            flags = prefix[cursor:cursor+len(others)]
            cursor += ((len(others)+3)//4)*4
            seen = [v for v,hit in zip(others,flags) if hit]
            if len(seen)>=size:
                return []
            selected = [root]+seen+others[len(flags):][:size-len(seen)-1]
            require(len(selected)==size,'size')
            parts.append(selected)
            items = [i for i in items if i not in selected]
        return [*parts,items]
    high = divide(list(range(27)),9)
    if not high:
        return model('flat')
    order = [i for block in high for group in divide(block,3) for i in group]
    return model('carry' if carry else 'drop',order)


def update(state,x,y):
    n = len(x)
    sign = y[0][0]==7
    if not state:
        require(n in (4,32),'initial')
        spec,_ = solve(x[:4],y[:4])
        if spec['kind']=='tap':
            return spec,dict(done=spec,n=n),0
        start = 3
        flags = []
        carry = spec['kind']=='carry'
    elif 'done' in state:
        return state['done'],dict(done=state['done'],n=n),0
    else:
        start,flags,carry = state['n'],state['flags'].copy(),state['carry']
    comparisons = 0
    flat = False
    for row in y[start:min(27,n)]:
        flags += decode([7-v if sign else v for v in row],carry)
        comparisons += 4
        if sum(flags[:26])>8:
            flat=True
            break
    graph = model('flat') if flat else project(flags,carry)
    new = dict(done=graph,n=n) if flat or n>=27 else dict(carry=carry,flags=flags,n=n)
    return graph,new,comparisons


def request(state,x,y,method):
    n = len(x)
    hit = False
    work = 0
    if method=='incremental':
        spec,new,work = update(state,x,y)
    else:
        new = {}
        if method=='cache' and state and state['clean']:
            prev = state['graph']['spec']
            offset = state['n']
            v = forecast(prev,x[offset:])
            work = v.size
            hit = bool(np.array_equal(7-v if state['head'] else v,y[offset:]))
        if hit:
            spec = prev
        else:
            spec,info = solve(x,y)
            if info['decision']=='tree':
                work += 4*(info['used']-3)
            elif info['decision']=='flat':
                work += 4*(info['used']-3)
    graph = state['graph'] if hit else emit(spec)
    z = forecast(spec,x)
    a = int(np.count_nonzero(z!=y))
    b = int(np.count_nonzero(7-z!=y))
    head = int(b<a)
    if method=='cache':
        new = dict(graph=graph,head=head,n=n,clean=min(a,b)==0)
    reply = dict(graph=graph,head=head)
    store = canonical(new)
    data = canonical(reply)
    return json.loads(store),dict(reply=reply,sha=digest(data),stored=len(store) if new else 0,
                        sent=len(data),hit=hit,miss=min(a,b),checks=work,orders=n)


def dispatched(state,x,y,m,steps):
    if m!='replay':
        return request(state,x,y,m)
    s = {}
    for n in steps:
        s,q = request(s,x[:n],y[:n],'cache')
    return {},dict(q,stored=0,reexecutions=len(steps))


def serve(t,m,mode):
    steps = CAPS if mode=='stream' else (32,)
    state,log,total = {},{},0.
    for j,n in enumerate(steps):
        x,y = t['x'][:n],t['y'][:n]
        (state,u),cost = measure(dispatched,state,x,y,m,steps[:j+1])
        total += cost['cpu']
        ok = eligible(cost) and eligible(t['cost'],10) and total<=5*len(steps)
        log[n] = dict(u,cost=cost,ok=ok,total=total,prices=prices(n),prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],mode=mode,method=m,records=log)


if __name__=='__main__':
    m,c = sys.argv[1:3]
    require(c in ('stream','once') and m in METHODS,'method')
    d = read('tapes-stars')
    archive('service-'+m+'-'+c,lambda g,k:serve(d[g,k],m,c))
