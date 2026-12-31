"""Actual leading-prefix workloads. Keep the scorer in a different process."""
import sys
import json
import numpy as np
from lab.reservation import execute,fit
from .records import read,archive,FIRST,measure,canonical,digest,require,eligible
from .port import prices,history
from .solve import emit
from .rival import solve
from .propose import proposal
from .exchange import expand

METHODS = ('retain','cache','fresh','incremental','replay')
CAPS = (4,8,16,32)


def simulate(graph,x):
    """Ordinary component validator with no access to the training arrays."""
    kind,jobs = graph['kind'],graph['jobs']
    z = np.zeros((len(x),14),np.int64)
    for r,w in enumerate(x):
        taken = set()
        group = list(range(10))
        for j,role in enumerate(w):
            if role==0:
                continue
            if kind=='single':
                key = jobs[role-1][0]
                z[r,j] = key not in taken
                taken.add(key)
                continue
            a,b = [group[v] for v in jobs[role-1]]
            if (kind=='reserve' and a==b) or (kind=='fill' and a in taken and b in taken):
                continue
            z[r,j] = 1
            if b in taken or a==b:
                taken.add(a)
            group = [a if g==b else g for g in group]
    return z


def joint(x,y,h):
    start,w = proposal(x,y,h,'real')
    chosen,work = expand(x,y,h,w,start['chosen'],'joint')
    graph = emit(chosen['kind'],chosen['jobs'])
    return graph,dict(moves=w['moves'],invalid=w['invalid'],visited=w['fits'],
                      offers=work.get('offers',0),retained=len(work['bank']),
                      origin=w['prefix'],prior=w['prior'])


def confusion(z,y):
    return np.bincount((2*z+np.asarray(y)).ravel(),minlength=4).reshape(2,2)


def serve(x,y,h,method,state):
    history(x,y,len(x))
    checked = 0
    old = json.loads(state) if state else None
    hit = False
    if old and (method=='retain' or old['loss']==0):
        before = old['n']
        graph = old['graph']
        if method=='retain':
            z = execute(graph['raw'],x[before:])
        else:
            z = simulate(graph,x[before:])
        checked = z.size
        hit = old['loss']==0 and np.array_equal(z^y[0][0],y[before:])
    if hit:
        search = {}
    elif method=='incremental':
        model = solve(x,y)
        graph = emit(model['kind'],model['jobs'])
        w = model['work']
        search = dict(moves=w['search']['coordinates'],visited=w['fits'],
                      mutations=w['search']['mutations'],accepted=w['search']['accepted'],
                      retained=w['retained'],origin=digest(canonical([x,y])))
    else:
        graph,search = joint(x,y,h)
    summary = {}
    if method=='incremental':
        if hit:
            bins = np.array(old['bins'])+confusion(z,y[before:])
        else:
            bins = confusion(execute(graph['raw'],x),y)
        head = [int(bins[0,1]>bins[0,0]),int(bins[1,1]>=bins[1,0])]
        loss = int(bins[0,1-y[0][0]]+bins[1,y[0][0]])
        summary['bins'] = bins.tolist()
    else:
        train = execute(graph['raw'],x)
        head = fit(train,y).tolist()
        loss = int(((train^y[0][0])!=y).sum())
    state = (canonical(dict(n=len(x),graph=graph,loss=loss,**summary)) if method!='fresh' else None)
    raw = canonical(dict(graph=graph,head=head))
    return state,dict(program=json.loads(raw),reply=digest(raw),send=len(raw),search=search,
                      loss=loss,hit=hit,checked=checked,stored=len(state or b''))


def event(x,y,h,method,state,times):
    if method!='replay':
        return serve(x,y,h,method,state)
    path = []
    for j in times:
        state,out = serve(x[:j],y[:j],h,'retain',state)
        path.append({k:out[k] for k in ('reply','search','loss','hit','checked','stored','send')})
    return None,dict(out,steps=path,stored=0)


def unit(t,method,cadence):
    times = CAPS if cadence=='stream' else (32,)
    state = None
    records = {}
    cumulative = 0.
    for i,n in enumerate(times):
        x,y = t['x'][:n],t['y'][:n]
        (state,row),cost = measure(event,x,y,t['g']-FIRST,method,state,times[:i+1])
        cumulative += cost['cpu']
        ok = eligible(cost) and cumulative<=5*len(times) and eligible(t['cost'],10)
        records[n] = dict(row,observed=digest(canonical([x,y])),prices=prices(n),
                          cost=cost,cumulative=cumulative,ok=ok)
    return dict(g=t['g'],k=t['k'],method=method,mode=cadence,sha=t['sha'],records=records)


if __name__=='__main__':
    m,c = sys.argv[1:3]
    require(m in METHODS and c in ('stream','once'),'service')
    data = read('tapes-two')
    archive('service-'+m+'-'+c,lambda g,k:unit(data[g,k],m,c))
