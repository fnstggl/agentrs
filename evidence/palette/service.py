"""Repeated decisions with a common local solver and serialized state."""
import sys,json
import numpy as np
from .records import read,archive,require,digest,canonical,measure,total,eligible
from . import host,grade,local,balance,fit
from .compile import emit

TIMES=(4,8,16,32)
MODES=('retain','erase','fresh','cache','incremental','final','early')


def prepare():
    return [int.from_bytes(row,'little') for row in
            np.packbits(local.TABLE.T,axis=1,bitorder='little')]


def allowed(value):
    b=value.to_bytes(168,'little')
    return np.flatnonzero(np.unpackbits(np.frombuffer(b,np.uint8),bitorder='little'))


def packed(x,y,state,table,method):
    all_rows=(1<<1344)-1
    mask=state.get('mask',255)
    choices=state.get('choices',{'1':[all_rows]*24,'2':[all_rows]*24})
    start=state.get('n',0)
    keys,old,current=local.events(x[start:])
    targets=np.asarray(y[start:]).ravel()^y[0][0]
    for k,v,w,r in zip(keys.tolist(),old.tolist(),current.tolist(),targets.tolist()):
        mask&=w if r else ~w
        for m,values in list(choices.items()):
            if k==24:
                if w&1!=r:
                    choices.pop(m)
            else:
                col=table[v if m=='1' else w]
                values[k]&=col if r else ~col
                if not values[k]:
                    choices.pop(m)
    detail=dict(start=start,visits=len(keys))
    if mask:
        spec=[0,[(mask&-mask).bit_length()-1]]
    else:
        feasible={}
        for m,values in list(choices.items()):
            survivors,_=balance.filter_roles([allowed(u) for u in values])
            if survivors is not None:
                feasible[int(m)]=survivors
            if method=='retain':
                if survivors is None:
                    choices.pop(m)
                else:
                    choices[m]=[sum(1<<i for i in s.tolist()) for s in survivors]
        mode=local.timing(feasible)
        spec=[mode,local.RULE[balance.medoid(feasible[mode])].tolist()]
    keep=dict(n=len(x),choices=choices,mask=mask) if method in ('retain','incremental') else {}
    return emit(spec),keep,detail


def cached(x,y,state):
    prev=state.get('issue')
    simple=prev and not prev['spec'][0]
    if simple:
        i=prev['spec'][1][0]
        start=state['n']
        if np.array_equal((np.asarray(x[start:])[:,:,1]>>i)&1,np.asarray(y[start:])^y[0][0]):
            return prev,dict(n=len(x),issue=prev),dict(cached=True,new=len(x)-start)
    spec,work=fit.infer(x,y,'hall')
    cached=prev is not None and prev['spec']==spec
    issue=prev if cached else emit(spec)
    return issue,dict(n=len(x),issue=issue),dict(cached=cached,work=work)


def decide(x,y,raw,table,method):
    mem=json.loads(raw)
    output={}
    if method=='early':
        spec=local.single(local.unpack(x,y))[0] if x else [0,[0]]
        issue,detail=emit(spec),{}
    elif method=='fresh':
        spec,detail=fit.infer(x,y,'hall')
        issue=emit(spec)
    elif method=='cache':
        issue,output,detail=cached(x,y,mem)
    else:
        issue,output,detail=packed(x,y,mem,table,method)
    return issue,canonical(output),detail


def unit(t):
    methods={}
    loads={}
    for m in MODES:
        state=b'{}'
        calls={}
        charge=[]
        table=None
        if m in ('retain','incremental','erase','final'):
            table,loads[m]=measure(prepare)
            charge.append(loads[m])
        for n in ((32,) if m=='final' else ((0,1,2) if m=='early' else TIMES)):
            x,y=t['x'][:n],t['y'][:n]
            (z,data,detail),cost=measure(decide,x,y,state,table,m)
            charge.append(cost)
            calls[n]=dict(z,prefix=digest(canonical([x,y])),detail=detail,build=cost,
                          cost=total(*charge),pre=digest(state),post=digest(data),storage=len(data))
            state=data
        methods[m]=calls
    for m,calls in methods.items():
        if m!='early':
            for n,z in calls.items():
                require(z['raw']==methods['fresh'][n]['raw'],('customer',m,n))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],load=loads,methods=methods)


def evaluate(t,z):
    require(t['sha']==z['sha'],'tape')
    g,k=t['g'],t['k']
    goal=host.goals(g)
    actual=host.response(*host.device(g,k),goal)
    arms={}
    for m,calls in z['methods'].items():
        fees=[]
        scores={}
        for n in sorted(map(int,calls)):
            a=calls[str(n)]
            out=grade.grade_one(t,a,n,goal,actual)
            fees.append(out['fee'])
            cost=total(a['cost'],*fees)
            out.update(cumulative=cost,moves=18*n)
            if not eligible(cost):
                out.update(ok=False,q=0.)
            scores[n]=out
        arms[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-active')
    if sys.argv[1]=='fit':
        archive('service',lambda g,k:unit(t[g,k]))
    elif sys.argv[1]=='grade':
        z=read('service')
        archive('grade-service',lambda g,k:evaluate(t[g,k],z[g,k]))
    else:
        raise ValueError('action')
