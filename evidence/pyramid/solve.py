"""Fit one D01 graph per arm on the paid prefix. No access to targets."""
from functools import lru_cache
import ctypes as ct
import sys
import numpy as np
from lab.averaging import build
from .port import history,prices,model
from .records import archive,read,measure,require,canonical,digest,CACHE


@lru_cache(1)
def native():
    solve = ct.CDLL(str(CACHE/'permutation.so')).permute
    solve.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
    solve.restype = ct.c_int
    return solve


def forecast(spec,x):
    a = np.asarray(x,dtype=np.int32)
    kind = spec['kind']
    if kind=='flat':
        return a.sum(2)//27
    if kind=='tap':
        return (a[:,:,1:].sum(2)+a[:,:,spec['tap']])//27
    a = a[:,:,spec['order']]
    if kind=='carry':
        a = a.cumsum(1)
    for _ in range(3):
        a = a.reshape(*a.shape[:2],-1,3).sum(3)//3
    z = a[:,:,0]
    return np.diff(z,axis=1,prepend=0) if kind=='carry' else z


def fix(x,y):
    require(y[0][0] in (0,7),'orientation')
    a = np.ascontiguousarray(x,np.int32)
    z = np.ascontiguousarray(y,np.int32)
    require(a.shape==(len(x),4,27) and z.shape==(len(x),4),'shape')
    return a,z if y[0][0]==0 else 7-z


def basic(a,z):
    total = a.sum(2)
    scores = {0:int(np.count_nonzero(total//27!=z))}
    for j in range(1,27):
        scores[j]=int(np.count_nonzero((total-a[:,:,0]+a[:,:,j])//27!=z))
    t = min(range(1,27),key=scores.get)
    options = [(scores[0],model('flat')),(scores[t],model('tap',tap=t))]
    for kind in ('drop','carry'):
        spec = model(kind,list(range(27)))
        options.append((int(np.count_nonzero(forecast(spec,a)!=z)),spec))
    return options,list(scores.values())


def pooled(x,y,starts):
    a,z = fix(x,y)
    options,losses = basic(a,z)
    work = dict(flat_tap=losses,natural=[v[0] for v in options[-2:]],starts=starts)
    if starts:
        output = np.zeros((2,32),np.int32)
        status = native()(z.size,a.ctypes.data,z.ctypes.data,starts,output.ctypes.data)
        require(status==0,'native fit')
        for kind,row in zip(('drop','carry'),output.tolist()):
            spec = model(kind,row[:27])
            loss,calls,trials,noop,changed = row[27:]
            require(trials==starts*851 and calls==starts+trials-noop and 0<=changed<=trials-noop,
                    'permutation bill')
            require(loss==int(np.count_nonzero(forecast(spec,a)!=z)),'stale search score')
            work[kind] = dict(loss=loss,calls=calls,trials=trials,noop=noop,accepted=changed,
                              frames=z.size*calls,order=spec['order'])
            options.append((loss,spec))
    i = min(range(len(options)),key=lambda j:options[j][0])
    return options[i][1],dict(work,index=i,errors=options[i][0])


def selection(x,y,method):
    if method=='rival':
        from .rival import solve
        out = solve(x,y)
        fee = out.pop('work')
        return model(**out),fee
    if method=='stars':
        from .stars import solve
        return solve(x,y)
    if method=='tap':
        options,losses = basic(*fix(x,y))
        return options[1][1],dict(flat_tap=losses)
    return pooled(x,y,{'library':0,'ordinary':20,'wide':80}[method])


def emit(spec):
    vm = build(**spec)
    raw = vm.dump()
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),cells=len(vm.initial),nodes=len(vm.ops),
                units=len(vm.ops)+sum(len(t[2]) for t in vm.ops if t[0]=='gather'))


def fit(t,b,stage):
    x,y=t['x'],t['y']
    history(x,y,32)
    require(t['sha']==digest(canonical([x,y])) and
            t['prices']=={str(n):prices(n) for n in (16,32)},'observations')
    arms = {}
    if stage=='base':
        from .host import world
        for m,spec in [('oracle',world(t['g'],t['k'])[0]),('flat',model('flat')),
                       ('ordered-drop',model('drop',list(range(27)))),
                       ('ordered-carry',model('carry',list(range(27))))]:
            a,c = measure(emit,spec)
            arms[m] = dict(a,cost=c)
    elif stage in ('simple','deeper'):
        methods = ['ordinary','wide'] if stage=='deeper' else ['tap','library']
        if stage=='simple' and b in ('stars','rival'):
            methods.append(b)
        for m in methods:
            for n,tag in [(16,''),(32,'-cold')]:
                (spec,work),c = measure(selection,x[:n],y[:n],m)
                a,e = measure(emit,spec)
                cost = dict(cpu=c['cpu']+e['cpu'],wall=c['wall']+e['wall'],kib=max(c['kib'],e['kib']))
                arms[m+tag] = dict(a,work=work,fit=c,emission=e,cost=cost,
                                 prefix=digest(canonical([x[:n],y[:n]])))
    else:
        raise ValueError(stage)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def audit(t,b,stage,first):
    repeat,c = measure(fit,t,b,stage)
    refs = {}
    for m,a in first['arms'].items():
        test = repeat['arms'][m]
        for k in set(a)-{'cost','fit','emission'}:
            require(canonical(a[k])==canonical(test[k]),'unreproduced '+m+' '+k)
        refs[m] = test['sha']
    return dict(g=t['g'],k=t['k'],sha=t['sha'],actions=0,ref=refs,cost=c)


if __name__=='__main__':
    stage,b = sys.argv[1:3]
    d = read('tapes-'+b)
    if stage.startswith('again-'):
        first = read(stage[6:]+'-'+b)
        archive(stage+'-'+b,lambda g,k:audit(d[g,k],b,stage[6:],first[g,k]))
    else:
        archive(stage+'-'+b,lambda g,k:fit(d[g,k],b,stage))
