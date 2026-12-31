"""Ordinary online caching controls for a lossless geometric calibration."""
import sys
import struct
import numpy as np
from . import pair
from .records import read,archive,require,digest,canonical,total,measure,eligible
from .compile import emit

TIMES=(4,8,16,32)
METHODS=('fresh','direct','cache','increment','early','final')


def direct(m):
    # Reconstruct absolute positions by counting each of the four keys.
    ports=np.array([[7,1,*v] for v in pair.ALL])
    word=np.array(['XYAB'.index(c) for c in pair.SCRIPT[m]])
    counts=np.eye(4,dtype=np.int32)[word].cumsum(0)
    site=7*((ports//7@counts.T)%7)+(ports%7@counts.T)%7
    times=np.zeros((len(site),49),np.uint8)
    times[:,0]=1
    rows=np.arange(len(site))
    z=np.zeros(len(site),np.uint32)
    for col in site.T:
        visits=times[rows,col]
        z=z*2+(visits>0 if m==2 else visits&1)
        times[rows,col]+=1
    return z


def decide(x,y,state,method):
    n=len(x)
    if method=='early':
        return emit([0,[]]),b'',{}
    if method in ('fresh','final'):
        spec,log=pair.solve(x,y)
        return emit(spec),b'',log
    m,h,key=pair.parse(x,y)
    if m<2:
        return emit([m,[]]),b'',dict(control=m)
    p=[0]*48
    p[0],p[key]=7,1
    offset=0
    pack=b''
    if method=='direct':
        codes=direct(m)
    elif method in ('increment','cache'):
        if state:
            codes=np.frombuffer(state,dtype='<u4',count=2070)
            pack=state[:8280]
            if method=='increment':
                (offset,*p)=struct.unpack('49B',state[8280:])
        else:
            codes=np.array(list(pair.signatures(m)),dtype='<u4')
            pack=codes.tobytes()
    else:
        raise ValueError('arm')
    blocks=pair.blocks(key)
    count=min(23,n-3)
    for j in range(offset,count):
        a,b=blocks[j]
        require(x[j+3]==pair.word(m,key,a,b),'block')
        code=0
        for v in y[j+3]:
            code=2*code+(v^h)
        i,=np.flatnonzero(codes==code)
        p[a],p[b]=pair.ALL[i]
    if method=='increment':
        pack+=struct.pack('49B',count,*p)
    unused=iter(sorted(set(range(1,49))-set(p)))
    a=[m,[v or next(unused) for v in p]]
    return emit(a),pack,dict(before=offset,decoded=count-offset,known=2+2*count,partial=p,
                              candidates=0 if state else 2070)


def unit(t):
    methods={}
    for m in METHODS:
        state=b''
        fees=[]
        calls={}
        for n in ((0,1,2) if m=='early' else (32,) if m=='final' else TIMES):
            x,y=t['x'][:n],t['y'][:n]
            (z,data,log),fee=measure(decide,x,y,state,m)
            fees.append(fee)
            calls[n]=dict(z,prefix=digest(canonical([x,y])),work=log,build=fee,cost=total(*fees),
                          pre=digest(state),post=digest(data),storage=len(data))
            state=data
        methods[m]=calls
    for n in TIMES:
        require(len({v[n]['raw'] for v in methods.values() if n in v})==1,'service parity')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=methods)


def grade_unit(t,z):
    from . import host,grade
    g,k=t['g'],t['k']
    require(z['sha']==t['sha'],'orders')
    goal=host.goals(g)
    gold=host.flags(*host.device(g,k),goal)
    result={}
    for m,calls in z['methods'].items():
        fees=[]
        scores={}
        for n in sorted(map(int,calls)):
            a=calls[str(n)]
            v=grade.grade_one(t,a,n,goal,gold)
            fees.append(v['fee'])
            cost=total(a['cost'],*fees)
            if not eligible(cost):
                v.update(q=0.,ok=False)
            scores[n]=dict(v,cumulative=cost,moves=sum(len(r)+2 for r in t['x'][:n]))
        result[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=result)


if __name__=='__main__':
    tapes=read('buy-one')
    if sys.argv[1]=='fit':
        archive('service',lambda g,k:unit(tapes[g,k]))
    elif sys.argv[1]=='grade':
        data=read('service')
        archive('grade-service',lambda g,k:grade_unit(tapes[g,k],data[g,k]))
    else:
        raise ValueError('method')
