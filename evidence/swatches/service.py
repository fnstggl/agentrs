"""Measure reusable completed levels and ordinary memoization on the same orders."""
import json
import sys
from .records import measure,digest,canonical,total,require,eligible,read,archive
from .review import rival
from . import fit,grade,host
from .compile import emit

METHODS=('fresh','cache','increment','final','early')
TIMES=(4,8,16,24,32)


class Continue(rival.Buyer):
    def __init__(self,x,y,packet,store):
        self.start=json.loads(packet)
        self.write=store
        self.packet=packet
        self.previous=self.start.get('n',0)
        def ask(w):
            j=len(self.x)
            if j==len(x):
                raise rival.StopPrefix()
            require(w==x[j],'changed query')
            return y[j].copy()
        super().__init__(ask)
        if self.start:
            s=self.start
            self.x=x[:self.previous]
            self.y=y[:self.previous]
            require(s['seal']==digest(canonical([self.x,self.y])),'prefix changed')
            self.sign,self.mode,self.hidden=s['sign'],s['mode'],s['hidden']
            self.parity=s['parity']
            self.known=dict(s['known'])
            self.states=dict(s['states'])

    def find(self):
        if not self.start:
            return super().find()
        for d in range(self.start['depth'],7):
            for i,(cost,items) in enumerate(rival.layouts(self.states,short_first=d==1)):
                self.containment(d,i,cost,items)
        self.finish()

    def containment(self,depth,index,length,tasks):
        if self.write and index==0 and depth in (1,4):
            self.packet=canonical(dict(depth=depth,n=len(self.x),seal=digest(canonical([self.x,self.y])),
                  sign=self.sign,mode=self.mode,hidden=self.hidden,parity=self.parity,
                  known=list(self.known.items()),states=list(self.states.items())))
        return super().containment(depth,index,length,tasks)


def decide(x,y,packet,m):
    if m in ('fresh','final'):
        rival.next_edge.cache_clear()
    if m=='early':
        return emit([0,[]]),b'{}',{}
    if len(x)<16:
        spec,log=fit.infer(x,y,'lags')
        return emit(spec),b'{}',log
    b=Continue(x,y,packet,m=='increment')
    spec,log=b.result()
    while len(b.x)<len(x):
        b.buy([(13*len(b.x)+7*i)%64 for i in range(32)],'control')
    info=rival.next_edge.cache_info()
    return emit(spec),b.packet,dict(log,first=1+b.previous,charged=dict(b.work),memo=list(info))


def unit(t,ref):
    methods={}
    for m in METHODS:
        rival.next_edge.cache_clear()
        state=b'{}'
        costs=[]
        calls={}
        for n in ((32,) if m=='final' else (0,1,2) if m=='early' else TIMES):
            x,y=t['x'][:n],t['y'][:n]
            (v,data,w),fee=measure(decide,x,y,state,m)
            costs.append(fee)
            calls[n]=dict(v,work=w,pre=digest(state),post=digest(data),state=json.loads(data),
                 storage=len(data),build=fee,cost=total(*costs),prefix=digest(canonical([x,y])))
            state=data
        methods[m]=calls
    for n in TIMES:
        require(len({v[n]['raw'] for v in methods.values() if n in v})==1,'decision parity')
        if n in (16,32):
            a=ref['arms']['challenge'+('-cold' if n==32 else '')]
            require(a['raw']==methods['fresh'][n]['raw'],'calibration parity')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=methods)


def grade_unit(t,z):
    g,k=t['g'],t['k']
    require(z['sha']==t['sha'],'link')
    goal=host.goals(g)
    gold=host.flags(*host.device(g,k),goal)
    out={}
    for m,calls in z['methods'].items():
        fees=[]
        scores={}
        for n in sorted(map(int,calls)):
            v=grade.grade_one(t,calls[str(n)],n,goal,gold)
            fees.append(v['fee'])
            c=total(calls[str(n)]['cost'],*fees)
            if not eligible(c):
                v.update(ok=False,q=0.)
            scores[n]=dict(v,cumulative=c,moves=34*n)
        out[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=out)


if __name__=='__main__':
    t=read('buy-active')
    if sys.argv[1]=='fit':
        ref=read('fit-active')
        archive('service',lambda g,k:unit(t[g,k],ref[g,k]))
    elif sys.argv[1]=='grade':
        data=read('service')
        archive('grade-service',lambda g,k:grade_unit(t[g,k],data[g,k]))
    else:
        raise ValueError('action')
