"""Replay D01 words and check selected interventions with Boolean relation matrices."""
from collections import Counter
from functools import lru_cache
import json
import numpy as np
if __package__:
    from . import precedence_math as m
else:
    from precedence.review import precedence_math as m

check=m.check
ARCS=np.array(m.ARCS)
I=np.eye(6,dtype=bool)
PROBE=[[i//2 for i in range(24)],list(range(12))+[12+i//2 for i in range(12)]]
OPEN=[[i]*24 for i in (0,1)]


def passage(mode,p,x,masks):
    """Strict reachability. Simulate the requested slot subsets together."""
    x=np.asarray(x)
    slots=np.array(masks)[:,None]
    n,t=x.shape
    ix=np.arange(n)
    state=np.zeros((len(masks),n,6,6),bool)
    out=np.empty((len(masks),n,t),'u1')
    code=ARCS[p]
    for j,ids in enumerate(x.T):
        u,v=code[ids].T
        hit=state[:,ix,v,u]
        out[:,:,j]=hit
        if mode&1:
            state &= ~(hit[:,:,None,None]&I[u][None,:,None,:])
        left=state.transpose(0,1,3,2)[:,ix,u]
        right=state[:,ix,v]
        left &= (((slots>>u)&1)>0)[:,:,None]
        right &= (((slots>>v)&1)>0)[:,:,None]
        left |= I[u]
        right |= I[v]
        if not mode&1:
            left[hit]=False
        state |= left[:,:,:,None]&right[:,:,None,:]
    return out


def predict(spec,x):
    typ,p,*mask=spec
    x=np.asarray(x)
    check(x.ndim==2 and x.dtype.kind=='i' and x.min()>=0 and x.max()<30,'orders')
    if typ in (0,1,8):
        check(not p and not mask,'empty assignment')
        y=np.zeros(x.shape,'u1')
        if typ!=8:
            y[:,typ+1:]=x[:,:-(typ+1)]==x[:,typ+1:]
        return y
    check(type(typ) is int and typ in (2,3,6,7) and sorted(p)==list(range(30)) and
          all(type(i) is int for i in p),'layout')
    check(len(mask)==int(typ>=6) and all(type(t) is int and 0<=t<64 for t in mask),'mask')
    return passage(typ,p,x,mask or [63])[0]


def orientation(z,y):
    return int(2*np.count_nonzero(z!=y)>np.size(y))


def evidence(spec,h,x,g):
    clean=predict(spec,x)^h
    check(np.array_equal(clean,m.simulate(spec,x)^h),'oracle')
    return clean^m.noise(g)[:len(x)]


@lru_cache(maxsize=64)
def operators(mask):
    bit=np.arange(384)//64
    a=np.arange(384)%64
    left=(a>>bit)&1
    right=(a|(1<<bit))
    union=tuple((np.arange(4096)%64|np.arange(4096)//64).tolist())
    enabled=(mask>>bit)&1
    return {tuple(v.tolist()) for v in (left,a&~(1<<bit),
        np.where(enabled,right,1<<bit),left*enabled)} | {union}


@lru_cache(maxsize=12)
def parse(raw):
    obj=json.loads(raw)
    check(len(raw)<=1000000 and m.canonical(obj)==raw.encode() and
          set(obj)=={'initial','nodes','out'},'D01 bytes')
    nodes=obj['nodes']
    initial=obj['initial']
    check(0<len(nodes)<=256 and len(initial)<=32,'node/cell limits')
    ops=[]
    charge=len(nodes)
    tables=set()
    store=set()
    kinds=[]
    for op,*z in nodes:
        typ='i'
        if op=='gather':
            tab=z[1]
            check(1<=len(tab)<=16384 and all(type(a) is int for a in tab),'table')
            tables.add(tuple(tab))
            charge+=len(tab)
            z[1]=np.asarray(tab,np.int64)
        if op in ('read','write'):
            check(0<=z[0]<len(initial),'slot')
            if op=='write':
                check(z[0] not in store,'single write')
                store.add(z[0])
                typ='w'
        if op=='compare':
            typ='b'
        fmt={'input':'','constant':'_','gather':'i_','read':'_','write':'_i',
             'combine':'ii','affine':'i__','compare':'ii','select':'bii'}[op]
        check(len(z)==len(fmt) and all(k=='_' or type(ref) is int and
              0<=ref<len(kinds) and kinds[ref]==k for k,ref in zip(fmt,z)),'operand')
        kinds.append(typ)
        ops.append((op,*z))
    check(charge<=65536 and len(store)==len(initial) and
          0<=obj['out']<len(kinds) and kinds[obj['out']]=='i','bill')
    return initial,ops,obj['out'],charge,tables


def execute(raw,x):
    initial,ops,target,_,_=parse(raw)
    ans=np.empty(x.shape,'u1')
    frame=list(initial)
    for j,u in enumerate(x.T):
        state=frame.copy()
        v=[]
        for instruction in ops:
            op=instruction[0]
            if op=='input': val=u
            elif op=='read': val=frame[instruction[1]]
            elif op=='constant': val=instruction[1]
            elif op=='write':
                state[instruction[1]]=v[instruction[2]]
                val=None
            elif op=='compare': val=v[instruction[1]]==v[instruction[2]]
            elif op=='select': val=np.where(v[instruction[1]],v[instruction[2]],v[instruction[3]])
            elif op=='combine': val=v[instruction[1]]+v[instruction[2]]
            elif op=='affine': val=v[instruction[1]]*instruction[2]+instruction[3]
            else:
                idx=v[instruction[1]]
                check(np.min(idx)>=0 and np.max(idx)<len(instruction[2]),'table read')
                val=instruction[2][idx]
            v.append(val)
        check(np.min(v[target])>=0 and np.max(v[target])<=1,'output')
        ans[:,j]=v[target]
        frame=state
    return ans


class Judge:
    def __init__(self,g,spec,h,stats):
        self.goal=m.future(g)
        self.gold=predict(spec,self.goal)^h
        check(np.array_equal(self.gold,m.simulate(spec,self.goal)^h),'truth')
        self.stats=stats
        self.cache={}
        self.meta={}

    def release(self,z,x):
        raw=z['raw']
        key=m.sha(raw.encode())
        check(z['sha']==key,'hash')
        spec=z['spec']
        meta=[z[k] for k in ('spec','bytes','nodes','cells','charge')]
        if key in self.meta:
            check(self.meta[key]==meta,'same bytes')
        else:
            initial,ops,_,charge,tables=parse(raw)
            check(meta[1:]==[len(raw),len(ops),len(initial),charge],'resources')
            if spec[0] in (0,1,8):
                check(not tables and initial==([30]*(1+spec[0]) if spec[0]!=8 else []),'lag')
            else:
                allowed=operators(spec[2] if len(spec)==3 else 63)
                endpoints=set(zip(*(m.ARCS[i] for i in spec[1])))
                check(tables==allowed|endpoints and initial==[0]*6,'bindings and tables')
            self.meta[key]=meta
            self.stats.update(distinct_graphs=1)
        tag=(key,m.sha(x))
        if tag not in self.cache:
            if x:
                words=np.concatenate((np.pad(x,((0,0),(0,12))),self.goal))
            else:
                words=self.goal
            f=execute(raw,words)
            check(np.array_equal(f,predict(spec,words)),'D01 vs matrix')
            self.cache[tag]=f[:len(x),:24],f[len(x):]
            self.stats.update(executions=1,d01_ticks=words.size)
        return self.cache[tag]

    def grade(self,z,x,y,rec,acquired=True,cost=None):
        paid,f=self.release(z,x)
        h=orientation(paid,y) if x else 0
        yhat=f^h
        hit=yhat==self.gold
        counts=np.bincount((f*2+self.gold).ravel(),minlength=4)
        low=min(counts[:2])+min(counts[2:])
        if cost is None:
            cost=m.combine(z['cost'],rec['fee'])
        ok=bool(acquired and m.eligible(cost))
        m.eligible(rec['execution'])
        expected=dict(artifact=z['sha'],prefix=m.sha([x,y]),head=h,hits=int(hit.sum()),
                      floor=int(low),exact=int(hit.all(1).sum()),tail=int(hit[:,-12:].sum()),
                      mask=np.packbits(hit).tobytes().hex(),q=float(hit.mean()) if ok else 0.,
                      ok=ok,feature=m.sha(f.tobytes()),prediction=m.sha(yhat.tobytes()))
        for k,v in expected.items():
            check(m.canonical(v)==m.canonical(rec[k]),('grade',k))
        self.stats.update(grades=1,misses=int(not ok),refit_cpu=rec['fee']['cpu'],
                          run_cpu=rec['execution']['cpu'])
        self.stats['max_grade_cpu']=max(self.stats['max_grade_cpu'],cost['cpu'])
        self.stats['max_kib']=max(self.stats['max_kib'],cost['kib'])
        return int(hit.sum()) if ok else 0
