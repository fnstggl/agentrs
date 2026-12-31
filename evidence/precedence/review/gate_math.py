"""Endpoint gating using independent row-bit operations and legal separating scripts."""
from itertools import permutations
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import precedence_read as r
else:
    import precedence_read as r
m=r.m
check=m.check


def sweep(spec,words,masks=None):
    """All subset variants of one supplied full order, shape [variants,orders,width]."""
    mode,layout=spec
    d={20:5,30:6}[len(layout)]
    check(mode in (2,3) and sorted(layout)==list(range(d*(d-1))),'layout')
    variants=np.arange(1<<d,dtype='u1') if masks is None else np.asarray(masks,dtype='u1')
    n,t=words.shape
    rows=np.arange(n)
    bits=m.BITS[:d]
    reach=np.broadcast_to(bits,(len(variants),n,d)).copy()
    hit=np.empty((len(variants),n,t),dtype='u1')
    edge=np.array(list(permutations(range(d),2)))[layout]
    for j,key in enumerate(words.T):
        a,b=edge[key].T
        left=bits[a]
        right=bits[b]
        bad=reach[:,rows,b]&left!=0
        hit[:,:,j]=bad
        if mode==3:
            reach&=~(bad*left)[:,:,None]
            reach|=bits
        carry=(variants[:,None]&left)!=0
        allowed=(variants[:,None]&right)!=0
        before=(reach&left[:,None])!=0
        before&=carry[:,:,None]
        before[:,rows,a]=True
        if mode==2:
            before[bad]=False
        after=np.where(allowed,reach[:,rows,b],right)
        reach|=before*after[:,:,None]
    return hit


def design(spec,bank,y):
    """99 signal products per subset, plus public errors in orientation of the openings."""
    k=bank.shape[0]
    d=k.bit_length()-1
    bit=1<<np.arange(d)
    included=(np.arange(k)[:,None]&bit>0).astype(int)
    frac=included.sum(1)/d
    support=bank^np.asarray(y,dtype='u1')^int(np.count_nonzero(y[:2])>len(y[0]))
    average=lambda v:v.sum((1,2))/(v.shape[1]*v.shape[2])
    error=average(support)
    gain=error[0]-error
    ones=average(bank)
    removed=average(bank^bank[-1])
    departure=average(bank^bank[0])
    tail=average(support[:,:,-6:])
    add=included@gain[bit]
    leave=included@(gain[-1]-gain[k-1-bit])
    # Match the archived subtraction order after checking the equivalent gain form.
    deletion=included@(error[k-1-bit]-error[-1])
    check(np.max(np.abs(leave-deletion))<1.e-12,'deletion')
    rows=np.column_stack((frac,frac*frac,gain,departure,removed-removed[0],ones-ones[0],
                          add,deletion,gain-add,gain-deletion,tail[0]-tail))
    columns=[1,spec[0]==3,len(y)==32,error[0],error[-1],gain[-1],
             ones[0],ones[-1],departure[-1]]
    return np.multiply.outer(rows,columns).reshape((k,99)),error


def simple(spec):
    return len(spec)==2 and spec[0]!=8


def simulate(spec,words):
    x=np.asarray(words)
    if spec==[8,[]]:
        return np.zeros_like(x,dtype='u1')
    if simple(spec):
        return m.simulate(spec,x)
    mode,p,mask=spec
    check(type(mode) is int and mode in (6,7) and type(mask) is int and 0<=mask<64,'gates')
    m.valid([mode-4,p])
    return sweep([mode-4,p],x,[mask])[0]


def transformed(spec):
    """A simultaneous +1 relabeling of bindings and their selected intermediate roles."""
    if spec[0] in (0,1,8):
        return spec
    mapping=[m.INDEX[(a+1)%6,(b+1)%6] for a,b in m.ARCS]
    out=[spec[0],[mapping[i] for i in spec[1]]]
    if len(spec)==3:
        out.append(((spec[2]<<1)&63)|(spec[2]>>5))
    return out


def separator(truth,model):
    """Shortest separation for a full editor against one gated layout or a constant."""
    if model==[8,[]]:
        if truth[0]<2:
            return [0]*(2+truth[0])
        return [0,truth[1].index(m.TRANSPOSE[truth[1][0]])]
    if simple(model):
        return m.separator(truth,model)
    plain=[model[0]-4,model[1]]
    sep=m.separator(truth,plain)
    if model[2]==63 or (sep and len(sep)<3) or truth[0]!=plain[0]:
        return sep
    distinct=m.triangles(truth[1])-m.triangles(plain[1])
    if distinct:
        return list(min(distinct))
    # Inverse and triangle sets coincide. Order one of the target cycles
    # to require a transfer via a specific disabled intermediate.
    retired=next(i for i in range(6) if not model[2]>>i&1)
    a,b=(retired+1)%6,(retired+2)%6
    return [model[1].index(m.INDEX[i,j]) for i,j in ((a,retired),(retired,b),(b,a))]


def proof(truth,spec):
    sep=separator(truth,spec)
    if sep:
        w=[sep+[0]*(24-len(sep))]
        diff=np.flatnonzero(simulate(truth,w)!=simulate(spec,w))
        check(len(diff) and diff[0]==len(sep)-1,'short separating history')
    return sep


def fees(issue):
    spec=issue['spec']
    if simple(spec):
        return r.fees(issue)
    vm=Program.load(issue['raw'])
    check(vm.dump()==issue['raw'] and m.sha(issue['raw'].encode())==issue['sha'],'D01 bytes')
    tables=[op[2] for op in vm.ops if op[0]=='gather']
    ops=len(vm.ops)
    bill=ops+sum(map(len,tables))+sum(z[4] for z in vm.ops if z[0]=='repeat')
    check((len(vm.initial),ops,len(issue['raw'].encode()),bill)==
          (issue['cells'],issue['nodes'],issue['bytes'],issue['charge']),'graph costs')
    if spec==[8,[]]:
        check(not vm.initial and not tables,'constant')
    else:
        _,p,mask=spec
        left=tuple(v if (mask>>(j//64))&1 else 0 for j,v in enumerate(r.FLAG))
        right=tuple(v if (mask>>(j//64))&1 else 1<<(j//64) for j,v in enumerate(r.MARK))
        valid={r.FLAG,r.CLEAR,r.UNION,left,right,*zip(*(m.ARCS[i] for i in p))}
        check(vm.initial==(0,)*6 and set(tables)==valid,'slot tables')
    return vm


def replay(issue,x,goals,stats):
    spec=issue['spec']
    if simple(spec):
        return r.replay(issue,x,goals,stats)
    vm=fees(issue)
    ref=[spec[0]-4,spec[1]] if len(spec)==3 else [0,[]]
    scripts=np.concatenate([np.pad(x,((0,0),(0,12))),r.fixtures(ref),goals])
    forecast=simulate(spec,scripts)
    actual=batch(vm,scripts)
    check(np.array_equal(forecast,actual),'gated execution')
    for i in (0,len(x),len(scripts)-1):
        check(vm.run(scripts[i].tolist())==forecast[i].tolist(),'scalar replay')
    stats.update(vm_replays=1,tokens=scripts.size,scalar=3)
    return forecast[:len(x),:24],forecast[-len(goals):]
