"""Independent public arithmetic and D01 checks on constructed schedules."""
from collections import Counter
from itertools import combinations,product
from math import erfc,sqrt
from random import Random
import json
import numpy as np

from allot import host
from lab import allot as machine
from aliases.review.reference import Machine,check,sha

LAWS=('Aligned','Reverse','Binding','Queue','Flexible')
GEN=3140700
BINARY=[[1]+[0]*7,[1]+[0]*7]
OPEN=[[[],[]],[[0],[0]]]


def generated(seed,k):
    gen=Random(seed)
    v=[[gen.randrange(129)-64 for _ in range(8)] for _ in range(2)]
    binding=[[int(i==j) for i in range(8)] for j in (gen.randrange(7)+1,gen.randrange(7)+1)]
    offset,scale=6+gen.random()*4,2+gen.random()
    sign=(-1)**gen.getrandbits(1)
    return dict(k=k,v=v if k in LAWS[3:] else binding if k=='Binding' else BINARY,
                offset=offset,scale=scale,sign=1 if k=='Aligned' else -1 if k=='Reverse' else sign)


def goals(seed):
    g=Random(seed+800000)
    rows=[]
    for j in range(128):
        a,b=g.randrange(2)+7,g.randrange(6)+7
        rows.append([[g.randrange(256) for _ in range(m)] for m in (a,b)])
    return rows


def code(pair):
    return pair[0]+[v+256 for v in pair[1]]+[512]


def project(v,x):
    return -sum(v)+2*sum(v[i] for i in range(8) if x>>i&1)


def eligibility(v):
    scores=np.array([[project(w,x) for x in range(256)] for w in v])
    return scores[0,:,None]<=scores[1,None,:]


def count(k,item,table):
    first,second=item
    if k in LAWS[:3]:
        return sum(int(table[x,z]) for x,z in zip(first,second))
    # Reachable sets of exactly those request positions assigned so far.
    seen={0}
    for slot in second:
        eligible=sum(1<<j for j,v in enumerate(first) if table[v,slot])
        extra=set()
        for mask in seen:
            start=mask.bit_length()
            ends=eligible&~((1<<start)-1)
            if k=='Queue':
                ends&=1<<start
            while ends:
                choice=ends&-ends
                ends^=choice
                extra.add(mask|choice)
        seen.update(extra)
    return max(mask.bit_count() for mask in seen)


def vm_outputs(vm,items):
    state=np.tile(vm.initial,(len(items),1))
    lines=[code(item) for item in items]
    for col in range(max(map(len,lines))):
        z=np.array([a[col] if col<len(a) else 512 for a in lines])
        state,output,_=vm.tick(state,z)
    return output.tolist()


def check_program(k,v,items):
    raw=machine.build(k,v).dump()
    vm=Machine(raw.encode())
    check(len(vm.initial)==(17 if k=='Flexible' else 10 if k=='Queue' else 11),'cells')
    check(vm.initial[:9]==[0]+[-513]*8,'sentinel')
    pos=eligibility(v)
    for z,weights in enumerate(v):
        truth=[project(weights,t) for t in range(256)]
        check(truth==[host.project(weights,t) for t in range(256)],'projection')
    # Request insertion at all eight positions, all bytes.
    tokens=np.tile(np.arange(256),8)
    rows=np.repeat(np.arange(8),256)
    prior=np.tile(vm.initial,(len(tokens),1))
    prior[:,0]=rows
    desired=prior.copy()
    desired[:,0]+=1
    desired[np.arange(len(tokens)),1+rows]=[-project(v[0],int(t)) for t in tokens]
    stored,_,_=vm.tick(prior,tokens)
    check(np.array_equal(stored,desired),'slot registers')
    # Sweep all slot values against one request at a time using the actual stored score.
    data=np.tile(vm.initial,(256*256,1))
    data[:,0]=1
    data[:,1]=np.repeat(stored[:256,1],256)
    state,_,_=vm.tick(data,256+np.tile(np.arange(256),256))
    check(np.array_equal(state[:,9].reshape(256,256),pos),'all pair comparisons')
    check(np.array_equal(state[:,:9],data[:,:9]),'slot changed request latch')
    end,observed,_=vm.tick(state,np.full(len(state),512))
    check(np.array_equal(end,state) and np.array_equal(observed,pos.ravel()),'terminal')
    wanted=[count(k,item,pos) for item in items]
    check(wanted==[host.matches(dict(k=k,v=v),item) for item in items],'host')
    check(wanted==vm_outputs(vm,items),'typed D01')
    check(wanted==machine.execute(raw,items).tolist(),'batch')
    check(all(code(item)==machine.tokens(item) for item in items),'codec')
    return wanted,vm.cost,sha(raw.encode())


def abstract(k):
    p=machine.build(k,[[1]+[0]*7,[0]*8])
    vm=Machine(p.dump().encode())
    if k=='Flexible':
        rows=np.cumsum((np.arange(256)[:,None]>>np.arange(8))&1,axis=1)
    elif k=='Queue':
        rows=np.arange(9)[:,None]
    else:
        rows=np.array([[hits,index] for index in range(13) for hits in range(min(index,8)+1)])
    saved=np.repeat(rows,256,axis=0)
    ok=np.tile((np.arange(256)[:,None]>>np.arange(8))&1,(len(rows),1))
    state=np.tile(vm.initial,(len(ok),1))
    state[:,0]=8
    state[:,1:9]=2*ok-1
    state[:,9:]=saved
    changed,_,_=vm.tick(state,np.full(len(state),256))
    check(np.array_equal(changed[:,:9],state[:,:9]),'stable requests')
    if k=='Flexible':
        prev=np.column_stack((np.zeros(len(ok),int),saved[:,:-1]))
        # Either ignore the slot or give it to any compatible endpoint.
        best=np.maximum.accumulate(ok*(prev+1),axis=1)
        expected=np.maximum(best,saved)
    else:
        expected=saved.copy()
        at=saved[:,-1]
        expected[:,0]+=np.where(at<8,ok[np.arange(len(ok)),np.minimum(at,7)],0)
        if k!='Queue':
            expected[:,1]+=1
    check(np.array_equal(changed[:,9:],expected),'abstract transition')
    return len(ok)


def head(x,y):
    a=np.column_stack([np.ones(len(x)),x])
    b=2.5 if y[0]>=0 else -2.5
    return np.linalg.solve(a.T@a+np.diag([0,.1]),a.T@y+[0,.1*b])


def service_fixture(seed,k):
    spec=generated(seed,k)
    check(spec==host.site(seed,k) and host.goals(seed)==goals(seed),'generator')
    rng=Random(820069)
    paid=OPEN+[[[0]*6,[0]*6],[[255]*6,[255]*6]]
    for _ in range(28):
        paid.append([[rng.randrange(256) for _ in range(rng.randrange(7))] for i in (0,1)])
    items=paid+goals(seed)
    counts,cost,h=check_program(k,spec['v'],items)
    A=spec['sign']*spec['offset']
    B=spec['sign']*spec['scale']
    clean=[A+B*j for j in counts]
    check(clean==[host.clean(spec,t) for t in items],'clean')
    noise=Random(seed+200000)
    expected=[u+noise.gauss(0,.18) for u in clean[:32]]
    ask=host.service(seed,k)
    check(expected==[ask(item) for item in paid],'noisy service')
    try:
        ask([[],[]])
    except ValueError:
        pass
    else:
        raise ValueError('quota')
    bill=dict(requests=sum(len(w[0]) for w in paid),slots=sum(len(w[1]) for w in paid),
              resets=32,readings=32,actions=sum(len(code(w)) for w in paid))
    check(host.costs(paid)==bill,'charges')
    grading=[]
    for cap in (16,32):
        beta=head(counts[:cap],expected[:cap])
        check(np.max(np.abs(beta-machine.refit(counts[:cap],expected[:cap])))<1.e-12,'ridge')
        err=np.abs(beta[0]+beta[1]*np.asarray(counts[32:])-clean[32:])
        wrong=np.abs(beta[0]-beta[1]*np.asarray(counts[32:])-clean[32:])
        grading.append([int((err<=.9).sum()),int((wrong<=.9).sum()),round(float(err.max()),9)])
    return dict(g=seed,k=k,bytes=h,bill=bill,cost=cost,grade=grading,
                counts=sha(counts),readings=sha(expected))


def controls():
    q,flex=LAWS[-2:]
    # Two equiprobable one-axis sites crossed with the two timing laws.
    tests=[[[2]*6,[0]*6],[[1,1,2,2,1,1],[0]*6],[[3]+[0]*5,[0]*6],
           [[3]+[0]*7,[0]*7],[[0]*8,[0]*8]]
    table={}
    for h in (0,1):
        weights=[[int(j==h) for j in range(8)]]*2
        for k in (q,flex):
            a,_,_=check_program(k,weights,tests)
            check(a==[6*(1-h),2*(h+(k==flex)),5*(k==flex),7*(k==flex),8],'paired test')
            table[str(h)+'_'+k]=a
    # Collision under the supplied low-bit count. Same multiset and hidden law.
    pairs=[[[1,0],[0,0]],[[0,1],[0,0]],[[1,1],[0,0]]]
    base=eligibility(BINARY)
    collisions={k:[count(k,w,base) for w in pairs] for k in ('Aligned',q,flex)}
    check(collisions==dict(Aligned=[1,1,0],Queue=[0,1,0],Flexible=[1,1,0]),'queue collision')
    other=[[[1,0],[0,1,0]],[[1,0],[0,0,1]]]
    f0=[count('Aligned',w,base) for w in other]
    changed=[count(flex,w,base) for w in other]
    check(f0==[1,1] and changed==[2,1],'flexible collision')
    check(np.allclose(head([0,1],[8.,10.5]),[8.,2.5]),'stop')
    return dict(words=tests,hypotheses=table,collisions=collisions,flex=[other,f0,changed])


def sensitivity():
    w=[1,1]+[0]*6
    predicted=[[2,1]+[0]*6,w]
    a,b=eligibility([w,w]),eligibility(predicted)
    sample=[[1]+[0]*7,[1]+[0]*7]
    diff=a[np.ix_(*sample)]^b[np.ix_(*sample)]
    counts=[[count(k,sample,t) for t in (a,b)] for k in LAWS[-2:]]
    check(int(diff.sum())==1 and counts==[[8,0],[8,7]],'instability')
    return dict(one_cell=counts,pair_changes=int(np.sum(a!=b)))


def calibration():
    bounds=[]
    for x in ((0,0,0,6),(0,1,6,0),(0,1,6,6)):
        matrix=np.column_stack((np.ones(4),x))
        inverse=np.linalg.inv(matrix.T@matrix+np.diag([0,.1]))
        loss=.5*erfc(6/(.18*sqrt(2)))
        for c in (0,8):
            row=np.array([1,c])
            h=row@inverse@row
            gap=.9-.05*sqrt(h*inverse[1,1])
            loss+=erfc(gap/(.18*sqrt(2*h)))
        bounds.append(float(loss))
    return max(bounds)


def main():
    records=[service_fixture(g,k) for g in (GEN,GEN+1) for k in LAWS]
    # Test every binding pair and the projection boundaries.
    ext=[[[255]*8,[0]*12],[[0]*8,[255]*12],[[0],[0]],[[],[]]]
    additional=[]
    for i,j in product(range(1,8),repeat=2):
        q=[[int(v==a) for v in range(8)] for a in (i,j)]
        additional.append(check_program('Binding',q,ext)[2])
    for v in ([[0]*8]*2,[[64]*8]*2,[[-64]*8]*2,[[64,-64]*4,[-64,64]*4]):
        for k in LAWS[-2:]:
            additional.append(check_program(k,v,ext)[2])
    return dict(samples=records,extras=sha(additional),num_extra=len(additional),
                transitions={k:abstract(k) for k in LAWS},
                controls=controls(),sensitivity=sensitivity(),calibration_failure=calibration())


if __name__=='__main__':
    print(json.dumps(main(),indent=2,sort_keys=True))
