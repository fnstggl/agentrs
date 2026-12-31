"""Reachable transition proof and reconstruction from the actual D01 payload."""
import numpy as np
from snap.review.read_machine import Machine
if __package__:
    from .read_world import binary,clean,labels,require
    from .read_states import states
else:
    from read_world import binary,clean,labels,require
    from read_states import states


def prove_total(vm):
    # Propagate coefficients of prior total in all DAG outputs. Require clocks,
    # predicates and lookup addresses to have coefficient zero.
    coefficients=[]
    for op,*a in vm.ops:
        scale=0
        if op=='read':
            scale=int(a[0]==0)
        elif op=='combine':
            scale=coefficients[a[0]]+coefficients[a[1]]
        elif op=='select':
            require(coefficients[a[0]]==0)
            scale=coefficients[a[1]]
            require(scale==coefficients[a[2]])
        elif op=='compare':
            require(coefficients[a[0]]==coefficients[a[1]]==0)
        elif op=='gather':
            require(coefficients[a[0]]==0)
        elif op in ('affine','repeat'):
            require(coefficients[a[0]]==0)
        elif op=='write':
            require(coefficients[a[1]]==int(a[0]==0))
        else:
            require(op in ('input','constant'))
        require(0<=scale<=1)
        coefficients.append(scale)
    require(coefficients[vm.out]==1)


def proof(vm,s):
    classes=labels(s)
    m=s[0]
    require(vm.q==[0]+[3]*(4*(m>=2)))
    require(sorted(vm.stores)==list(range(len(vm.q))))
    prove_total(vm)
    if m>=2:
        ages,nxt,charge,_=states(m)
        key=(classes[:,None]*4+np.arange(4)).ravel()
        goto=nxt[:,key]
        truth=charge[:,key]
    else:
        ages=np.empty((1,0),'i8')
        goto=np.zeros((1,96),'i8')
        truth=(np.arange(96)//4!=s[1])[None,:]if m==1 else np.ones((1,96),'i8')
    prior=np.repeat(ages.T,96,axis=1)
    token=np.tile(np.arange(96),len(ages))
    for before in (0,15):
        state=np.vstack([np.full(len(token),before),prior])
        after,value=vm.step(token,state)
        require(np.array_equal(value,before+truth.ravel()),'total output')
        require(np.array_equal(value,after[0]),'stored total')
        require(np.array_equal(after[1:].T,ages[goto.ravel()]),'clocks')
    return ages,goto,(value-before).reshape(len(ages),96)


def replay(compiled,s,x):
    ages,goto,fee=compiled
    expected,history=clean(s,x,True)
    state=np.zeros(len(x),'i8')
    bill=np.zeros(len(x),'i8')
    for k,token in enumerate(np.asarray(x).T):
        bill+=fee[state,token]
        state=goto[state,token]
        require(np.array_equal(bill,expected[:,k]),'trajectory')
        if s[0]>=2:
            require(np.array_equal(ages[state],history[k]),'ledger')
    return bill


def inspect(v,x,tests):
    spec=v['s']
    require(lower(spec)==v['raw'],'canonical')
    vm=Machine(v['raw'])
    require(all(v[k]==q for k,q in vm.metadata.items()),'tariff')
    cert=proof(vm,spec)
    return cert[1].size,replay(cert,spec,x),np.hstack([replay(cert,spec,q)for q in tests])


def lower(s):
    # Canonical encoding is checked separately from the semantic proof.
    mode,free,_=s
    group=labels(s)
    nodes={}
    def op(*v):
        return nodes.setdefault(v,len(nodes))
    def table(index,seq):
        return op('gather',index,tuple(map(int,seq)))
    inp=op('input')
    none=op('constant',0)
    one=op('constant',1)
    price=one
    if mode==1:
        route=table(inp,np.repeat(np.arange(24),4))
        match=op('compare',route,op('constant',free))
        price=op('select',match,none,one)
    if mode>=2:
        member=table(inp,np.repeat(group,4))
        delta=table(inp,[1,2,3,4]*24)
        price=none
        for idx in range(4):
            age=op('combine',op('read',idx+1),delta)
            fee=table(age,[int(u>3)for u in range(8)])
            wait=table(age,[min(3,u)for u in range(8)])
            selected=op('compare',member,op('constant',idx))
            price=op('select',selected,fee,price)
            act=none if mode==3 else op('select',op('compare',fee,one),none,wait)
            op('write',idx+1,op('select',selected,act,wait))
    total=op('combine',op('read',0),price)
    op('write',0,total)
    return binary(dict(initial=[0]+[3]*4*(mode>=2),nodes=list(nodes),out=total)).decode()
