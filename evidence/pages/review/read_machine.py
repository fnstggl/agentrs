"""Verify every reachable graph transition, then replay the measured histories."""
import numpy as np
from snap.review.read_machine import Machine
if __package__:
    from .read_states import transitions
    from .read_world import binary,clean,require,validate
else:
    from read_states import transitions
    from read_world import binary,clean,require,validate


def lower(s):
    mode,b,_=s
    tag=validate(s)
    items={}
    def add(*op):
        return items.setdefault(op,len(items))
    source=add('input')
    height=add('gather',source,tuple(range(1,9))*28)
    used=add('read',0)
    zero=add('constant',0)
    candidate=add('combine',used,height)
    if mode:
        key=tag if mode>1 else np.arange(28)
        own=add('gather',source,tuple(np.repeat(key,8).tolist()))
        gap=add('constant',4)
        if mode==1:
            check=add('compare',own,add('constant',b))
            extra=add('select',check,gap,zero)
        else:
            old=add('read',1)
            check=add('compare',own,old)
            extra=add('select',check,zero,gap)
        first=add('compare',used,zero)
        candidate=add('combine',candidate,add('select',first,zero,extra))
    wrap=add('gather',candidate,(0,)*13+(1,)*12)
    new=add('compare',wrap,add('constant',1))
    add('write',0,add('select',new,height,candidate))
    if mode>=2:
        if mode==3:
            own=add('select',first,own,add('select',new,own,old))
        add('write',1,own)
    return binary(dict(initial=[0]*(1+(mode>1)),nodes=list(items),out=wrap)).decode()


def proof(vm,s):
    roster,nxt,pred=transitions(s)
    n=1+int(s[0]>=2)
    require(vm.q==[0]*n and sorted(vm.stores)==list(range(n)),'cell contract')
    prior=np.repeat(roster[:,:n].T,224,axis=1)
    tokens=np.tile(np.arange(224),len(roster))
    after,levels=vm.step(tokens,prior)
    require(np.array_equal(levels,pred.ravel()),'break')
    require(np.array_equal(after.T,roster[nxt.ravel(),:n]),'state')
    return roster,nxt,levels.reshape((-1,224))


def replay(compiled,s,x):
    roster,nxt,pred=compiled
    z=np.asarray(x)
    current=np.zeros(len(z),int)
    result=[]
    expected,states=clean(s,z,True)
    for token,physical in zip(z.T,states,strict=True):
        result.append(pred[current,token])
        current=nxt[current,token]
        require(np.array_equal(roster[current].T,np.array(physical)),'stream state')
    actual=np.stack(result,axis=1)
    require(np.array_equal(actual,expected),'stream break')
    return actual


def inspect(v,x,tests):
    s=v['s']
    require(v['raw']==lower(s),'noncanonical graph')
    vm=Machine(v['raw'])
    require(all(v[k]==a for k,a in vm.metadata.items()),'metadata')
    checked=proof(vm,s)
    paid=replay(checked,s,x)
    raw=replay(checked,s,np.vstack(tests))[:,1:].ravel()
    return checked[1].size,paid,raw
