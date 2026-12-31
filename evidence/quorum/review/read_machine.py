"""Rebuild canonical D01 from legal structure and check all outputs and sampled cells."""
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
if __package__:
    from .read_world import check,pack,digest,inputs,require,trace
else:
    from read_world import check,pack,digest,inputs,require,trace


def lower(s):
    check(s)
    mode,wires=s
    ids={}
    def put(*op):
        return ids.setdefault(op,len(ids))
    token=put('input')
    signal=put('gather',token,(0,)*64+(1,)*64+(2,))
    low,high,pulse=[put('compare',signal,put('constant',j)) for j in range(3)]
    no,yes=[put('constant',j) for j in range(2)]
    put('write',0,put('select',pulse,yes,no))
    raw=no
    for site in range(12):
        load=low if site<6 else high
        bit=put('gather',token,tuple(int(bool(j&(1<<(site%6)))) for j in range(129)))
        now=put('read',site+1)
        updated=now
        if mode:
            a,b,c=wires[site]
            first=put('read',a+(13 if mode==3 else 1))
            subtotal=put('combine',first,put('read',b+1))
            updated=put('gather',put('combine',subtotal,put('read',c+1)),(0,0,1,1))
            if mode==1:
                done=put('compare',put('read',0),yes)
                updated=put('select',done,now,updated)
        if mode==3:
            carry=put('select',load,bit,put('read',site+13))
            put('write',site+13,put('select',pulse,now,carry))
        decision=put('select',pulse,updated,put('select',load,bit,now))
        put('write',site+1,decision)
        raw=put('combine',raw,put('affine',decision,1<<site,0))
    size=13+12*int(mode==3)
    payload=pack(dict(initial=[0]*size,nodes=list(ids),out=raw))
    charge=len(ids)+sum(len(k[-1]) for k in ids if k[0]=='gather')
    require(size<=32 and len(ids)<=256 and charge<=65536 and len(payload)<=10**6)
    return dict(s=s,raw=payload.decode(),sha=digest(payload),nodes=len(ids),charge=charge,
                bytes=len(payload),cells=size)


def machine(record):
    expected=lower(record['s'])
    require(all(record[k]==v for k,v in expected.items()),'D01 body or billing')
    program=Program.load(record['raw'])
    require(program.dump()==record['raw'],'canonical')
    return program


def exercise(vm,s,x,n,samples):
    commands=inputs(x,n)
    responses=trace(s,x,n)
    expected=np.column_stack([commands[:,0],responses])
    require(np.array_equal(run(vm,commands),expected),'all reads')
    def vector(mask):
        return tuple(int(mask>>j&1) for j in range(12))
    for i in samples:
        state=vm.initial
        for t,cmd in enumerate(commands[i]):
            state,y=vm.step(state,int(cmd))
            old=expected[i,t-int(t>=2)]
            full=(int(t>=2),)+vector(expected[i,t])+(vector(old) if s[0]==3 else ())
            require(full==state and y==expected[i,t],'scalar registers')
    return responses


def outputs(vm,s,x,goals):
    # No look-ahead. The pulse transition cannot access final length.
    suite=np.concatenate([np.array(x),*[w for n,w in goals]])
    a=exercise(vm,s,suite,5,(0,len(x)-1,len(x),len(x)+128,len(suite)-1))
    return a[:len(x),2],np.r_[a[len(x):len(x)+128,3],a[len(x)+128:,5]]
