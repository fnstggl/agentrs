"""Independent signed polynomial and balanced two-tick interventions."""
from collections import Counter
import numpy as np
from lab.integer_batch import run as execute
from conduit.review import conduit_math as c,conduit_pilot_read as pilot

check=c.check


def terms(spec):
    mode,program=spec
    check(mode==5 and len(program)==5,'signed program')
    reset,bias,w,pairs,operation=program
    check(type(reset) in (int,bool) and reset in (0,1) and type(bias) is int and len(w)==60
          and all(type(v) is int for v in w),'weights')
    check(operation in ('intact','cut','sham') and len(pairs)<=24,'edit')
    seen=set()
    for i,j,coef in pairs:
        check(all(type(a) is int for a in (i,j,coef)) and 0<=i<60 and 0<=j<60 and i!=j,'pair')
        ident=min(i,j),max(i,j)
        check(ident not in seen,'duplicate edge')
        seen.add(ident)
    check(abs(bias)+sum(map(abs,w))+sum(abs(a[2]) for a in pairs)<2**31,'range')
    return reset,bias,w,pairs,operation


def evaluate(spec,x):
    if spec[0]==0:
        return c.feature(spec,x),None
    reset,bias,w,pairs,action=terms(spec)
    x=np.asarray(x,dtype=np.int64)
    words=x+(c.delayed(x)<<30)
    signs=((words[...,None]>>np.arange(60))&1)*2-1
    values=bias+signs@w
    if action!='cut':
        for i,j,v in pairs:
            values+=v*signs[...,i]*signs[...,j]
    feature=(values>=0).astype(np.uint8)
    if reset:
        feature[:,0]=0
    return feature,values


def measured(vm,x,spec,stats):
    commands=pilot.encode(x)
    trace=execute(vm,commands)
    check(len(trace)==len(x),'execution')
    for i in {0,len(x)//2,len(x)-1}:
        check(vm.run(commands[i].tolist())==trace[i].tolist(),'scalar')
        stats['scalar_words']+=1
    feature,levels=evaluate(spec,x)
    check(np.array_equal(trace[:,2::3],feature),'signed feature')
    stats['batches']+=1
    stats['commands']+=commands.size
    return feature,levels


def replay(arm,x,goals,stats):
    words=np.vstack([np.pad([*x,*pilot.audit_masks()],((0,0),(0,8))),goals])
    vm=pilot.validate(arm)
    signals,levels=measured(vm,words,arm['spec'],stats)
    if levels is not None:
        stats['zero_logits']+=int((levels[-len(goals):]==0).sum())
    return signals[:len(x),:8].copy(),signals[-len(goals):].copy()


def backgrounds():
    # Same fixed backgrounds for all programs. The second tick sees both times.
    rng=np.random.default_rng(42655)
    return np.vstack([[[0,0],[0,c.FULL],[c.FULL,0],[c.FULL,c.FULL]],
                      rng.integers(1<<30,size=(60,2))])


def crossed(pairs):
    base=backgrounds()
    panel=np.broadcast_to(base[None,:,None,:],(len(pairs),len(base),4,2)).copy()
    for p,(i,j,_) in enumerate(pairs):
        for code,spot in enumerate((i,j)):
            side=1-spot//30
            bit=1<<(spot%30)
            panel[p,:,:,side]&=~bit
            panel[p,:,:,side]|=(((np.arange(4)>>code)&1)*bit)[None]
    return panel.reshape(-1,2)


def contrast(a):
    vals=np.asarray(a).astype(np.int64).reshape(-1,64,4)
    return vals[...,0]+vals[...,3]-vals[...,1]-vals[...,2]


def attest(arm,cut,stats):
    if arm['spec'][0]==0:
        check(arm['raw']==cut['raw'],'unaffected single')
        return Counter(single=1)
    _,_,_,pairs,_=terms(arm['spec'])
    if not pairs:
        return Counter(no_products=1)
    panel=crossed(pairs)
    feature,level=measured(pilot.validate(arm),panel,arm['spec'],stats)
    deleted,without=measured(pilot.validate(cut),panel,cut['spec'],stats)
    want=np.array([4*w for _,_,w in pairs])
    check(np.all(contrast(level[:,1])==want[:,None]) and
          not contrast(without[:,1]).any(),'pair weights')
    before=contrast(feature[:,1])
    after=contrast(deleted[:,1])
    return Counter(products=len(pairs),nonzero=int(np.count_nonzero(want)),
                   cross_time=sum(int(i//30!=j//30) for i,j,_ in pairs),
                   backgrounds=before.size,
                   visible=int(np.count_nonzero(before)),after=int(np.count_nonzero(after)),
                   altered=int(np.count_nonzero(before-after)),
                   changed_pairs=int((before!=after).any(1).sum()),
                   changed_outcomes=int(np.count_nonzero(feature[:,1]!=deleted[:,1])))


def canonical(spec):
    """Independent reconstruction in emission order with common-node indexing."""
    nodes=[]
    addresses={}
    cells=[]
    def add(op,*args):
        k=op,*args
        if op!='write' and k in addresses:
            return addresses[k]
        slot=len(nodes)
        nodes.append(k)
        addresses[k]=slot
        return slot
    def constant(a):
        return add('constant',a)
    def latch(flag,value):
        i=len(cells)
        cells.append(0)
        ref=add('read',i)
        add('write',i,add('select',flag,value,ref))
        return ref
    # First cell is the token phase. The new cell value is effective
    # only on the next token, including on the high ten-bit chunk.
    cells.append(0)
    clock=add('read',0)
    add('write',0,add('gather',clock,(1,2,0)))
    end=add('compare',clock,constant(2))
    src=add('input')
    if spec[0]==0:
        constant(0)
        constant(1)
    words=[latch(add('compare',clock,constant(i)),src) for i in (0,1)]+[src]
    def literal(k):
        col,lo=divmod(k,10)
        return add('gather',words[col],tuple((v>>lo)&1 for v in range(1024)))
    if spec[0]==0:
        check(len(spec[1])==1 and type(spec[1][0]) is int and 0<=spec[1][0]<30,'contact')
        out=literal(spec[1][0])
    else:
        reset,bias,weights,pairs,action=terms(spec)
        words.extend([latch(end,value) for value in words])
        amplitude=abs(bias)+sum(map(abs,weights))+sum(abs(v) for _,_,v in pairs)
        check(amplitude<=4000,'quantization bound')
        total=constant(amplitude+bias-sum(weights))
        # Generate each 1024-entry integer table by successively appending
        # the values obtained when that higher-order bit is on.
        for base in (0,3):
            sub=[]
            for j in range(base,base+3):
                table=[0]
                for w in weights[10*j:10*j+10]:
                    table.extend([v+2*w for v in table])
                sub.append(add('gather',words[j],tuple(table)))
            partial=add('combine',sub[0],add('combine',sub[1],sub[2]))
            total=add('combine',total,partial)
        for i,j,value in pairs:
            check(i<j,'pair order')
            left=literal(i)
            right=literal(j)
            if action=='sham':
                left,right=right,left
            pair=add('compare',left,right)
            term=add('select',pair,constant(value),constant(-value))
            total=add('combine',total,add('affine',term,int(action!='cut'),0))
        out=add('gather',total,tuple([0]*amplitude+[1]*(1+amplitude)))
        if reset:
            valid=latch(end,constant(1))
            out=add('select',add('compare',valid,constant(1)),out,constant(0))
    return c.dump(dict(nodes=nodes,out=out,initial=cells)).decode()
