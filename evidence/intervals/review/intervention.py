"""Synthetic certificates for fixed probes, hidden-state witnesses and information loss."""
from pathlib import Path
import json
from hashlib import sha256
from itertools import product
import numpy as np
if __package__:
    from . import late_probe as buyer
    from .arithmetic import classes,matrix
else:
    import late_probe as buyer
    from arithmetic import classes,matrix

Z=[0]*6
OPS={'add':int.__add__,'sub':int.__sub__,'min':min,'max':max}


def eval_node(t,row):
    if type(t) is int:return row[t]
    f,l,r=t
    return OPS[f](eval_node(l,row),eval_node(r,row))


def simulate(spec,rows):
    g,p,h,q,r,s=spec
    a=b=0
    result=[]
    states=[]
    for x in rows:
        old=[a,b,a,0]
        u=eval_node(p,x)+(a if eval_node(g,x)<=old[r] else 0)
        old[2]=u
        v=eval_node(q,x)+(b if eval_node(h,x)<=old[s] else 0)
        a,b=u,v
        result.append(a-b)
        states.append([a,b])
    return dict(y=result,state=states)


def examples():
    g=['max',0,['max',1,5]]
    h=['max',3,['max',4,5]]
    p=['max',0,['max',1,2]]
    q=['max',2,['max',3,4]]
    start=[0,0,2,0,0,0]
    reveal=[3,3,0,0,0,0]
    mild=[1,1,0,0,0,0]
    words=[[start,[0,0,0,0,0,c]]+[Z]*5+[reveal] for c in (0,3)]
    tie_break=[start,mild,reveal]+[Z]*5
    test=[start]+[Z]*6+[reveal]
    rec={}
    for law,rr,ss in [('cascade',-1,2),('feedback',1,0)]:
        spec=[g,p,h,q,rr,ss]
        trials=[simulate(spec,w) for w in words]
        if [r['y'] for r in trials]!=[[0]*7+[1],[0]*7+[3]]:
            raise AssertionError('masked intervention')
        twin=simulate(spec,tie_break)
        if twin['y'][:3]!=[0,-1 if law=='cascade' else 1,1]:
            raise AssertionError('twin separation')
        versions=[[g,['add',['max',0,1],j],h,['add',['min',0,1],j],rr,ss] for j in (2,3)]
        choice=[simulate(c,test)['y'] for c in versions]
        if choice!=[[0]*7+[-2],[0]*8]:
            raise AssertionError('payload aliases')
        rec[law]=dict(spec=spec,masked=trials,twin=twin,payload_aliases=versions,alias_reports=choice)
    return dict(records=rec,masked_words=words,twin_separator=tie_break,alias_word=test)


def validate(schedule):
    if len(schedule)!=32 or schedule[:2]!=buyer.initial():
        raise ValueError('openings')
    for log in schedule:
        if len(log)!=8 or any(len(x)!=6 or any(type(v) is not int or abs(v)>3 for v in x) for x in log):
            raise ValueError('log')


def extra_raw_probe():
    # Separate diagnostic, never inserted into the fixed schedule.
    return [[3]*6,Z,[-3,-2,-1,1,2,3]]+[Z]*5


def control_test(schedule,forms,table,code,raw):
    try:
        from .arithmetic import make_grid
    except ImportError:
        from arithmetic import make_grid
    grid=make_grid()
    pulse=extra_raw_probe()
    levels=set(matrix(forms,np.array(pulse,dtype=np.int8))[0].tolist())
    for a,b in product(levels,repeat=2):
        if abs(a-b)!=3:continue
        if not ((a if b>=0 else 0)-(b if a>=0 else 0)) or not (a-(b if a>=0 else 0)):
            raise AssertionError('zero after nonzero calibration')
    # Test whether the already fixed schedule rules out every signed raw alias.
    x=np.array(schedule[:12],dtype=np.int8).reshape(-1,6)
    v=matrix(forms,x)
    total=passed=accepted=0
    for j,val in enumerate(raw):
        t=np.arange(len(x))
        need=(t%8!=0)&(x[t-1,j]!=0)&((t%8==1)|(x[t-2,j]!=0))
        for s in (1,-1):
            for index in np.flatnonzero(code==s*val):
                p,q=divmod(index,len(forms))
                if not np.array_equal(table[p]-table[q],s*grid[:,j]):
                    raise AssertionError('false raw equality')
                aa=t[need&(v[t-1,p]!=0)]
                bb=t[need&(v[t-1,q]!=0)]
                for fb in (0,1):
                    total+=1
                    gmask=(v[aa]>(v[aa-1,q,None] if fb else 0)).all(axis=0)
                    hmask=(v[bb]>(v[bb-1,p,None] if fb else v[bb,p,None])).all(axis=0)
                    for g,h in product(np.flatnonzero(gmask),np.flatnonzero(hmask)):
                        passed+=1
                        for k,row in enumerate(v.tolist()):
                            if k%8==0:a=b=0
                            u=row[p]+(a if row[g]<=(b if fb else 0) else 0)
                            w=row[q]+(b if row[h]<=(a if fb else u) else 0)
                            if u-w!=s*x[k,j]:break
                            a,b=u,w
                        else:accepted+=1
    return dict(aliases_by_law=total,passed_necessary=passed,exact=accepted,
                separate_probe=pulse,levels=sorted(levels))


def encode(z):
    # Eleven signed digits in -18..18 are injective in radix 37. Negative
    # digit differences have magnitude at most 36, so a first difference wins.
    v=np.zeros(z.shape[1],dtype=np.int64)
    for r in z:
        v=37*v+r
    return v


def certificate(schedule,forms,bind,table):
    n=len(forms)
    if n!=1020 or len(bind)!=3840:raise AssertionError('expression coverage')
    probes=np.asarray([schedule[1][-1]]+[lot[0] for lot in schedule[2:12]],dtype=np.int8)
    packed=encode(matrix(forms,probes))
    code=np.subtract.outer(packed,packed).ravel()
    unique,representative,label,size=np.unique(code,return_index=True,return_inverse=True,return_counts=True)
    # Verify every measured equality on the full support-three grid.
    rep=representative[label]
    twins=np.flatnonzero(rep!=np.arange(n*n))
    for j in range(0,len(twins),256):
        group=twins[j:j+256]
        other=rep[group]
        d=table[group//n]-table[group%n]
        if not np.array_equal(d,table[other//n]-table[other%n]):
            raise AssertionError('unseparated payload difference')
    raw=encode(probes)
    rawset=set(raw)|set(-raw)
    overlaps=np.isin(unique,list(rawset))
    multiplicity=np.bincount(bind,minlength=n)
    prior=np.multiply.outer(multiplicity,multiplicity).ravel()
    weight=np.bincount(label,weights=prior).astype(np.int64)
    return dict(purchases=12,grid_rows=table.shape[1],classes=n,ordered_pairs=n*n,
                differences=len(unique),singleton_functions=int((size==1).sum()),
                max_aliases=int(size.max()),single_raw_draw_mass=int(weight[size==1].sum()),
                ordered_raw_draws=int(weight.sum()),raw_readouts=len(rawset),
                raw_collisions=int(overlaps.sum()),
                control=control_test(schedule,forms,table,code,raw))


def masks(values):
    return [[int.from_bytes(z,'little') for z in row] for row in np.packbits(
        values[:,None,:]>np.arange(-9,9)[None,:,None],axis=2,bitorder='little')]


def exact(v,hot,case):
    # Synthetic measurement conditional on the true payload pair, sign and law.
    # One proposed G forces A by forward execution. The readout then forces B.
    _,_,ga,hb,_,fb,g,p,h,q=case
    target=[]
    for t,row in enumerate(v):
        if t%8==0:a=b=0
        u=row[p]+(a if row[g]<=(b if fb else 0) else 0)
        w=row[q]+(b if row[h]<=(a if fb else u) else 0)
        a,b=u,w
        target.append(a-b)
    pairs=0
    if not ((ga>>g)&1 and (hb>>h)&1):raise AssertionError('lost actual trigger')
    while ga:
        i=(ga&-ga).bit_length()-1
        ga&=ga-1
        candidates=hb
        for t,row in enumerate(v):
            if t%8==0:a=b=0
            u=row[p]+(a if row[i]<=(b if fb else 0) else 0)
            w=u-target[t]
            if w!=row[q] and w!=b+row[q]:
                candidates=0
                break
            if b:
                level=a if fb else u
                mask=0 if level>=9 else buyer.FULL if level<-9 else hot[t][level+9]
                candidates&=mask if w==row[q] else ~mask
                if not candidates:break
            a,b=u,w
        if i==g and not ((candidates>>h)&1):raise AssertionError('actual H')
        pairs+=candidates.bit_count()
    return pairs


def experiment(schedule,forms,bind,n=256):
    val=matrix(forms,np.array(schedule,dtype=np.int8).reshape(-1,6))
    hot=masks(val)
    state=buyer.sketch(71317436,n,bind)
    result={}
    for t,row in enumerate(val):
        _,state=buyer.pulse(state,row,t%8==0,t%8==7)
        if t+1 in (128,256):
            v=val[:t+1].tolist()
            result[str((t+1)//8)]={}
            for fb,law in enumerate(('cascade','feedback')):
                subset=state[fb::2]
                limits=[s[2].bit_count()*s[3].bit_count() for s in subset]
                counts=[exact(v,hot,s) for s in subset]
                result[str((t+1)//8)][law]=dict(cases=len(counts),unique=counts.count(1),
                    exact_sum=sum(counts),exact_max=max(counts),projected_sum=sum(limits))
    return result


def run():
    path=Path(__file__).with_name('probes.json')
    schedule=json.loads(path.read_bytes())
    validate(schedule)
    forms,bind,table=classes()
    analytic=certificate(schedule,forms,bind,table)
    rng=np.random.default_rng(71317437)
    dense=buyer.initial()+rng.integers(-3,4,size=(30,8,6)).tolist()
    hybrid=[a[:1]+b[1:] for a,b in zip(schedule,dense,strict=True)]
    measurements={name:experiment(jobs,forms,bind) for name,jobs in
                  [('fixed',schedule),('fixed_starts',hybrid),('uniform',dense)]}
    return dict(schedule_sha256=sha256(path.read_bytes()).hexdigest(),separation=analytic,
                examples=examples(),conditional_tests=measurements)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
