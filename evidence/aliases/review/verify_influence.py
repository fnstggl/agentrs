"""Post hoc local omission diagnostic on recorded programs. No queries, head fitting or selection."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import verify_projection as a
else:
    import verify_projection as a

p,l,r=a.p,a.l,a.r
check=r.check


def indices(mask):
    return sum(1<<int(j) for j in np.flatnonzero(mask))


def distances(q,mode,words,raw):
    values=a.DESIGN*np.asarray(q)
    score=values.sum(axis=1)
    original=score>0
    changes=(score[:,None]-values>0)!=original[:,None]
    marginal=np.zeros((len(words),79),bool)
    for i,(w,t) in enumerate(zip(words,raw,strict=True)):
        ctx=[op[2] for op in w if len(op)==3]
        predict=p.terminal(mode,w,original[ctx])
        check(predict==int(t),'reference word')
        if ctx:
            possible=changes[ctx]
            for j in np.flatnonzero(possible.any(axis=0)):
                marginal[i,j]=p.terminal(mode,w,original[ctx]^possible[:,j])!=predict
    return np.concatenate([changes.sum(axis=0,keepdims=True),
            np.array([z.sum(axis=0) for z in (marginal[:16],marginal[16:32],marginal[32:])])])


def challenge(w,kind,space):
    law=l.LAWS.index(kind)
    flags=[z[2] for z in w if len(z)==3]
    terms=list(a.observe(law,0,w,1))
    if len(flags)==len(set(flags)):
        return None
    table=l.firing_table(w)[law]
    # The BSC has positive likelihood on every rule. A bit is constant
    # precisely when its full-prior truth set is empty or the full set.
    exact=l.predict(table,[space.fires(x) for x in flags],space.full)
    unique=list(dict.fromkeys(flags))
    repeated=[]
    for x in unique:
        if flags.count(x)<2:
            continue
        net=sum(v*c for t,v,c in terms if t==x)
        # Tie all equal copies together. The remaining distinct bits
        # range freely here, so invariance also applies to legal rules.
        moves=[]
        derivative=0
        for j in range(1<<len(unique)):
            bits={t:(j>>i)&1 for i,t in enumerate(unique)}
            if bits[x]:
                continue
            lo=sum(bits[t]<<i for i,t in enumerate(flags))
            hi=lo+sum(1<<i for i,t in enumerate(flags) if t==x)
            moves.append(table[hi]-table[lo])
            derivative+=moves[-1]*1695**j.bit_count()*2401**(len(unique)-1-j.bit_count())
        u=derivative/4096**(len(unique)-1)
        repeated.append([x,net,int(any(moves)),u*abs(u)])
    return [len(terms),int(exact==space.full) if exact in (0,space.full) else None,repeated]


def run(folder):
    space=l.Space()
    cases={}
    summaries={}
    events={}
    impossible={}
    for buyer in p.BUYERS:
        sections=[p.read(folder,s,buyer) for s in ('tapes','emitted','written')]
        counts=Counter()
        details=[]
        hazard=[]
        zero=[]
        active=np.zeros((5,3),int)
        omitted=np.zeros((4,3),int)
        for tape,out,grade in zip(*sections,strict=True):
            g,k=out['g'],out['k']
            x=tape['data']['x']
            for w in x:
                xs=[t[2] for t in w if len(t)==3]
                counts['all_purchases_with_repeats']+=int(len(xs)!=len(set(xs)))
            words=x+p.v.goals(g)
            for n in (16,32):
                part=out['caps'][str(n)]
                kind=part['mode']
                if kind not in l.LAWS[2:]:
                    continue
                counts['dynamic']+=1
                q=part['coeff']['live']
                base=grade['arms']['live']['frozen' if n==16 else 'cold']
                d=distances(q,kind,words,base['paid']+base['z'])
                rows=np.vstack((np.asarray(q)!=0,d>0))
                check(not np.any(rows[1]&~rows[0]) and
                      not np.any(rows[2:].any(0)&~rows[1]),'omission scope')
                details.append([g,k,n,kind,*[format(indices(z),'x') for z in rows]])
                for h,sl in enumerate((slice(0,1),slice(1,13),slice(13,79))):
                    active[:,h]+=rows[:,sl].sum(axis=1)
                    omitted[:,h]+=d[:,sl].sum(axis=1)
                for i,w in enumerate(x[:n],1):
                    observed=list(a.observe(l.LAWS.index(kind),0,w,1))
                    counts['measurements']+=len(observed)
                    for c,v,wt in observed:
                        if space.fires(c)==0:
                            zero.append([g,k,n,i,kind,c,v,wt])
                    e=challenge(w,kind,space)
                    if e is not None:
                        hazard.append([g,k,n,i,kind,*e])
                        counts['repeated_words']+=1
                        counts['repeated_measurements']+=e[0]
                        counts['constant_despite_signal']+=int(e[0]>0 and e[1] is not None)
                        counts['irrelevant_masks']+=sum(t!=0 and not depends for _,t,depends,u in e[2])
                        counts['distorted']+=sum(abs(t-u)>1e-12 for _,t,_,u in e[2])
                        counts['opposite']+=sum(t*u<0 for _,t,_,u in e[2])
        counts['purchases_with_repeats']=len({(g,k,i) for g,k,n,i,*_ in hazard})
        counts['zero_prior']=len(zero)
        counts['impossible_purchases']=len({(g,k,i) for g,k,n,i,*_ in zero})
        impossible[buyer]=zero
        cases[buyer]=details
        summaries[buyer]=dict(counts=counts,active=active.tolist(),changes=omitted.tolist())
        events[buyer]=hazard
    return dict(summaries=summaries,cases=cases,repeated=events,impossible=impossible)


if __name__=='__main__':
    print(r.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases'))).decode())
