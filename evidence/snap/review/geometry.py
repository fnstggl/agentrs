"""Independent finite arithmetic for the tiled surface."""
import numpy as np
Q=np.arange(256,dtype=np.int32)
DIST=(Q[:,None]%16-Q[None,:]%16)**2+(Q[:,None]//16-Q[None,:]//16)**2


def machine(handles,color,credit=16):
    """Integer lexicographic distance scores. Inputs in any order, origin first."""
    h=np.array(handles)
    assert h[0]==0 and len(h)==len(color)==8 and color[0]==0 and sum(color)==4
    assert h.min()==0 and h.max()<256
    assert (DIST[h[0],h[1:]]>=16).all() and (DIST[np.ix_(h,h)]+100*np.eye(8)>=9).all()
    values=DIST[h]*256+h[:,None]
    opt=values.argmin(axis=0)
    reach=values-credit*256<=values[opt,Q]
    targets=np.where(reach,np.arange(8)[:,None],opt)
    return targets,np.array(color)[targets]


def separator(a,b):
    """Shortest trace for unequal outputs, or None for observational aliases."""
    agenda=[(0,0,())]
    visited={(0,0)}
    for i,j,history in agenda:
        delta=np.flatnonzero(a[1][i]!=b[1][j])
        if len(delta):
            return history+(int(delta[0]),)
        mixed=a[0][i]*8+b[0][j]
        for ix in np.unique(mixed,return_index=True)[1]:
            q=int(ix)
            state=int(a[0][i,q]),int(b[0][j,q])
            if state not in visited:
                agenda.append((*state,history+(q,)))
                visited.add(state)
    return None


def play(machine,x):
    transitions,colors=machine
    u=np.zeros(len(x),int)
    bits=[]
    for q in np.asarray(x).T:
        bits.append(colors[u,q])
        u=transitions[u,q]
    return np.stack(bits,axis=1)


def examples():
    color=[0]*4+[1]*4
    examples={}
    for tag,sites,z in [('delay',[0,98,208,144,135,155,174],[238,254]),
                        ('alias',[0,64,112,160,51,54,58],[62,63])]:
        h=[machine(sites+[j],color) for j in z]
        w=separator(*h)
        if tag=='alias':
            assert w is None
        else:
            assert len(w)==4
        examples[tag]=dict(base=sites,final=z,word=w,bits=[play(v,[w]).ravel().tolist() for v in h]if w else [])
    return examples


def maximum(n):
    """Upper bound on perfect layout identification. n noisy post-opening bits."""
    from math import factorial,prod,comb
    peak=factorial(7)/(35*prod(241-25*j for j in range(7)))
    available=2**n*peak
    cap=0.
    for errors in range(n+1):
        used=min(comb(n,errors),available)
        cap+=used*.05**errors*.95**(n-errors)
        available-=used
        if available<=0:
            break
    return dict(max_prior=peak,last_shell=errors,success=min(cap,1.))


def mode_error(d):
    """Binary Bayes error of two equiprobable response words at Hamming distance d."""
    from math import comb
    return sum((.5 if 2*j==d else 1.)*comb(d,j)*.05**j*.95**(d-j) for j in range((d+1)//2,d+1))


def check_capture(handles,color,nearest,capture):
    sites=[]
    for q in handles:
        # The two exceptional points at squared radius 16 tie the origin on reset.
        sample={4:5,64:80}.get(q,q)
        sites.append(sample)
    assert np.array_equal(capture[0][0,sites],np.arange(8))
    n=nearest[0][0]
    for step in (1,16):
        for q in range(256-step):
            if step==1 and q%16==15:
                continue
            i,j=n[q],n[q+step]
            if color[i]!=color[j]:
                for k,x in ((j,q),(i,q+step)):
                    if capture[0][k,x]==k:
                        w=[sites[k],x]
                        assert play(nearest,[w])[0,-1]!=play(capture,[w])[0,-1]
                        return w
                raise AssertionError('edge with no cross-retention')
    raise AssertionError('no crossing')


def risk(trials=512):
    from math import fsum
    from collections import defaultdict
    if __package__:
        from .reduced import paths,design
    else:
        from reduced import paths,design
    costs=defaultdict(list)
    first={}
    test=paths(17,128)
    fixed={'jumps':design(False),'local':design(True)}
    for sample in range(trials):
        r=np.random.default_rng([53004179,sample])
        h=[0]
        while len(h)<8:
            q=int(r.integers(256))
            if DIST[q,0]>=16 and (DIST[q,h]>=9).all():
                h.append(q)
        color=[0]+r.permutation([0]*3+[1]*4).tolist()
        a=machine(h,color,0)
        b=machine(h,color)
        w=check_capture(h,color,a,b)
        if not first:
            first=dict(handles=h,color=color,witness=w)
        flip=play(a,test)!=play(b,test)
        gap=float(flip.mean())
        costs['disagreement'].append(gap)
        costs['jumps_disagreement'].append(float(flip[:128].mean()))
        costs['walks_disagreement'].append(float(flip[128:].mean()))
        for label,tape in fixed.items():
            ab=play(a,tape)!=play(b,tape)
            assert not ab[:2].any()
            for cap in (16,32):
                distance=int(ab[:cap].sum())
                risk=mode_error(distance)
                key=f'{label}_{cap}'
                costs[key+'_distance'].append(distance)
                costs[key+'_risk'].append(risk)
                costs[key+'_ties'].append(int(distance==0))
                costs[key+'_bound'].append(1.-risk*gap)
                if cap==16:
                    costs[key+'_frozen_bound'].append(1.-risk*min(gap,1.-gap))
    return dict(first=first,devices=trials,means={k:fsum(v)/trials for k,v in costs.items()})


if __name__=='__main__':
    import json,time
    start=time.process_time()
    out=dict(controls=examples(),early=maximum(56),late=maximum(120),mode=risk())
    print(json.dumps(dict(out,seconds=time.process_time()-start),sort_keys=True,indent=1))
