"""Transfer verified conjunctions as overlap statistics, with no sensor IDs.
The donor masks need not be disjoint. The balance objective concerns
the next probe only. No recipient predictor uses these statistics.
"""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .antichain import check,consistent,render,BITS,ALL,UP,DOWN
from .freight import propose

def relation(x,base):
    both=0
    for m in base:both|=m
    return ((x&~both).bit_count(),*sorted((x&m).bit_count() for m in base))

def ingest(packets):
    h=Counter()
    calls=0
    for base,rows in packets:
        s=consistent(base,rows)
        calls+=len(rows)
        for x in np.flatnonzero(s.lo&~render(base)):
            # Strong certificate: the term fires, and every proper
            # subset is excluded by at least one paid negative reply.
            if int((s.hi&DOWN[x]).sum())==1:
                h[relation(int(x),base)]+=1
    return h,calls

def practice_files():
    # Restrict to the original bridge/return proof transcripts.
    for k in range(87110,87142):
        d=json.loads(Path('freight',f'{k}.json').read_text())
        for kind in ('bridge','return'):
            r=d['jobs'][kind]
            yield tuple(r['base']),r['rows']['proof']

def weight(base,h,feature):
    allow=np.flatnonzero(~render(base)&(ALL!=0))
    def key(a):
        if feature=='full':return a
        if feature=='size':return (sum(a),)
        if feature=='dormant':return (a[0],)
        if feature=='flat':return ()
        raise ValueError(feature)
    buckets=Counter()
    for a,v in h.items():buckets[key(a)]+=v
    assigned=[key(relation(int(j),base)) for j in allow]
    freq=Counter(assigned)
    out=np.zeros(256)
    for i,a in zip(allow,assigned):
        out[i]=(buckets[a]/freq[a]+1./len(allow))
    return out

def pick(s,w,mode):
    # Validate borrowed positives with paid measurements. Use the
    # simple proof policy on withdrawal of an incorrect donor.
    if not s.base or any(not any(t and i&c==i for i,t in s.rows) for c in s.base):
        return propose(s,None,'proof')
    ids,neg,pos=s.front()
    if not len(ids):return None,None
    targets=[j for j,t in s.rows if t and not any((c&j)==c for c in s.base)]
    if targets:
        # A small observed success with no undecided subset has its
        # own checked explanation. Work on the smallest open one.
        valid=[j for j in targets if DOWN[j,ids].any() and not any(k!=j and k&j==k for k in targets)]
        if valid:
            j=min(valid,key=lambda i:(BITS[i],i))
            candidates=np.flatnonzero(s.hi&DOWN[j])
            eligible=DOWN[j,ids]
        else:
            candidates=ids
            eligible=np.ones(len(ids),bool)
    else:
        candidates=ids
        eligible=np.ones(len(ids),bool)
    p=w[candidates]@UP[np.ix_(candidates,ids)]/w[candidates].sum()
    s.cost+=len(candidates)*len(ids)
    # Conditional success approximates one unobserved sufficient term.
    # Value the possible number of further *positive* states certified,
    # with saturation to avoid spending the entire budget on rare events.
    if mode=='balanced':v=p*(1-p)
    elif mode=='mass':v=p*np.log2(1+pos)
    elif mode=='find':
        v=p if not targets or not valid else p*np.log2(1+pos)
    elif mode=='reduce':
        if not targets or not valid:v=p
        else:v=p*(BITS[j]-BITS[ids])
    else:raise ValueError(mode)
    k=int(np.argmax(np.where(eligible,v,-1.).round(12)))
    return int(ids[k]),[mode,int(neg[k]),int(pos[k]),round(float(p[k]),8)]

def support_weights(base,h):
    # Same smoothing. All schedules seen in practice get equal mass
    # per concrete candidate, irrespective of empirical frequencies.
    x=np.flatnonzero((ALL!=0)&~render(base))
    w=np.zeros(256)
    known=np.array([relation(int(a),base) in h for a in x])
    w[x]=1./len(x)+known*(sum(h.values())/max(1,known.sum()))
    return w
