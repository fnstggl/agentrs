"""Analytic prediction error of a linear control under a uniform subset prior."""
from random import Random
import json
import numpy as np
if __package__:
    from .count_design import design, features, paired, TRIPLES, MODES
else:
    from count_design import design, features, paired, TRIPLES, MODES


def joint(mode,left,right,steps=8):
    """Chance two atoms both fire on a uniform iid eight-press goal."""
    transition = np.zeros((4,4))
    hit = np.zeros(4)
    for s in range(4):
        for x in range(64):
            def event(triple,state):
                a,b,c = (x>>i&1 for i in triple)
                if mode=="store":
                    nxt = a if b else state
                    return nxt,nxt*c
                return 0,a if mode=="plain" or b else c
            i,y = event(left,s&1)
            j,z = event(right,s>>1)
            transition[s,i+j*2] += 1/64
            hit[s] += y*z/64
    return (np.linalg.matrix_power(transition,steps-1)@hit)[0]


def second(mode,steps=8):
    # A simultaneous renaming reduces all atom pairs to 34 overlap patterns.
    n = len(TRIPLES)
    codes = np.zeros((n,n),dtype=np.uint8)
    for k,u in enumerate(TRIPLES.T):
        for j,v in enumerate(TRIPLES.T):
            codes += ((u[:,None]==v[None,:])*((k+1)*4**j)).astype(np.uint8)
    lookup = np.zeros(64)
    for code in np.unique(codes):
        right = tuple((code//4**k)%4-1 if (code//4**k)%4 else 3+k for k in range(3))
        lookup[code] = joint(mode,(0,1,2),right,steps)
    return lookup[codes]


def risk(mode,questions,K):
    n = len(TRIPLES)
    rows = features(mode,questions).astype(np.float64)
    rows -= rows.mean(axis=1,keepdims=True)
    gram = rows@rows.T
    projection = rows@K@rows.T
    unit = 8*(n-8)/(n*(n-1))
    prior = (np.trace(K)-K.sum()/n)*unit
    values = []
    for m in (14,30):
        g = gram[:m,:m]
        residual = prior-np.sum(np.linalg.pinv(g,rcond=1e-10)*projection[:m,:m])*unit
        values.append(dict(rank=int(np.linalg.matrix_rank(g)),mse=round(max(residual,0.),6)))
    return dict(prior=round(prior,6),at16=values[0],at32=values[1])


def run():
    common = design()
    table = {}
    for name in MODES:
        K = second(name)
        if np.max(np.abs(K-K.T))>1e-12:
            raise ValueError("joint symmetry")
        entries = {key:risk(name,q,K) for key,q in
                   [("blind",common),("paired",paired()),("known",design(name))]}
        random = []
        for trial in range(8):
            r = Random(682058+trial)
            iid = [tuple(r.randrange(4096) for _ in range(4)) for _ in range(30)]
            random.append(risk(name,iid,K))
        entries["mean_eight_iid_mse"] = [round(sum(v[k]["mse"] for v in random)/8,6)
                                         for k in ("at16","at32")]
        table[name] = entries
    return dict(blind=common,table=table)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
