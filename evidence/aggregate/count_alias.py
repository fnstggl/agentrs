"""Exact single- and two-indicator collisions under fixed, short menus."""
from math import comb
import json
import numpy as np

if __package__:
    from .count_design import TRIPLES,features,design,paired
else:
    from count_design import TRIPLES,features,design,paired


def pair_structure(i,j):
    # Pack the two linear indices plus the uncanceled positive/negative
    # quadratic edges. Base 144 has a zero placeholder for canceled edges.
    a,b,c = TRIPLES.astype(np.int64).T
    def edge(u,v):
        return 12*np.minimum(u,v)+np.maximum(u,v)
    plus,minus = edge(a,b),edge(b,c)
    plus = [plus[i],plus[j]]
    minus = [minus[i],minus[j]]
    for p in plus:
        for m in minus:
            same = (p==m)
            p[same] = m[same] = 0
    z = edge(c[i],c[j])
    for x,y in (plus,minus):
        z = (z*144+np.minimum(x,y))*144+np.maximum(x,y)
    return z


def pair_summary(mode,questions,i,j,labels):
    bits = features(mode,questions)
    n,m = bits.shape
    code = (1<<np.arange(n))@bits
    pair = (code[i]|code[j])+((code[i]&code[j])<<n)
    order = np.argsort(pair)
    sorted_codes = pair[order]
    left = np.flatnonzero(np.r_[True,sorted_codes[1:]!=sorted_codes[:-1]])
    packed = labels[order]
    bad = np.minimum.reduceat(packed,left)!=np.maximum.reduceat(packed,left)
    lens = np.diff(np.r_[left,len(pair)])
    eligible = order[np.repeat(bad,lens)]
    p = len(eligible)
    result = dict(columns=len(np.unique(code)),observed_pairs=len(left),
                  cross_class_pairs=p)
    if mode=="store" and p:
        # Each eligible pair may be exchanged for another with the same
        # answers and distinct full law. A one-way event excludes both
        # replacement atoms when distinct from the current pair.
        degrees = np.bincount(np.r_[i[eligible],j[eligible]])
        shared = int(degrees@(degrees-1))//2
        apart = comb(p,2)-shared
        total = comb(m,8)
        lo = p*comb(m-4,6)/total
        hi = p*comb(m-2,6)/total
        overlap = (shared*comb(m-3,5)+apart*comb(m-4,4))/total
        result["ambiguous_fraction_min"] = max(lo-overlap,lo**2/(hi+2*overlap))
    if n==30 and p:
        k = eligible[0]
        partner = next(z for z in np.flatnonzero(pair==pair[k]) if labels[z]!=labels[k])
        result["example"] = [[int(i[z]),int(j[z])] for z in (k,partner)]
    return result


def run():
    i,j = np.triu_indices(len(TRIPLES),k=1)
    results = {}
    menus = {"blind":design(),"paired":paired()}
    for mode in ("store","select"):
        labels = pair_structure(i,j) if mode=="select" else np.arange(len(i))
        table = dict(full_pair_classes=len(np.unique(labels)))
        for name,queries in menus.items():
            table[name] = pair_summary(mode,queries,i,j,labels)
        results[mode] = table
    return results


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
