"""Local replay of the two preselected group 100 credit paths.

The fast sampler and entropy search are shared. Remaining offer construction,
measurements, utility features and network readout have independent readers.
"""
import collections
import io
import json
import math
import sys

if __package__:
    from . import bid_check as audit
else:
    import bid_check as audit

from strata.review.inspection import (canonical, check_bank, calibrated, mask, menu,
                                      predict, require, same, sha, table)
from strata import pooled, probe
import numpy as np
import torch
from torch.nn import functional as F


def tensor_state():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = (audit.LOCAL/"criterion-0-1000.pt").read_bytes()
    logs = audit.archive(audit.ROOT/"lessons-0.xz.b64")[1]
    same(sha(raw),logs[-1]["state"],"checkpoint linkage")
    saved = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)[0][0]
    data = bytearray()
    for name,tensor in sorted(saved.items()):
        t = tensor.detach().numpy()
        data.extend(canonical([name,t.dtype.str,list(t.shape)]))
        data.extend(t.tobytes())
    same(sha(bytes(data)),audit.weights(100)["credit"],"checkpoint parameters")
    return saved


def summaries(q, y, p, companion=False):
    """Vectorized group reductions over unique (column, reply, companion) bins."""
    n,w = q.shape
    keys = q.astype(np.int64)
    if companion:
        keys += q[:,1:2]*33
    keys += np.arange(w)*1089
    codes, raw = np.unique(keys, return_inverse=True)
    group = raw.reshape(n,w)
    column = codes//1089
    weights = np.broadcast_to(p[:,None],(n,w)).ravel()
    mass = np.bincount(group.ravel(),weights=weights)
    require(np.all(mass>0),"expected positive sampler masses")
    def add(values):
        return np.bincount(column,weights=values,minlength=w)
    def maximum(values):
        x = np.zeros(len(codes))
        np.maximum.at(x,group.ravel(),values.ravel())
        return x
    largest = np.zeros(w)
    np.maximum.at(largest,column,mass)
    bins = np.bincount(column,minlength=w)
    oracle = np.zeros(len(codes))
    atom = np.zeros((n,w))
    for response in y.T:
        tags = group*49+response[:,None]
        counts = np.bincount(tags.ravel(),weights=weights)
        score = counts[tags]
        atom += score
        oracle += maximum(score)
    oracle /= y.shape[1]
    atom /= y.shape[1]
    paired = (p[:,None]*atom/mass[group]).sum(0)
    info = add(-mass*np.log2(mass))
    info[bins==1] = 0.
    return np.stack((info,add(mass*mass),bins,largest,add(oracle),paired,
                     add(maximum(atom))),axis=1)


def syntax(words, companion):
    anchor = collections.Counter(t for t in companion if t<192)
    rows = []
    for v in words:
        f = collections.Counter(t for t in v if t<192)
        pairs = [(i,j) for i,j in zip(v,v[1:]) if i < 192 and j < 192]
        hist = list(f.values())
        rows.append([sum(hist)/32, len(pairs)/31, sum(i==j for i,j in pairs)/31,
                     len(f)/32, hist.count(1)/32,sum(n>=4 for n in hist)/8,
                     max(hist,default=0)/32, sum(x*x for x in hist)/1024,
                     sum(x*x*x for x in hist)/32768,
                     sum(i//12==j//12 for i,j in pairs)/31,
                     sum(i%12==j%12 for i,j in pairs)/31,
                     sum((f & anchor).values())/32])
    return np.array(rows)


def features(words,anchor,bank,p,y):
    q = predict(bank,[audit.ZERO,anchor,*words])
    p = p/p.sum()
    w = p/p.max()
    w /= math.fsum(w)
    vals = [summaries(q,y,w,j) for j in (False,True)]
    data = [syntax(words,anchor)]
    for z in vals:
        scaled = z/[6.,1.,64.,1.,1.,1.,1.]
        data.extend((scaled[2:],scaled[np.zeros(len(words),int)]))
    mode = np.asarray([x[2] for x in bank])
    mean = p@q[:,2:]
    variance = (p@np.square(q[:,2:].astype(float))-mean**2).clip(min=0.)
    prior = np.asarray([np.log2(1./(p@p))/8,p.max(),p@mode])
    data.extend((mean/32, np.sqrt(variance)/16, np.tile(prior,(len(words),1))))
    x = np.column_stack(data).astype("f")
    gains = np.column_stack([z[2:,6]-z[0,6] for z in vals])
    return x,gains,vals[0][2:,0],q[:,2:]


def more(offers,feat,hits,p,step):
    x,g,ent,q = feat
    parents = []
    for score in (ent,*g.T):
        v = score.round(12)
        parents.append(sorted(range(len(score)),key=lambda j:(v[j],j),
                              reverse=True)[:2])
    order = np.array(parents).T.ravel()
    rng = np.random.default_rng(973104+step)
    m = p@hits[:,:192]
    variance = (m*(1.-m)).clip(min=0)+.0001
    out = []
    for t,site in enumerate(rng.choice(192,size=96,p=variance/variance.sum())):
        v = list(offers[order[t%6]])
        j = int(rng.integers(32))
        if rng.integers(2):
            v = [int(site) if token == v[j] else token for token in v]
        else:
            for k in range(j,min(j+int(rng.integers(1,9)),32)):
                v[k] = int(site)
        out.append(v)
    return out


def choose(feat,step,weights,log):
    x,g,ent,q = feat
    a = torch.from_numpy(x)
    with torch.no_grad():
        for k in (0,2,4):
            a = F.linear(a,weights[f"net.{k}.weight"],weights[f"net.{k}.bias"])
            if k != 4:
                a = F.silu(a)
    horizon = int(step < 15)
    utility = (a/5).numpy()[:,horizon].astype("<f8")
    same(sha(utility.tobytes()), log["values"], "all neural scores")
    primary,secondary = utility.round(12),ent.round(12)
    order = sorted(range(len(x)),key=lambda j:(-primary[j], -secondary[j], j))
    best = order[0]
    same((best,float(utility[best]),float(utility[order[1]])),
         (log["pick"],log["score"],log["second"]), "chosen rank")
    np.testing.assert_allclose([ent[best],ent.max(),*g[best]],
                               [log["entropy"],log["best_entropy"],*log["plan"]],
                               atol=2e-12,rtol=0)
    return best


def replay(h, law, early, state):
    record = []
    fixed = audit.schedules(h)
    for j,z in enumerate(early["log"]):
        d = z["decision"]
        step = 8+j
        prior = early["paid"][:step]
        norm,flip,old = calibrated(prior)
        require(not flip and h == 100 and law in audit.KINDS[:2],"subset")
        bank,mass,stats = pooled.bank(norm,fast=True)
        check_bank(norm,bank,mass,stats,True)
        if old:
            bank.append(audit.OLD)
            mass = [w/2 for w in mass]+[.5]
        same((sha(bank),sha(mass),stats),(d["bank"],d["weights"],d["stats"]),"sampling")
        p = np.asarray(mass, float)
        p /= p.sum()
        hits = table(map(mask,bank))
        words = menu(step,fixed["passive"][j],fixed["coded"][j],bank,p)
        winner, native = probe.propose(bank,p,words)
        same(native,d["native"],"bounded entropy replay")
        words.append(winner)
        anchor = fixed["coded"][j+1] if j<7 else audit.ZERO
        questions = np.random.default_rng(793310+step).integers(192,size=(16,48))
        y = predict(bank,questions)
        a = features(words,anchor,bank,p,y)
        extra = more(words,a,hits,p,step)
        same(sha(words+extra), d["menu"], "all common words")
        b = features(extra,anchor,bank,p,y)
        common = tuple(np.concatenate(t,axis=int(i==3)) for i,t in enumerate(zip(a,b)))
        first = choose(common,step,state,d["common"])
        same((words+extra)[first], d["first"], "winning original")
        replacements = audit.substitutions(d["first"])
        same(sha(replacements),d["edits"],"all replacements")
        refined = features(replacements,anchor,bank,p,y)
        same(sha(common[0].tobytes()+refined[0].tobytes()),d["inputs"],"all 45 features")
        best = choose(refined,step,state,d["final"])
        selected = replacements[best]
        same(selected,d["question"],"purchase")
        counts = np.bincount(refined[3][:,best],weights=p,minlength=33)
        same(counts.tolist(),d["expected"],"weighted predictions")
        record.append(dict(prefix=sha(prior), atoms=len(bank), menu_pick=first, edit_pick=best,
                           changed=selected != d["first"], score=sha(d["final"])))
    return record


def run(local=False):
    state = tensor_state()
    if local:
        paths = {k:json.loads((audit.LOCAL/f"measure-100-{k}-credit-16.json").read_bytes())
                 for k in audit.KINDS[:2]}
    else:
        data = audit.archive(audit.ROOT/"market-100.xz.b64")
        paths = {c["kind"]:c["paths"]["credit"]["before"] for c in data
                 if c["kind"] in audit.KINDS[:2]}
    same(sorted(paths), sorted(audit.KINDS[:2]), "sample coverage")
    return {k:replay(100,k,early,state) for k,early in paths.items()}


if __name__ == "__main__":
    print(json.dumps(run("--local" in sys.argv), sort_keys=True, indent=2, allow_nan=False))
