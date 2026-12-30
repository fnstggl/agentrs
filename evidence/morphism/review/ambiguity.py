"""Four more reset probes. Public 12-reply prefixes only, no realized rescue outcomes."""
import base64
from collections import Counter, defaultdict
from itertools import combinations
import json
import lzma
from pathlib import Path

import numpy as np
from morphism.review import reader as r

check = r.check
TOTAL = 4**9


def prefixes():
    for h in range(8):
        blob = base64.b64decode(Path(f'morphism/panel-{h}.xz.b64').read_bytes())
        lines = lzma.decompress(blob).splitlines()
        check(len(lines)==64,'group size')
        for i in range(16):
            for j in range(2):
                item = json.loads(lines[4*i+j])
                check((item['group'],item['case'],item['kind'])==(h,i,r.KINDS[j]),'unit')
                yield (h,i,j),item['base'],item['paid'][:12]


def orientations(g):
    for a in range(4):
        forward = r.path(g,[a]*len(g))
        if forward[-1] or len(set(forward))!=len(g):
            continue
        if any(b!=a and all(g[g[s][a]][b]==s for s in range(len(g))) for b in range(4)):
            yield a


def decode(base,raw):
    n = len(base['graph'])
    y = base['labels']+([raw[-1]] if raw[-1]!=4 else [])
    g = [list(raw[i:i+4]) for i in range(0,len(y)*4,4)]
    return g,y


def valid(base,g,y,axes):
    # Raw candidates already enforce adjacency or a two-incoming copy.
    old = base['graph']
    n = len(old)
    diffs = [(u,a) for u,row in enumerate(old) for a,v in enumerate(row) if g[u][a]!=v]
    check(len(diffs)==2 and diffs[0][0]!=diffs[1][0],'two bindings')
    usable = axes-{a for u,a in diffs}
    if not usable:
        return False
    if len(g)>n:
        def donors():
            for s,row in enumerate(old):
                if y[s]!=y[n] or not any(u!=s and old[u][a]!=s for u,a in diffs):
                    continue
                edits = [j for j,v in enumerate(row) if g[n][j]!=v]
                if len(edits)==1 and usable-{edits[0]}:
                    b = edits[0]
                    if y[g[n][b]]!=y[row[b]]:
                        yield s
        if next(donors(),None) is None:
            return False
    if not r.minimal(g,y) or r.hits(old,y,g,y,6)>4096-226:
        return False
    for s,a in diffs:
        cut = [row[:] for row in g]
        cut[s][a] = old[s][a]
        if r.hits(cut,y,g,y,6)>4096-62:
            return False
    return len(g)>n or not r.shortcut(old,g)


def support(base,data,raw):
    check([len(w) for w,y in data]==[5]*8+[6]*4,'prefix')
    check(all(y[0]==base['labels'][0] for w,y in data),'reset')
    bank,steps = r.filter_bank(base,raw,data)
    axes = set(orientations(base['graph']))
    models = []
    keep = r.matches(base['graph'],r.refit(base['graph'],data),data)
    if keep:
        g,y = base['graph'],base['labels']
        check(r.matches(g,y,data) and len({s for w,v in data for s in r.path(g,w)})==len(g),
              'other base relabel')
        models.append((g,y))
    for script in sorted(set(map(bytes,bank))):
        graph,labels = decode(base,script)
        if valid(base,graph,labels,axes):
            check(r.matches(graph,labels,data),'paid response')
            models.append((graph,labels))
    check(models,'empty support')
    return models,keep,steps


def signatures(models):
    # One column per lexicographic word. Pack all six successive lamps in 12 bits.
    n,m = len(models),max(len(g) for g,y in models)
    table = np.zeros([n,m,4],np.uint8)
    lamps = np.zeros([n,m],np.uint16)
    for j,(g,y) in enumerate(models):
        table[j,:len(g)] = g
        lamps[j,:len(g)] = y
    ids = np.arange(n)[:,None]
    state = np.zeros([n,1],np.uint8)
    code = np.zeros([n,1],np.uint16)
    for _ in range(6):
        state = table[ids,state].reshape(n,-1)
        code = (np.repeat(code,4,1)<<2)+lamps[ids,state]
    return code


def collision(x):
    # Expected posterior size times the number of prior machines.
    n,m = x.shape
    if n<=10:
        cost = np.zeros(m,np.int32)
        for j in range(n):
            cost += (x[j+1:]==x[j]).sum(0,dtype=np.int32)
        return cost*2+n
    ordered = np.sort(x.T.copy(),axis=1)
    changed = np.ones_like(ordered,dtype=bool)
    changed[:,1:] = ordered[:,1:]!=ordered[:,:-1]
    starts = np.flatnonzero(changed)
    lengths = np.diff(starts,append=x.size)
    return np.bincount(starts//n,weights=lengths**2,minlength=m).astype(np.int32)


def word(i):
    return [(i//4**j)%4 for j in range(5,-1,-1)]


def complete(g,y,paid,remaining):
    # After identification, use spare questions to cover unseen nonzero lamps.
    rows = list(paid)
    used = {tuple(w) for w,z in paid}
    while remaining:
        missing = {s for s,v in enumerate(y) if v} - {s for w,z in rows for s in r.path(g,w)}
        if not missing:
            break
        best,score = None,0
        for j in range(4096):
            w = word(j)
            if tuple(w) in used:
                continue
            hits = len(missing.intersection(r.path(g,w)))
            if hits>score:
                best,score = w,hits
                if hits==len(missing):
                    break
        if best is None:
            break
        used.add(tuple(best))
        rows.append([best,r.observe(g,y,best)])
        remaining -= 1
    return rows


def greedy(x,models,paid,remaining=4):
    if len(x)==1 or not remaining:
        g,y = models[0]
        rows = complete(g,y,paid,remaining)
        head = r.refit(g,rows)
        errors = 0
        exact = 0
        for h,z in models:
            errors += TOTAL-r.hits(g,head,h,z)
            exact += int(r.split(g,head,h,z) is None)
        check(exact<=1,'signature collision')
        return Counter(leaves=1,exact=exact,miss=errors)
    j = int(collision(x).argmin())
    groups = defaultdict(list)
    for i,c in enumerate(x[:,j]):
        groups[int(c)].append(i)
    check(len(groups)>1,'no separating probe')
    chosen = word(j)
    check(all(w!=chosen for w,y in paid),'repeat query')
    out = Counter()
    for ix in groups.values():
        subset = [models[i] for i in ix]
        obs = r.observe(*subset[0],chosen)
        out.update(greedy(x[ix],subset,paid+[[chosen,obs]],remaining-1))
    return out


def propose(diff):
    # Integer weight search only. Every certificate is checked separately below.
    weights = np.zeros(len(diff),int)
    costs = np.zeros(len(diff),int)
    cover = np.zeros(diff.shape[1],int)
    record,best = 0,None
    for n in range(1,4097):
        i = int(costs.argmin())
        weights[i] += 1
        cover += diff[i]
        q = int(cover.argmax())
        costs += diff[:,q]
        left = n-4*int(cover[q])
        if left>0:
            bound = int(np.searchsorted(np.cumsum(np.sort(weights)[::-1]),left))+1
            if bound>record:
                record,best = bound,weights.copy()
    return best


def certify(models,x,pairs):
    check(len({i for i,w in pairs})==len(pairs) and all(0<i<len(x) and w>0
          and type(w) is int for i,w in pairs),'certificate')
    cover = np.zeros(4096,dtype=np.int64)
    for i,w in pairs:
        cover += (x[i]!=x[0])*w
    total = sum(w for i,w in pairs)
    greatest = int(cover.max())
    left = total-4*greatest
    check(left>0,'weight bound')
    k = 0
    for w in sorted((w for i,w in pairs),reverse=True):
        k += 1
        left -= w
        if left<=0:
            break
    # Every pair among these alternatives also disagrees at the evaluation horizon.
    refs = [0]+[i for i,w in pairs]
    least = min(TOTAL-r.hits(*models[i],*models[j]) for i,j in combinations(refs,2))
    check(least>0,'terminal separation')
    return dict(weight=total,exposed=greatest,changed_left=k,
                min_terminal_distance=least,miss_lower=((k+1)*least+1)//2)


def unit(base,data,raw):
    models,keep,steps = support(base,data,raw)
    x = signatures(models)
    check(len(set(map(bytes,x)))==len(models),'whole-horizon collision')
    outcome = greedy(x,models,data)
    cert = None
    if keep:
        weights = propose(x[1:]!=x[0])
        if weights is not None:
            pairs = [[i+1,int(w)] for i,w in enumerate(weights) if w]
            cert = dict(pairs=pairs,**certify(models,x,pairs))
    return dict(n=len(x),base=keep,steps=steps,**outcome),cert


def audit():
    last = None
    records,open_rows,proofs = [],[],[]
    cases = Counter()
    for uid,base,data in prefixes():
        if base!=last:
            bank,last = r.script_bank(base),base
        row,proof = unit(base,data,bank)
        records.append([uid,r.sha([base,data]),row])
        n = row['n']
        cases.update(prefixes=1,models=n,base=int(row['base']),single=int(n==1),
                     filter_steps=row['steps'],leaves=row['leaves'],fitted_exact=row['exact'],
                     unanimous=int(row['leaves']==n),full_six=4096*n)
        if row['leaves']!=n or row['exact']!=n:
            open_rows.append([uid,n,row['leaves'],row['exact']])
        if proof:
            proofs.append(dict(unit=uid,models=n,**proof))
    check(len(records)==256,'cohort')
    def mean(field,factor=1):
        return sum(v[field]/v['n'] for uid,sha,v in records)/len(records)/factor
    def ceiling(field,factor=1):
        return 1-sum(p[field]/p['models'] for p in proofs)/len(records)/factor
    return dict(prefix_sha=r.sha(records),counts=cases,unresolved=open_rows,proofs=proofs,
                greedy=dict(identified=mean('leaves'),exact=mean('exact'),q=1-mean('miss',TOTAL)),
                upper=dict(exact=ceiling('changed_left'),q=ceiling('miss_lower',TOTAL)))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
