"""Independent reconstruction of bounded switch search, physical draws and deployments."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb
from random import Random
from pathlib import Path
import base64
import json
import lzma
import numpy as np

if __package__:
    from . import conditional_review as c
else:
    import conditional_review as c

d = c.d
r = d.r
check = d.check
ARMS = ('learned','ordered','quick','quick_ordered','reverse_order','zero','analytic','flat','shuffle')
EXTRA = ('pool','mean','random')


@lru_cache(None)
def assignments(m,q):
    # Inclusion-exclusion for m ordered weights in [1,8] summing to q.
    if m==0:
        return int(q==0)
    if not m<=q<=8*m:
        return 0
    return sum((-1)**j*comb(m,j)*comb(q-8*j-1,m-1) for j in range(1+(q-m)//8))


@lru_cache(8192)
def capacities(size,q):
    return tuple(comb(size,i)*assignments(i,q) if i<=size else 0 for i in range(9))


@lru_cache(16384)
def tails(profile_sizes):
    # Polynomial in occupied slots, truncated to total degree 8.
    if not profile_sizes:
        return (1,)+(0,)*8
    coeff = capacities(*profile_sizes[0])
    suffix = tails(profile_sizes[1:])
    return tuple(sum(coeff[i]*suffix[m-i] for i in range(1,m+1)) for m in range(9))


def sizes(parts):
    return tuple((len(ids),q) for ids,q in parts)


def denominator_rows(y):
    # A switch denominator is at most 64. Distinct numerators never round
    # to the same division, so the map is invertible on its image.
    for denom in range(8,65):
        valid = {round(1000*v/denom):v for v in range(denom+1)}
        if all(q in valid for q in y):
            yield denom,[valid[q] for q in y]


def signatures(x,p,ordered):
    by = {}
    for j,column in enumerate(x.T):
        by.setdefault(tuple(column),[]).append(j)
    groups = list(by.values())
    if not ordered:
        groups.sort(key=lambda ids:-p[ids].sum())
    order = list(range(x.shape[1])) if ordered else [v for ids in groups for v in ids]
    return tuple(tuple(g) for g in groups),order


def reduce_node(available,goal,eq,space):
    # Residual equalities, intersected with still unassigned signatures.
    for subset,b in eq:
        if not 0<=b<=goal:
            return
        if b==0:
            available &= ~subset
        elif b==goal:
            available &= subset
    if not available:
        return
    distinct = {available:goal}
    for mask,b in eq:
        if b:
            mask &= available
            if not mask or distinct.setdefault(mask,b)!=b:
                return
    rows = sorted(distinct.items(),key=lambda item:(item[0].bit_count(),item[1]))
    # Disjoint occupied rows force nonoverlapping contributions. A strict
    # inclusion yields a valid difference equality for the next branch.
    candidate,value = rows[0]
    excluded = 0
    room = space
    for i,(a,ya) in enumerate(rows):
        if excluded&a==0:
            excluded |= a
            room -= (ya+7)//8
            if room<0:
                return
        if candidate.bit_count()==1:
            continue
        for b,yb in rows[i+1:]:
            if a&b!=a:
                continue
            if yb<ya:
                return
            delta = b^a
            if ya==yb:
                return rows,available^delta,0,0
            if delta.bit_count()<candidate.bit_count():
                candidate,value = delta,yb-ya
    return rows,available,candidate,value


def search(matrix,meter,groups,budget,limit=2048):
    mask = (1<<len(groups))-1
    rows = [sum(1<<j for j,g in enumerate(groups) if row[g[0]]) for row in matrix]
    stack = []
    for denom,rhs in denominator_rows(meter):
        eq = [(mask,denom)]
        for a,b in zip(rows,rhs):
            eq.extend([(a,b),(mask^a,denom-b)])
        stack.append((mask,denom,8,eq,()))
    stack.reverse()
    found,n = [],0
    while stack:
        if n==budget:
            return sorted(found),n,True
        available,goal,space,eq,picks = stack.pop()
        n += 1
        if goal<0 or goal>8*space:
            continue
        if not goal:
            if any(b for a,b in eq):
                continue
            parts = tuple(sorted(picks))
            multiplicity = tails(sizes(parts))[8]
            if multiplicity:
                if len(found)==limit:
                    return sorted(found),n,True
                found.append((parts,multiplicity))
            continue
        result = reduce_node(available,goal,eq,space)
        if result is None:
            continue
        eq,available,candidate,value = result
        if not candidate:
            stack.append((available,goal,space,eq,picks))
            continue
        slot = candidate.bit_length()-1
        chosen = 1<<slot
        high = 8*len(groups[slot])
        if chosen==candidate:
            if high<value:
                continue
            allowed = (value,)
        else:
            high = min([high,value]+[b for a,b in eq if a&chosen])
            allowed = range(high,-1,-1)
        for q in allowed:
            neweq = [(a,b-q if chosen&a else b) for a,b in eq] if q else eq
            added = ((groups[slot],q),) if q else ()
            stack.append((available^chosen,goal-q,space-(q+7)//8,neweq,picks+added))
    return sorted(found),n,False


def categorical(rng,masses):
    u = rng.randrange(sum(masses))
    for i,w in enumerate(masses):
        if u<w:
            return i
        u -= w
    raise ValueError('empty choice')


def draws(population,number,seed):
    rng = Random(seed)
    masses = [w for _,w in population]
    result = []
    for _ in range(number):
        parts,multiplicity = population[categorical(rng,masses)]
        dims = sizes(parts)
        check(tails(dims)[8]==multiplicity,'multiplicity')
        selected = []
        for j,(ids,q) in enumerate(parts):
            room = 8-len(selected)
            counts = capacities(len(ids),q)
            rest = tails(dims[j+1:])
            m = categorical(rng,[counts[i]*rest[room-i] for i in range(room+1)])
            chosen = sorted(rng.sample(ids,m))
            for remaining,atom in zip(range(m-1,-1,-1),chosen):
                gain = categorical(rng,[0]+[assignments(remaining,q-w) for w in range(1,9)])
                selected.append((atom,gain))
                q -= gain
            check(q==0,'weight total')
        check(len(selected)==len(dict(selected))==8,'distinct elements')
        result.append(tuple(sorted(selected)))
    return result


def responses(worlds,matrix):
    atoms,gains = np.asarray(worlds,dtype=np.int64).transpose(2,1,0)
    total = sum(matrix[:,idx].T*w[:,None] for idx,w in zip(atoms,gains))
    return np.rint(total*1000/gains.sum(0)[:,None]).astype(int)


def meter_law(spec,matrix,meter):
    check(len(spec)==len(dict(spec))==8 and all(type(a) is type(w) is int and
          0<=a<468 and 1<=w<=8 for a,w in spec),'physical form')
    check(np.array_equal(responses([spec],matrix)[0],meter),'physical feasibility')


@lru_cache(128)
def rank(population,groups):
    # Reproduce the two discrete streams. Searchsorted computes interval
    # counts per command directly on sorted predictions.
    worlds = draws(population,512,71803)
    options = draws(population,256,21947)
    ref = d.public()[0][:,:468].astype(float)
    truth = responses(worlds,ref)
    initial = responses(options,ref)
    bounds = np.arange(1001)
    weights = []
    for col in np.sort(truth,axis=0).T:
        weights.append(np.searchsorted(col,bounds+21)-np.searchsorted(col,bounds-20))
    weight = np.asarray(weights)
    def score(matrix):
        return weight[np.arange(128),matrix].sum(axis=1)
    start = score(initial)
    best = int(start.argmax())
    center = int(np.square(initial-truth.mean(0)).sum(1).argmin())
    current = list(options[best])
    utility = int(start[best])
    compatible = {idx:g for g in groups for idx in g}
    examined,changes = 0,0
    for _ in range(3):
        previous = changes
        for pos in range(8):
            atom,w = current[pos]
            alternatives = [j for j in compatible[atom] if j not in dict(current)][:2048-examined]
            if not alternatives:
                continue
            examined += len(alternatives)
            hypotheses = [current[:pos]+[(j,w)]+current[pos+1:] for j in alternatives]
            values = score(responses(hypotheses,ref))
            ix = int(values.argmax())
            if values[ix]>utility:
                current,utility = hypotheses[ix],int(values[ix])
                changes += 1
        if previous==changes:
            break
    quadrature = [int(start[best]),utility,int(start[center]),int(start[0]),int(weight.max(1).sum())]
    spec = [sorted(current),options[best],options[center],options[0]]
    return dict(quadrature=quadrature,changes=changes,substitutes=examined),[
        [list(term) for term in law] for law in spec],worlds+options


def recover(x,y,p,arm):
    size = len(y)
    budget = 9000 if arm.startswith('quick') else 90000
    info = dict(limit=budget,words=57*size)
    if max(abs(x[:,-1]-y))<=.000501:
        return dict(info,method='static'),None,None
    matrix = x[:,:468].astype(np.int64)
    meter = np.rint(y*1000).astype(int)
    groups,order = signatures(matrix,p,arm in ('ordered','quick_ordered'))
    population,count,capped = search(matrix,meter,groups,budget)
    check(len(population)==len(set(population)),'duplicate profiles')
    info.update(method='conditional',order=r.sha(order),population=r.sha(population),
                capped=capped,branches=count,profiles=len(population),worlds=sum(w for a,w in population))
    info['words'] += size*count
    if not population:
        return info,None,population
    extra,specs,worldset = rank(tuple(population),tuple(sorted(groups)))
    check(np.all(responses(worldset,matrix)==meter),'sampling feasibility')
    for spec in specs:
        meter_law(spec,matrix,meter)
    info.update(extra,method='physical')
    info['words'] += 768*(size+128)+size+128*extra['substitutes']
    return info,specs,population


def inspect_search(row,q,nets):
    h,k = row['group'],row['kind']
    check((h,k,r.sha(row['paid']))==(q['group'],q['kind'],q['paid']),'provenance')
    arms,charges = {},Counter()
    summary = Counter()
    details = {}
    for n in (16,32):
        suffix = '' if n==16 else '32'
        populations,predictions = {},{}
        for arm in ARMS:
            base = 'live' if arm in ARMS[:4] else arm
            key = arm+suffix
            if base not in predictions:
                predictions[base] = c.posterior(row,nets,n,base)
            x,y,p,old = predictions[base]
            info,specs,seen = recover(x,y,p,arm)
            check(info['words']<=4000000,'search cap')
            info['words'] += 569*(2*n+384)+364*(n+128)
            info['posterior'] = sha256(p.tobytes()).hexdigest()
            recorded = {a:b for a,b in q['costs'][key].items() if a!='cpu'}
            check(info==recorded,f'search counters {h} {k} {key} {info} {recorded}')
            charges[arm] += info['words']
            if specs is None:
                fallback = c.project(x,y,p,'conditional')
                specs = [fallback]*4
            arms[key] = specs[0]
            if arm=='learned':
                for tag,spec in zip(EXTRA,specs[1:]):
                    arms[tag+suffix] = spec
            summary[info['method']] += 1
            summary['visits'] += info.get('branches',0)
            summary['censored'] += int(info.get('capped',False))
            if k=='snap':
                populations[arm] = (seen,info['capped'])
        if k=='snap':
            details[n] = compare(populations,r.device(h,k)[0],arms,suffix,row['paid'][:n])
    check(arms==q['specs'],'selected law')
    check(set(q['costs'])=={a+s for a in ARMS for s in ('','32')},'competitors')
    high = max(charges.values())+row['trace'][-1]['cost']
    check(high<=10_000_000,'work cap')
    return summary,details,high


def compare(populations,truth,arms,suffix,paid):
    values = d.f.values([w for w,_ in paid])[:,:468]
    sig,_ = signatures(values,None,True)
    lookup = {atom:ids for ids in sig for atom in ids}
    witness = Counter()
    for j,w in truth:
        witness[lookup[j]] += w
    real = tuple(sorted(witness.items()))
    union = set().union(*(set(pool) for pool,flag in populations.values()))
    report = {}
    for key,(pool,censored) in populations.items():
        genuine = any(a==real for a,w in pool)
        if not censored:
            check(set(pool)==union and genuine,'complete inventory')
        report[key] = dict(censored=censored,actual=genuine,profiles=len(pool),missed=len(union)-len(pool))
    if populations['learned'][0]==populations['ordered'][0]:
        check(arms['learned'+suffix]==arms['ordered'+suffix],'canonical equality')
    return report


def inputs():
    stream = lzma.decompress(base64.b64decode(Path('rheology/posterior.xz.b64').read_bytes().strip(),
                                            validate=True))
    trials = list(map(json.loads,stream.splitlines()))
    old = d.archive('live')[0]
    check(len(old)==len(trials),'count')
    return list(zip(old,trials)),sha256(stream).hexdigest()


def audit():
    paired,digest = inputs()
    stats,details,highest = Counter(),{},0
    for idx,(row,q) in enumerate(paired):
        if idx%4==0:
            nets = c.n.networks(row['group'])
        tally,detail,high = inspect_search(row,q,nets)
        highest = max(highest,high)
        stats.update(tally)
        if detail:
            details[row['group']] = detail
    return dict(source=digest,stats=stats,detail=details,highest=highest)



def deployment(row,q):
    h,k = row['group'],row['kind']
    words,labels = zip(*row['paid'])
    paid = d.f.values(words)
    check(tuple(r.readings(r.device(h,k),paid))==labels,'paid values')
    tests = r.goals(h)
    held = d.both(tests)
    truth = r.readings(r.device(h,k),held)
    check(r.sha(row['paid'])==q['paid'] and (h,k)==(q['group'],q['kind']),'pairing')
    target = d.select_register(q['specs']['learned'])
    check(target==q['target'],'cut selection')
    graphs,stats = {},Counter()
    check(set(q['caps'])=={'16','32'},'caps')
    for n in (16,32):
        suffix = '' if n==16 else '32'
        req = q['caps'][str(n)]
        check(req['gold']==truth.tolist(),'gold')
        for arm in (*ARMS,*EXTRA):
            tag = arm+suffix
            graphs[tag] = (q['specs'][tag],'',None)
        if n==16:
            for aux in ('cut','sham','restore'):
                op = aux if aux!='restore' else ''
                graphs[aux] = (q['specs']['learned'],op,target if op else None)
        for field in ('outputs','score','mae'):
            check(set(req[field])==set(graphs),'arm membership')
        reset = d.f.values([[w[-1]] for w in list(words[:n])+tests])
        aliases,unique = {},{}
        for key,(spec,op,selected) in graphs.items():
            out,_ = d.deployment(spec,op,selected,paid[:n],held,reset,labels[:n])
            errors = abs(truth-out[3])
            check(out==req['outputs'][key],'deployed graph')
            check(req['score'][key]==np.count_nonzero(errors<=20)
                  and req['mae'][key]==errors.mean(),'fresh score')
            if out[0] in unique and key!='restore':
                aliases[key] = unique[out[0]]
            else:
                unique.setdefault(out[0],key)
                stats['executed_steps'] += out[4]
            stats['nominal_steps'] += out[4]
            stats['deployments'] += 1
        stats['aliases'] += len(aliases)
        check(req['aliases']==aliases,'alias')
    return stats


def verify_deploy():
    pairs,digest = inputs()
    stats,totals,paired = Counter(),{},{}
    for row,q in pairs:
        stats.update(deployment(row,q))
        for n,req in q['caps'].items():
            totals.setdefault(row['kind']+'_'+n,Counter()).update(req['score'])
            if row['kind']=='snap':
                for key in ('ordered','analytic','zero','flat','shuffle','reverse_order','pool'):
                    delta = req['score']['learned']-req['score'][key]
                    paired.setdefault(n+'_'+key,[]).append(delta)
    return dict(source=digest,stats=stats,totals=totals,switch_differences=paired)


if __name__=='__main__':
    print(json.dumps(dict(search=audit(),deployment=verify_deploy()),sort_keys=True))
