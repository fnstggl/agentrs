"""Independent retrospective reader for the D09 development screen.

From evidence/ run python -m revise.verify FILE.jsonl [--manifest FILE.json].
No solver, compiler, learner or production interpreter imports. Reconstruct
public events and prices from the hosts, execute serialized graphs, fit fresh
two-bin heads and report two additional endpoints. The excluded count omits
all 32 paid settings at both caps. The novel count omits every setting equal
on the true relevant inputs to any setting paid by the scored cap. It is
a judge-only diagnostic of extrapolation. A zero denominator is untested.
A manifest checks named membership, not its prior registration. This cannot
detect omitted private interactions, hidden training or within-run peeking
without divergent matched prefixes. It never issues a promotion.
"""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(text):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), 'duplicate JSON key')
        return d
    return json.loads(text, object_pairs_hook=unique)


def integer(x):
    require(type(x) is int and -2**31 <= x < 2**31, 'integer operand')
    return x


def decode(raw):
    require(type(raw) is str and 0 < len(raw) <= 1_000_000, 'invalid graph bytes')
    obj = parse(raw)
    require(type(obj) is dict and set(obj) == {'initial','nodes','out'}, 'graph fields')
    regs, nodes, out = obj['initial'], obj['nodes'], integer(obj['out'])
    require(type(regs) is list and len(regs) <= 32, 'register cap')
    require(type(nodes) is list and 0 <= out < len(nodes) <= 256, 'node cap')
    writes, types = set(), []
    # Operand types are literal, register, Boolean node, integer node.
    signature = {'input':'', 'read':'r', 'write':'ri', 'constant':'l',
                 'compare':'ii', 'combine':'ii', 'select':'bii', 'affine':'ill'}
    for node in nodes:
        require(type(node) is list and node and type(node[0]) is str
                and node[0] in signature, 'unsupported operation')
        op = node[0]
        require(len(node)-1 == len(signature[op]), 'operation arity')
        for spec, a in zip(signature[op], node[1:]):
            integer(a)
            if spec == 'r':
                require(0 <= a < len(regs), 'register index')
            if spec in 'bi':
                require(0 <= a < len(types) and types[a] == spec, 'graph dependency')
        if op == 'write':
            require(node[1] not in writes, 'duplicate write')
            writes.add(node[1])
        types.append({'write':'-', 'compare':'b'}.get(op, 'i'))
    require(types[out] == 'i', 'non-numeric output')
    return [integer(x) for x in regs], nodes, out


@lru_cache(maxsize=4096)
def execute(raw, words):
    """Run all independent traces in lockstep. A write is visible next tick."""
    start, code, result = decode(raw)
    order = sorted(range(len(words)), key=lambda j: -len(words[j]))
    n = len(order)
    require(n and 1 <= len(words[order[-1]]) <= len(words[order[0]]) <= 4096, 'trace size')
    streams = np.zeros((len(words[order[0]]), n), dtype=np.int64)
    for j, i in enumerate(order):
        streams[:len(words[i]), j] = words[i]
    cells = [np.int64(t) for t in start]
    replies = np.zeros(n, dtype=np.int64)
    for tick, values in enumerate(streams, 1):
        old = [v[:n] if isinstance(v, np.ndarray) else v for v in cells]
        cells = old.copy()
        stack = []
        for node in code:
            op = node[0]
            if op == 'input':
                x = values[:n]
            elif op == 'constant':
                x = np.int64(node[1])
            elif op == 'read':
                x = old[node[1]]
            elif op == 'write':
                cells[node[1]] = stack[node[2]]
                x = None
            elif op == 'compare':
                x = stack[node[1]] == stack[node[2]]
            elif op == 'select':
                x = np.where(stack[node[1]], stack[node[2]], stack[node[3]])
                if x.ndim == 0:
                    x = x[()]
            else:
                x = (stack[node[1]] + stack[node[2]] if op == 'combine'
                     else stack[node[1]] * node[2] + node[3])
                require(np.min(x) >= -2**31 and np.max(x) < 2**31, 'overflow')
            stack.append(x)
        k = n
        while n and len(words[order[n-1]]) == tick:
            n -= 1
        z = stack[result]
        replies[order[n:k]] = z[n:k] if isinstance(z, np.ndarray) else z
    require(np.all((replies == 0) | (replies == 1)), 'not a binary feature')
    replies.flags.writeable = False
    return replies


@lru_cache(maxsize=64)
def corpus(domain, kind, seed):
    if domain == 'doc':
        from work import document
        require(type(kind) is int and 0 <= kind <= 17, 'document kind')
        # Recreate signed public operations independently of the learner.
        def word(i):
            edits = [3+2*j for j in range(6) if i & (1 << j)]
            return tuple(edits + [0]*(9-len(edits)) + [15])
        train = tuple(word(i) for i in range(64))
        goals = tuple(document.fresh(i, seed, 1-seed%2) for i in range(64))
        replies = np.array([document.buy(kind, w) for w in train])
        truth = np.array([document.render(kind, w) for w in goals])
        first = [9*j for j in range(8)]
    else:
        from . import host
        require(domain == 'event' and kind in host.KINDS, 'event kind')
        x, truth, first = host.episode(kind, seed)
        require(x.shape == (1024,10) and np.all((x == 0) | (x == 1)), 'event shape')
        train = goals = tuple(tuple(map(int, w)) for w in x)
        require(len(set(train)) == 1024, 'event vocabulary')
        replies = np.asarray(truth)
        first = list(map(int, first))
    require(len(first) == 8, 'prefix length')
    return train, goals, replies, truth, first


def orbit_bound(kind, seed=200):
    """Judge only. Upper bound on perfect identification given 16 purchases.

    Assume a uniform random permutation of a fixed device, independent of
    commissioning. Hold the first eight public queries fixed. Even knowing
    the device kind, the best single split at query 9 leaves only 7 bits in
    each branch. A success here means every setting is correct. This is not
    a limit on mean accuracy or on any particular finite test sample.
    """
    from .host import episode
    x, truth, first = episode(kind, seed)
    weights = 1 << np.arange(9,-1,-1)
    require(np.array_equal(x @ weights, np.arange(1024)), 'event row encoding')
    moves = []
    for j in range(1,10):
        cols = list(range(10))
        cols[0], cols[j] = cols[j], cols[0]
        moves.append(x[:,cols] @ weights)
    # Transpositions with index zero generate every column permutation.
    orbit, keys = [truth], {truth.tobytes()}
    for f in orbit:
        for idx in moves:
            g = f[idx]
            if g.tobytes() not in keys:
                keys.add(g.tobytes())
                orbit.append(g)
    table = np.stack(orbit)
    _, codes, sizes = np.unique(table[:,first], axis=0, return_inverse=True, return_counts=True)
    limit = 0
    for i, n in enumerate(sizes):
        hits = table[codes.reshape(-1)==i].sum(0,dtype=int)
        limit += int((np.minimum(128,hits)+np.minimum(128,n-hits)).max())
    # Hamming distances are permutation-invariant, so a single row suffices.
    dmin = int((table[1:] != truth).sum(1).min())
    return dict(functions=len(orbit), prefix_sizes=sorted(map(int,sizes)),
                perfect_at_most=limit, min_distance=dmin)


def novel_masks(truth, ids):
    """Recover relevant bits by exhaustive host perturbation after deployment.

    Both interfaces assign a bit vector to a canonical row index. For event
    the most significant bit comes first. For document it comes last. Index
    XOR therefore works under either convention. E.g. an unbought event with
    different nuisance fields might have a previously observed relevant cell.
    """
    ix = np.arange(len(truth))
    mask = sum(1<<j for j in range(len(truth).bit_length()-1)
               if np.any(truth != truth[ix ^ (1<<j)]))
    cell = ix & mask
    return {n: ~np.isin(cell,cell[ids[:n]]) for n in (16,32)}


def measure(raw, train, goals, ids, y, truth, cap, novel):
    idx = ids[:cap]
    z = execute(raw, train)[idx]
    # Signed vote > 0. Ties and unseen bins map to zero.
    vote = np.bincount(z, weights=2*np.array(y[:cap])-1, minlength=2)
    good = (vote[execute(raw, goals)] > 0) == truth
    full = int(good.sum())
    return full, full - int(good[ids].sum()), int(good[novel].sum())


def audit(rows, expected=None, arms=None):
    """Expected is an explicit list of [domain, kind, seed, policy] keys."""
    seen, action, frozen, sums = set(), {}, {}, {}
    manifest = expected is not None and arms is not None
    if expected is not None:
        want = set(map(tuple, expected))
        require(len(want) == len(expected), 'duplicate manifest unit')
    if arms is not None:
        require(len(set(arms)) == len(arms), 'duplicate manifest arm')
    for row in rows:
        d,k,s,p = key = tuple(row[field] for field in ('domain','kind','seed','policy'))
        require(d in ('doc','event') and type(s) is int and type(p) is str and p, 'identity')
        require(type(k) is (int if d == 'doc' else str), 'kind type')
        require(key not in seen, 'duplicate unit')
        seen.add(key)
        if expected is not None:
            require(key in want, 'unexpected unit')
        train, goals, replies, truth, first = corpus(d,k,s)
        ids, y = row['ids'], row['y']
        require(type(ids) is list and type(y) is list and len(ids)==len(y)==32, 'event count')
        require(all(type(i) is int and 0 <= i < len(train) for i in ids), 'illegal action')
        require(len(set(ids)) == 32 and ids[:8] == first, 'repeat or wrong commissioning')
        require(all(type(bit) is int and bit in (0,1) for bit in y)
                and y == replies[ids].tolist(), 'host reply mismatch')
        cost = sum(1 + len(train[i]) + 1 for i in ids)
        require(integer(row['units']) == cost == 384, 'purchase charge mismatch')
        history = tuple(zip(ids, y))
        for i in range(8,32):
            token = d,s,p,history[:i]
            require(action.setdefault(token,ids[i]) == ids[i], 'different action on identical prefix')
        graphs, scores = row['graphs'], row['scores']
        require(type(graphs) is dict and type(scores) is dict and graphs, 'arm fields')
        if arms is None:
            arms = set(graphs)
        require(set(graphs) == set(scores) == set(arms), 'missing or extra arm')
        for tag in ('restore','repeat'):
            if tag in graphs:
                require('live' in graphs and graphs[tag] == graphs['live'], tag+' differs from live')
        if 'sham' in graphs:
            require('live' in graphs and all(
                np.array_equal(execute(graphs['sham'], table),execute(graphs['live'], table))
                for table in (train,goals)), 'sham changes the feature')
        if 'trace' in row:
            require(len(row['trace']) == 24 and all(integer(rec[0])==i for rec,i in
                    zip(row['trace'],ids[8:])), 'trace and purchases disagree')
        masks = novel_masks(truth,ids)
        for name, raw in graphs.items():
            pair = scores[name]
            require(type(pair) is list and len(pair)==2, 'expected two score slots')
            late = name.endswith('_32')
            token = d,s,p,name,history[:32 if late else 16]
            require(frozen.setdefault(token,raw) == raw, 'different graph on identical prefix')
            for j,cap in enumerate((16,32)):
                if not j and late:
                    require(pair[j] is None, 'future graph at cap 16')
                    continue
                full, unseen, novel = measure(raw,train,goals,ids,y,truth,cap,masks[cap])
                require(integer(pair[j]) == full, f'{key} {name} at {cap}: expected {full}')
                group = d,k,p,name,cap
                counter = sums.setdefault(group, Counter())
                counter.update(units=1, correct=full, total=len(truth),
                               excluded_correct=unseen, excluded_total=len(truth)-32,
                               novel_correct=novel, novel_total=int(masks[cap].sum()))
    require(seen, 'empty results')
    if expected is not None:
        require(seen == want, 'missing unit')
    return dict(status='recomputed development scores only', manifest=manifest,
                records=len(seen), purchased=32*len(seen), interaction_units=384*len(seen),
                groups=[dict(domain=d,kind=k,policy=p,arm=a,cap=c,**v)
                        for (d,k,p,a,c), v in sorted(sums.items())])


def audit_transfer(rows, source_rows, seeds=range(200,216)):
    """Independently evaluate ASTs and reconstruct donor linkage and purchases.
    No claim of optimal matching, search cost or prevention of data leakage.
    """
    from .host import episode
    kinds = ('scope','rollback')
    arms = ('without','intact','restored','wrong_ports','misleading','deleted','anonymous')
    records = {}
    for donor in source_rows:
        if donor['domain'] == 'event' and donor['policy'] == 'entropy':
            key = donor['kind'],donor['seed']
            require(key not in records,'duplicate donor')
            records[key] = donor
    expected = {(k,s,n,m) for k in kinds for s in seeds for n in (16,32) for m in (16,32)}
    seen, sums = set(), {}
    for row in rows:
        kind, seed = row['kind'], integer(row['seed'])
        n, m = integer(row['donor_cap']), integer(row['n'])
        key = kind, seed, n, m
        require(key in expected and key not in seen, 'unexpected transfer unit')
        seen.add(key)
        arm = 'live' if n == 16 else 'revise_32'
        for tag,k in [('donor',kind), ('mismatch',kinds[1-kinds.index(kind)])]:
            require(row[tag]==records[k,seed]['trees'][arm], 'donor mismatch')
        x, truth, first = episode(kind,seed,recipient='fresh')
        remaining = sorted(set(range(len(x)))-set(first))
        ids = first+np.random.default_rng(65021+seed).permutation(remaining).tolist()[:24]
        paid = ids[:m]
        require(list(map(integer,row['ids'])) == paid and
                list(map(integer,row['y'])) == truth[paid].tolist(), 'transfer observations')
        require(integer(row['units']) == sum(len(x[j])+2 for j in paid), 'transfer cost')
        holdout = np.ones(len(x),dtype=bool)
        holdout[ids] = False
        novel = holdout & novel_masks(truth,ids)[m]
        values = row['scores']
        require(set(values)==set(arms) and values['intact']==values['restored'], 'transfer arms')
        for name,score in values.items():
            if integer(score['errors']) > 0:
                require(score['tree']==values['without']['tree'], 'incorrect fallback')
            z = evaluate_ast(score['tree'],x)
            prediction=np.zeros(len(x),dtype=bool)
            for sign in (False,True):
                obs = truth[paid][z[paid]==sign]
                prediction[z==sign] = (2*int(obs.sum()) > len(obs))
            correct = prediction == truth
            counts = {'right':int(correct[holdout].sum()), 'novel':int(correct[novel].sum()),
                      'novel_total':int(novel.sum())}
            require(all(integer(score[j])==v for j,v in counts.items()), 'bad transfer score')
            sums.setdefault((kind,n,m,name),Counter()).update(total=int(holdout.sum()),**counts)
    require(seen and seen==expected,'missing transfers')
    return [dict(kind=k,donor_cap=n,n=m,arm=a,**v) for (k,n,m,a),v in sorted(sums.items())]


def evaluate_ast(t,x):
    """Separate Boolean semantics for transfer receipts."""
    if type(t) is int:
        require(0 <= t < x.shape[1], 'unknown port')
        return x[:,t].astype(bool)
    require(type(t) is list and t and t[0] in ('!','&','|','^')
            and len(t)==(2 if t[0]=='!' else 3), 'bad AST')
    lhs=evaluate_ast(t[1],x)
    if t[0]=='!':
        return ~lhs
    rhs=evaluate_ast(t[2],x)
    return {'&':lhs & rhs,'|':lhs | rhs,'^':lhs ^ rhs}[t[0]]


def _ports(tree):
    if type(tree) is int:
        return {tree}
    return set.union(*(_ports(t) for t in tree[1:]))


def _bind(tree, table):
    if type(tree) is int:
        return int(table[tree])
    return [tree[0], *(_bind(t,table) for t in tree[1:])]


@lru_cache(maxsize=4)
def _choices(count):
    from itertools import permutations
    require(1 <= count <= 4, 'binding capacity')
    return np.array(list(permutations(range(10),count)))


def _votes(tree,x,paid,labels):
    z = evaluate_ast(tree,x)
    prediction = np.zeros(len(x), dtype=bool)
    for bit in (False,True):
        values = labels[z[paid]==bit]
        prediction[z==bit] = 2*int(values.sum()) > len(values)
    return prediction


def _reuse_checks(row,x,truth,perm):
    """Recreate receiver candidates, assay predictions, bills and gate features.
    No dependence on production compiler, candidate search or trainer."""
    frag, ids, trees = row['donor'], row['ids'], row['trees']
    labels = truth[ids].astype(int)
    columns = sorted(_ports(frag))
    interfaces = _choices(len(columns))
    change = np.sum(np.asarray(perm)[interfaces] != columns,axis=1)
    normalized = _bind(frag,dict(zip(columns,range(len(columns)))))
    # Evaluate the fragment under all possible public rebindings in parallel.
    def variants(items, bindings):
        shape = len(items),len(bindings)
        values = items[:,bindings].reshape(-1,len(columns))
        return evaluate_ast(normalized,values).reshape(shape)
    response = variants(x[ids],interfaces)
    mismatch = np.cumsum(response!=labels[:,None],axis=0)
    tests = len(ids)*len(interfaces)
    require(len(row['probes'])==8,'probe count')
    blind = np.random.default_rng(501).permutation(len(x))
    for n in range(8,17):
        diff = mismatch[n-1]
        errors = np.minimum(diff,n-diff)
        best = np.flatnonzero(errors==errors.min())
        preferred = best[change[best]==change[best].min()]
        if n==16:
            break
        action, belief, ties = row['probes'][n-8]
        require(integer(action)==ids[n] and integer(ties)==len(preferred),'inconsistent probe')
        if row['active']:
            finalists = best[np.argsort(change[best],kind='stable')[:96]]
            tests += len(x)*len(finalists)
            predictions = variants(x,interfaces[finalists]) ^ (2*diff[finalists]>n)
            weights = np.exp(-2.*change[finalists])
            p = (predictions * weights).sum(1)/weights.sum()
            prefix = x[ids[:n]]
            agreement = (prefix==labels[:n,None]).sum(0)
            j = int(np.abs(2*agreement - n).argmax())
            base = x[:,j] ^ int(2*agreement[j]<n)
            distance = np.count_nonzero(x[:,None]!=prefix,axis=2).min(1)/10.
            priority = p*(1-p)+.04*np.abs(p-base)+.005*distance
            priority[ids[:n]] = -1.
            # Matrix reduction order can change the lowest bit of an exact tie.
            require(abs(p[action]-belief)<5.01e-9 and
                    abs(priority[action]-priority.max())<1e-12,'invalid active probe')
        else:
            require(belief is None and action==next(i for i in blind if i not in ids[:n]),
                    'invalid blind probe')
    require(integer(row['tests'])==tests,'binding work mismatch')
    for name,index in [('accept',preferred[0]),('anonymous',best[0])]:
        graph = _bind(frag,dict(zip(columns,interfaces[index])))
        require(trees[name]==graph, 'altered binding')
    a,b = trees['accept'],trees['fresh']
    live,cold = [_votes(t,x,ids,labels) for t in (a,b)]
    features = [len(columns),len(_ports(b)),int(errors.min()),int(change[preferred[0]]),
                np.log1p(len(preferred)),np.log1p(len(best)),np.mean(live!=cold),
                np.mean(live!=live[0]),np.mean(cold!=cold[0]),np.mean(live[ids]!=labels),
                np.mean(cold[ids]!=labels),abs(labels.mean()-.5)]
    require(len(row['features'])==12 and np.allclose(features,row['features'],atol=1e-12,rtol=0),
            'gate features')
    v,w = row['estimates']
    require(np.isfinite(v) and np.isfinite(w),'nonfinite estimate')
    for name,trigger in [('consistent',not errors.min()),('learned',v>0),('shuffled',w>0)]:
        require(trees[name]==(a if trigger else b),'gate decision')
    return live,cold


def audit_reuse(rows, seeds=range(300,332)):
    """Post-hoc check of the active receiver panel, not a training audit.
    Count each 32-step donor once even when copied to multiple targets.
    Gate estimates are recorded predictions. This tests their inputs and
    consequences but cannot establish which weights produced them.
    """
    from .host import episode, permutation
    senders = ('scope','rollback')
    receivers = senders + ('unchanged','relabel')
    arms = {'fresh','accept','anonymous','consistent','learned','shuffled'}
    want = {(s,k,j,n,a) for s in seeds for k in senders for j in receivers
            for n in (16,32) for a in (True,False)}
    seen, donors, sums, prefixes = set(), {}, {}, {}

    @lru_cache(maxsize=16)
    def read(kind,seed,target):
        return episode(kind,seed,recipient='fresh' if target else False)

    for r in rows:
        seed,source,target=integer(r['seed']),r['source'],r['target']
        n,active=integer(r['donor_cap']),r['active']
        key=seed,source,target,n,active
        require(type(active) is bool and key in want and key not in seen,'reuse key')
        seen.add(key)
        require(integer(r['units'])==192,'reuse bill')
        for kind,prefix,cap in [(source,'donor_',n),(target,'',16)]:
            x,truth,first=read(kind,seed,not prefix)
            ids=list(map(integer,r[prefix+'ids']))
            require(len(ids)==len(set(ids))==cap and min(ids)>=0 and max(ids)<len(x)
                    and ids[:8]==first,'bad reuse IDs')
            require(list(map(integer,r[prefix+'y']))==truth[ids].tolist(),'bad reuse labels')
            group=(seed,'sender') if prefix else (seed,active,json.dumps(r['donor']))
            for i in range(8,cap):
                state = group,tuple(ids[:i]),tuple(truth[ids[:i]])
                require(prefixes.setdefault(state,ids[i])==ids[i],'reuse prefix divergence')
        signature = r['donor'],r['donor_ids'],r['donor_y']
        require(donors.setdefault((seed,source,n),signature)==signature,'sender changed')
        require(set(r['trees'])==set(r['scores'])==arms,'bad reuse arms')
        _reuse_checks(r,x,truth,permutation(seed))
        holdout=np.ones(len(truth),dtype=bool)
        holdout[ids]=False
        novel=novel_masks(truth,ids)[16]
        for name,tree in r['trees'].items():
            pred=_votes(tree,x,ids,truth[ids])
            matches=pred==truth
            right=int(matches[holdout].sum())
            require(integer(r['scores'][name])==right,'reuse score')
            counter=sums.setdefault((source,target,n,active,name),Counter())
            counter.update(right=right,total=int(holdout.sum()),novel=int(matches[novel].sum()),
                           novel_total=int(novel.sum()))
    require(seen and seen==want,'missing reuse rows')
    return dict(records=len(seen),donor_purchases=len(donors)*16,recipient_purchases=len(seen)*16,
                groups=[dict(source=s,target=t,donor_cap=n,active=a,arm=b,**v)
                        for (s,t,n,a,b),v in sorted(sums.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--manifest',type=Path)
    options = parser.parse_args()
    kwargs = {}
    if options.manifest:
        kwargs = parse(options.manifest.read_text())
        require(set(kwargs)=={'arms','expected'} and all(type(v) is list for v in kwargs.values()),
                'manifest fields')
    with options.file.open() as source:
        print(json.dumps(audit(map(parse,source), **kwargs), separators=(',',':')))
