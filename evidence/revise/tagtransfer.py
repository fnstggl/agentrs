"""Within-source transfer. Run from evidence/ with
python -m revise.tagtransfer revise/streams/development.jsonl learned live

One active recipient transcript, eight purchases from reset without a free
commissioning prefix, shared by both donor ages and every arm. The buyer is
donor-blind. It starts with maximal disagreement among individual comparisons,
then uses the fixed uncertainty policy. Transfer is only of executable structure
with public slot interfaces. Fit output polarity anew. Opposite-kind transfer is
the misleading crossover. No claims about all-in cost or scientific promotion.
"""
from itertools import permutations
import sys, json, time
import numpy as np
from . import tags, traffic, pool
from .program import rebind, value
from .verify import execute
from .experiment import terminal

_ROUTES = np.array(list(permutations(range(6))), dtype=int)
_DISTANCE = (_ROUTES != np.arange(6)).sum(1)
_KEY = {p: i for i, p in enumerate(tags.pairs)}


def acquire(view, read):
    ids, y, log = [], [], []
    for _ in range(8):
        seen = set(view.rev[ids].tolist())
        if not ids:
            q = view.space.X.mean(axis=1)
            j = int((q*(1-q)).argmax())
            p = .5
        else:
            state = tags.build(view.space, view.rev[ids], y)
            j, p = tags.query(view.space, state, None, seen)
        if j in seen:
            raise ValueError("duplicate partition")
        i = int(view.rep[j])
        log.append([i, float(p)])
        y.append(read(i))
        ids.append(i)
    return ids, y, log


def bindings(permutation):
    # Invert new->old public slot layout, then search any unknown rerouting.
    slots = np.argsort(permutation)[_ROUTES]
    return np.asarray([[_KEY[tuple(sorted((s[i], s[j])))] for i, j in tags.pairs]
                       for s in slots], dtype=int)


def choose(t, maps, measured, replies, cold):
    # Rebind every slot, allowing both output labels. Ties use least changed
    # interface then stable order. Each candidate is evaluated on paid rows.
    def pred(x):
        if type(x) is int:
            return measured[:, maps[:, x]].T
        a = pred(x[1])
        if x[0] == '!':
            return 1 - a
        return {'&': np.bitwise_and, '|': np.bitwise_or, '^': np.bitwise_xor}[x[0]](a, pred(x[2]))
    error = (pred(t) != np.asarray(replies)).sum(axis=1)
    mismatch = np.minimum(error, len(replies)-error)
    fit = np.flatnonzero(mismatch == 0)
    dist = _DISTANCE[fit]
    best = fit[dist == dist.min()] if len(fit) else []
    use = rebind(t, maps[best[0]]) if len(best) else cold
    # Public-remap-only conservative policy abstains from searching rewires.
    strict = rebind(t, maps[0]) if mismatch[0] == 0 else cold
    return (use, strict, dict(tried=len(maps), compatible=len(fit), nearest=len(best),
                              public_match=bool(mismatch[0] == 0),
                              distance=int(dist.min()) if len(fit) else None))


def damage(t):
    # Same input count and syntax size. Some simple donors can be isomorphic
    # under one of the rebindings. Keep such cases in the denominator.
    if type(t) is int:
        return (t+1) % 15
    if t[0] == '!':
        return ('!', damage(t[1]))
    return ({'&': '^', '^': '|', '|': '&'}[t[0]], *t[1:])


def run(path, buy, name):
    kinds = traffic.GROUPS['structural']
    donors = {}
    with open(path) as f:
        for row in map(json.loads, f):
            if row['buy'] != buy or row['kind'] not in kinds:
                continue
            key = row['seed'], row['kind']
            if key in donors:
                raise ValueError('duplicate')
            donors[key] = row['trees']
    if set(donors) != {(s,k) for s in range(50,66) for k in kinds}:
        raise ValueError("expected 32 structural donors")
    X = traffic.episode('unchanged', 0)[0]
    view = tags.View(X)
    words = tuple(map(tuple, X[view.rep].tolist()))
    for seed,k in sorted(donors):
        _, truth, _ = traffic.episode(k,seed,recipient=True)
        start = time.process_time()
        paid = []
        def read(i):
            if i in paid or len(paid)>=8:
                raise ValueError("budget")
            paid.append(i)
            return int(truth[i])
        ids, y, log = acquire(view,read)
        if ids != paid or len(ids)!=8:
            raise ValueError("ledger")
        work = {}
        cold = pool.solve(view.all,ids,y,work)
        maps = bindings(traffic.permutation(seed))
        pre = time.process_time() - start
        for key in (name, name+'_32'):
            begin = time.process_time()
            donor = donors[seed,k][key]
            other = donors[seed, kinds[1-kinds.index(k)]][key]
            arms = {'erased': cold}
            stats = {}
            for arm,t in [('intact', donor), ('wrong', damage(donor)),
                          ('restored', json.loads(json.dumps(donor))), ('misleading', other)]:
                result, strict, stats[arm] = choose(t,maps,view.all[ids],y,cold)
                arms[arm] = result
                if arm == 'intact':
                    arms['conservative'] = strict
                if arm == 'misleading':
                    arms['misleading_conservative'] = strict
            cpu = time.process_time()-begin
            # EVALUATOR boundary. No scoring affects purchases or choice.
            programs = {a:tags.compile_tree(t) for a,t in arms.items()}
            if programs['intact'] != programs['restored']:
                raise ValueError('restore')
            mask = np.ones(len(view.rep),bool)
            mask[view.rev[ids]] = False
            if mask.sum() != 179:
                raise ValueError("orbit")
            scores = {}
            raw = np.ones(len(X),bool)
            raw[ids] = False
            for a,t in arms.items():
                code = execute(programs[a],words)
                votes = np.bincount(code[view.rev[ids]],weights=2.*np.array(y)-1,minlength=2)
                result = votes[code] > 0
                pred = terminal(view.all,t,ids,y)
                if not np.array_equal(pred[view.rep],result):
                    raise ValueError('VM')
                scores[a] = [int((result[mask]==truth[view.rep[mask]]).sum()),
                             int((pred[raw]==truth[raw]).sum())]
            yield dict(buy=buy,key=key,seed=seed,kind=k,ids=ids,y=y,trace=log,
                       trees=arms,scores=scores,remaining=179,raw=4088,stats=stats,
                       pool=work,units=64,shared=[seed,k],cpu=[pre,cpu,time.process_time()-begin-cpu])


if __name__ == '__main__':
    for row in run(*sys.argv[1:]):
        print(json.dumps(row,separators=(',',':')),flush=True)
