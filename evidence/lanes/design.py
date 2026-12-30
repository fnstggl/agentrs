"""Deterministic prior interventions and exact candidate-weighted disagreement."""
if __package__:
    from . import equivalence as eq
else:
    import equivalence as eq


def paired(opening,extra=None):
    """Reset the past on seven seen permutations. Optional eighth query."""
    zero = [0]*8
    if len(opening)!=8 or [list(x) for x in opening[0]]!=[zero,zero]:
        raise ValueError("missing initial calibration")
    out = []
    for first,now in opening[1:]:
        if list(first)!=list(now) or sorted(now)!=list(range(8)):
            raise ValueError("repeat permutation expected")
        out.append([zero.copy(),list(now)])
    a,b = extra if extra is not None else [zero,list(range(8))]
    eq.thresholds(a)
    eq.thresholds(b)
    return out+[[list(a),list(b)]]


def chains():
    """A symmetric chain decomposition, completing each chain to a permutation."""
    sets = [[0]]
    for i in range(8):
        bit = 1<<i
        larger = []
        for chain in sets:
            larger.append(chain+[chain[-1]|bit])
            if len(chain)>1:
                larger.append([v|bit for v in chain[:-1]])
        sets = larger
    for chain in sets:
        high = list(eq._indices(chain[0]))
        high += [(x^y).bit_length()-1 for x,y in zip(chain,chain[1:])]
        high += list(eq._indices(255^chain[-1]))
        yield [7-high.index(i) for i in range(8)]


def reference(calibrate=True):
    """Exhaustive reference outside the paid cap. No inspection of a rule."""
    if calibrate:
        yield [[0]*8,[0]*8]
    for wave in chains():
        yield [wave.copy(),wave.copy()]
        yield [[0]*8,wave.copy()]


def all_priors(keys):
    """One witness per attainable joint branch pattern. May be expensive."""
    events = sorted({q for key in keys for a,b,q in key[1] if q})
    # Proper distinct threshold masks form a strict inclusion chain. A
    # repeated cut changes no switch. At most seven proper cuts are needed.
    states = [{0:()}]
    seen = {0}
    yield [0]*8
    for mask in range(1,255):
        fires = sum(1<<i for i,q in enumerate(events) if (q>>mask)&1)
        options = {}
        sub = mask
        while sub:
            sub = (sub-1)&mask
            for status,path in states[sub].items():
                on = status|fires
                if on not in options:
                    options[on] = path+(mask,)
                    if on not in seen:
                        seen.add(on)
                        yield [sum((m>>i)&1 for m in options[on]) for i in range(8)]
        states.append(options)


def _weights(keys,weights):
    w = [1]*len(keys) if weights is None else list(weights)
    if not keys or len(w)!=len(keys) or any(type(v) is not int or v<=0 for v in w):
        raise ValueError("positive integer multiplicities required")
    return w


def _best_current(tables,w):
    # A threshold crossing contributes one unit of absolute distance in
    # every output lane on which the two binary responses differ.
    total = sum(w)
    gain = [0]*256
    for lane in zip(*tables):
        pos = [0]*256
        for table,v in zip(lane,w):
            for m in eq._indices(table):
                pos[m] += v
        for m,u in enumerate(pos):
            gain[m] += u*(total-u)
    best = [0]*256
    back = [0]*256
    for m in range(1,256):
        prev = max((m^(1<<i) for i in eq._indices(m)),key=best.__getitem__)
        best[m] = best[prev]+gain[m]
        back[m] = prev
    current = [0]*8
    m = 255
    for rank in range(8):
        current[(m^back[m]).bit_length()-1] = rank
        m = back[m]
    return current,best[255]


def maximize(keys,weights=None,priors=None):
    """Maximize pairwise absolute distance. Keys have a common calibrated head.

    Default binary priors suffice to make progress whenever possible. Supply
    all_priors(keys) to maximize over every legal prior too. Candidate sets
    should be small. Costs here are separate from the paid comparison.
    """
    keys = list(keys)
    w = _weights(keys,weights)
    if len({k[0] for k in keys})!=1:
        raise ValueError("calibrate first")
    if priors is None:
        priors = (eq._binary(m) for m in range(256))
    seen = set()
    value = -1
    for prior in priors:
        tables = tuple(eq.switched(k,prior) for k in keys)
        if tables in seen:
            continue
        seen.add(tables)
        now,score = _best_current(tables,w)
        if score>value:
            value = score
            query = [list(prior),now]
    if value<0:
        raise ValueError("no priors")
    return query,value


def medoid(keys,weights=None,ties=False):
    """Best admissible representative within a supplied weighted candidate set."""
    keys = list(keys)
    w = _weights(keys,weights)
    loss = [0]*len(keys)
    size = (8**8 if ties else eq.ORDERS)**2
    for i,key in enumerate(keys):
        for j in range(i):
            diff,_ = eq.risk(key,keys[j],ties)
            loss[i] += diff*w[j]
            loss[j] += diff*w[i]
    j = min(range(len(keys)),key=loss.__getitem__)
    return j,loss[j],sum(w)*size


def rare_twin(high):
    """An analytic witness for the limitation of fixed inquiry schedules."""
    s = sorted(high)
    if len(set(s))!=4 or len(s)!=4 or any(i not in eq.LANES for i in s):
        raise ValueError("four distinct lanes required")
    t = sorted(set(eq.LANES)-set(s))
    prefix = []
    for matching in (((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))):
        prefix.append([[v[i],v[j],0] for v in (s,t) for i,j in matching])
    def graph(d):
        finish = [[s[0],t[3],d],[s[1],s[2],d],[t[0],t[1],0],[s[3],t[2],0]]
        return [sorted([e[:] for e in stage],key=lambda e:sorted(e[:2])) for stage in [*prefix,finish]]
    return graph(0),graph(1)
