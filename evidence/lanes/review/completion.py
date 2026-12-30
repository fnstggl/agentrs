"""Replay functional completion by Boolean closure and sums encoded in base 256."""
from collections import defaultdict, Counter
from itertools import combinations, permutations, product
from random import Random
import numpy as np

from deployment import BINARY, CARD, POWERS, OLD, check, predict


def families():
    for order in permutations(range(8)):
        if tuple(sorted(order[::2])) != order[::2]:
            continue
        p = tuple(zip(order[::2], order[1::2]))
        if all(i < j for i, j in p):
            yield p


PAIR = tuple(families())
POW3 = np.array([1, 3, 9, 27])
STATES = np.arange(81)[:, None]//POW3 % 3
COORD = np.asarray([(BINARY[:, [a for a, b in p]] + BINARY[:, [b for a, b in p]]) @ POW3
                    for p in PAIR], np.uint8)
DIST = np.maximum(STATES[:, None]-STATES, 0).sum(2).astype(np.uint8)
RANK = int.from_bytes(STATES.sum(1).astype(np.uint8).tobytes(), 'little')


def closure():
    # Form every monotone formula as an OR of AND clauses over at most four inputs.
    flags = [sum(1 << i for i, x in enumerate(digit) if x >= t)
             for digit in STATES.T for t in (1, 2)]
    values = set()
    for subset in combinations(flags, 4):
        terms = set()
        for x in subset:
            terms |= {x} | {x & y for y in terms}
        cover = {0}
        for e in terms:
            cover |= {x | e for x in cover}
        values.update(cover-{0})
    small = set(flags)
    for a, b in combinations(flags, 2):
        small.update((a | b, a & b))
    partners = defaultdict(set)
    for u, v in combinations(small, 2):
        partners[u & v].add(u | v)
        partners[u | v].add(u & v)
    table = sorted(values, key=lambda t: (int(t not in partners), t))
    check((len(table), len(partners)) == (2876, 1052), 'dictionary closure')
    bits = np.asarray([[(v >> j) & 1 for j in range(81)] for v in table], np.uint8)
    cost = [int.from_bytes(x.tobytes(), 'little') for x in bits]
    return table, partners, bits, cost


FUN, PARTNERS, BITS, VECTOR = closure()


def masks(w):
    return np.stack(
        [(w > cutoff) @ POWERS for cutoff in range(7)], axis=-1)


def legal(rows, cuts, report):
    prev, now, y = rows
    same = np.all(prev == now, axis=1)
    leq = y[:, :, None] <= y[:, None]
    all_ordered = leq.all(0)
    ties_ordered = leq[same].all(0)
    configs = defaultdict(list)
    for matching in PAIR:
        for memory in [()] + ([] if same.all() else list(combinations(matching, 2))):
            options = []
            for i, j in matching:
                delayed = (i, j) in memory
                admissible = ties_ordered if delayed else all_ordered
                options.append([(u, v, delayed) for u, v in ((i, j), (j, i)) if admissible[u, v]])
            configs[memory].extend(product(*options))

    distinct = sorted(set(zip(cuts[1].ravel().tolist(), cuts[2].ravel().tolist())))
    left, right = np.asarray(distinct).T
    ranks = COORD[:, left]
    upper = DIST[ranks[:, :, None], ranks[:, None, :]]
    cache, candidates = {}, defaultdict(list)
    for lag, choices in configs.items():
        if not choices:
            continue
        report['configurations'] += len(choices)
        observed = BINARY[right].copy()
        for i, j in lag:
            observed[:, [i, j]] = np.sort(observed[:, [i, j]], axis=1)
        image = observed @ POWERS
        losses = (CARD[image, None]-CARD[image[:, None] & image]).astype(np.uint8)
        key = losses.tobytes()
        if key not in cache:
            cache[key] = np.where(~(upper < losses).any(axis=(1, 2)))[0]
        for slot in cache[key]:
            candidates[int(slot)].extend(choices)
    report.update(viable_inputs=len(candidates), viable_configs=sum(map(len, candidates.values())),
                  inequalities=len(cache)*len(PAIR)*len(distinct)**2)
    return candidates


class Fit:
    def __init__(self, slot, cuts, target, report):
        self.state = COORD[slot, cuts[:2]]
        self.target = target
        self.output = BINARY[cuts[2]]
        self.report = report
        self.cache = {}
        self.scalar = None
        self.slot = slot
        self.bytes = {}

    def edge(self, e):
        if e not in self.cache:
            self.cache[e] = self.options(*e)
        return self.cache[e]

    def options(self, a, b, delayed):
        bill = self.report
        counts = self.output[:, :, a]+self.output[:, :, b]
        forced = [0, 0, 0]
        for value, s in zip(counts.ravel(), self.state[1].ravel()):
            forced[value] |= 1 << int(s)
        zero, split, both = forced
        if zero & split or zero & both or split & both:
            return {}
        allowed = defaultdict(list)
        bill['function_tests'] += len(FUN)
        for i, v in enumerate(FUN):
            if not (zero & v or both & ~v):
                allowed[v & split].append(i)
        pair = []
        for tag, ids in allowed.items():
            opposite = tag ^ split
            if tag > opposite:
                continue
            other = allowed.get(opposite, [])
            if len(pair)+len(ids)*len(other) > 32768:
                bill['capped'] = True
                bill['skipped_pairs'] += 1
                return {}
            pair.extend((i, j) for i in ids for j in other if i != j)
        bill['candidate_pairs'] += len(pair)
        if delayed and pair:
            if self.scalar is None:
                self.scalar = BITS[:, self.state].sum(-1, dtype=np.uint8)
            bothways = pair+[(j, i) for i, j in pair]
            u, v = np.asarray(bothways).T
            chosen = np.where(self.scalar[u, 0] <= self.scalar[v, 0], u[:, None], v[:, None])
            value = self.scalar[chosen, 1, np.arange(len(self.target))]
            match = np.all(value == self.target[:, a], axis=1)
            pair = [bothways[k] for k in np.flatnonzero(match)]
            bill['lag_tests'] += len(bothways)*len(self.target)
        by_sum = defaultdict(dict)
        for i, j in pair:
            x, y = FUN[i], FUN[j]
            outputs = (x, y) if delayed else (x & y, x | y)
            by_sum[VECTOR[i]+VECTOR[j]].setdefault(outputs, []).append((x, y))
        return {k: list(groups.items()) for k, groups in by_sum.items()}

    def key(self, assignment, events):
        out = np.zeros(256, np.uint8)
        for lane, fn in enumerate(assignment):
            if fn not in self.bytes:
                col = np.asarray([(fn >> k) & 1 for k in range(81)], np.uint8)
                self.bytes[fn] = col[COORD[self.slot]]
            out |= self.bytes[fn] << lane
        return out.tobytes(), tuple(sorted(events))


def combine(options, report):
    order = sorted(range(4), key=lambda i: len(options[i]))
    a, b, c, d = order
    build = len(options[a])*len(options[d])
    steps = build+len(options[b])*len(options[c])
    if build > 200000 or steps+report['joins'] > 2000000:
        report.update(capped=True)
        report['skipped_joins'] += 1
        return
    lookup = defaultdict(list)
    for x, y in product(options[a], options[d]):
        lookup[RANK-x-y].append((x, y))
    report['joins'] += steps
    for u, v in product(options[b], options[c]):
        for x, y in lookup.get(u+v, ()):
            ids = [0]*4
            ids[a], ids[d], ids[b], ids[c] = x, y, u, v
            yield from product(*(bucket[k] for bucket, k in zip(options, ids)))


def local_cost(solution, report):
    best = 8
    for r in product(*(pairs for _, pairs in solution)):
        if report['local_tests'] >= 500000:
            report.update(capped=True, local_cap=True)
            break
        report['local_tests'] += 1
        fs = {t for pair in r for t in pair}
        best = min(best, sum(not PARTNERS.get(t) or not (PARTNERS[t] & fs) for t in fs))
        if best == 0:
            break
    return best


def search(rows, report):
    cuts = masks(rows)
    models = {}
    for slot, settings in legal(rows, cuts, report).items():
        fit = Fit(slot, cuts, rows[2], report)
        for setting in settings:
            options = []
            for edge in setting:
                options.append(fit.edge(edge))
                if not options[-1]:
                    break
            if not options[-1]:
                continue
            for solution in combine(options, report):
                report['completions'] += 1
                lanes, events = [0]*8, []
                for (i, j, d), ((x, y), _) in zip(setting, solution):
                    lanes[i], lanes[j] = x, y
                    if d and (x & ~y):
                        events.append((i, j))
                key = fit.key(lanes, events)
                prior = models.get(key, 9)
                if prior:
                    models[key] = min(prior, local_cost(solution, report))
                if len(models) >= 4096 or report['completions'] >= 100000:
                    report.update(capped=True, model_cap=True)
                    return models
    return models


def specification(key):
    table, lag = key
    return dict(table=list(table), lag=[list(p) for p in lag])


def estimate(data):
    rows = np.asarray(data, np.int16).transpose(1, 0, 2)
    old = np.array_equal(predict(OLD, rows[:2].transpose(1, 0, 2)), rows[2])
    report = {k: 0 for k in ('function_tests candidate_pairs lag_tests joins completions local_tests '
                            'medoid_examples models finalists configurations inequalities viable_configs '
                            'viable_inputs skipped_pairs skipped_joins').split()}
    report.update(rows=len(data), original=old, empty=False, capped=False, local_cap=False,
                  model_cap=False, complexity=None, repeat_only=np.array_equal(*rows[:2]))
    models = {} if old else search(rows, report)
    if not models:
        report['empty'] = not old
        table = np.sort(BINARY.reshape(-1, 4, 2), axis=2).reshape(-1, 8) @ POWERS
        return dict(table=table.tolist(), lag=[]), report
    penalty = min((score, len(k[1])) for k, score in models.items())
    finals = sorted(k for k, cost in models.items() if (cost, len(k[1])) == penalty)
    report.update(complexity=penalty[0], finalists=len(finals), models=len(models))
    if len(finals) == 1:
        return specification(finals[0]), report
    rng = Random('threshold-completion/medoid')
    def side():
        return [rng.sample(range(8), 8) for _ in range(128)] + [
            [rng.randrange(8) for _ in range(8)] for _ in range(64)]
    design = list(zip(side(), side()))
    report['medoid_examples'] = len(finals)*len(design)
    predictions = [list(map(bytes, predict(specification(z), design))) for z in finals]
    votes = list(map(Counter, zip(*predictions)))
    gain = [sum(col[value] for col, value in zip(votes, pred)) for pred in predictions]
    return specification(finals[gain.index(max(gain))]), report
