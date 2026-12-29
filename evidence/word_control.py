"""Deterministic blue-fringe state merging for resettable Moore machines.

Uses only observed traces. The number of hidden states is unknown. Missing
transitions use empirical successor distributions conditioned on the current
visible symbol and the action, backing off to action alone, then a self-loop.
"""
from collections import Counter, defaultdict


def _find(alias, u):
    while u in alias:
        u = alias[u]
    return u


def _trial(edges, labels, left, right):
    """Tentatively unify both states and all forced successor pairs."""
    if labels[left] != labels[right]:
        return None
    alias, changed, work = {}, {}, [(left, right)]
    score = 0
    while work:
        a, b = work.pop()
        a, b = _find(alias, a), _find(alias, b)
        if a == b:
            continue
        if labels[a] != labels[b]:
            return None
        if b == 0:  # preserve the reset node
            a, b = b, a
        alias[b] = a
        row = changed.get(a, edges[a]).copy()
        for key, v in changed.get(b, edges[b]).items():
            if key in row:
                score += 1  # additional common observed continuation
                work.append((row[key], v))
            else:
                row[key] = v
        changed[a] = row
    return score, alias


def _merge(edges, labels, visits):
    red = {0}
    while True:
        blue = {v for u in red for v in edges[u].values()} - red
        if not blue:
            return edges
        best, chosen = None, None
        for b in sorted(blue):
            possible = False
            for r in sorted(red):
                trial = _trial(edges, labels, r, b)
                if trial is None:
                    continue
                possible = True
                evidence, alias = trial
                rank = (evidence, len(alias), visits[r], visits[b], -b, -r)
                if best is None or rank > best:
                    best, chosen = rank, alias
            if not possible:
                red.add(b)  # prefer exposing provably distinct states
                break
        else:
            ids = {u: _find(chosen, u) for u in edges}
            compact = {u: {} for u in edges if u not in chosen}
            for u, row in edges.items():
                target = compact[ids[u]]
                for a, v in row.items():
                    target[a] = ids[v]
                if ids[u] != u:
                    visits[ids[u]] += visits[u]
            edges = compact
            red = {ids[u] for u in red}


def fit(traces):
    """Input pairs (word, obs) include a reset observation. Return predict(word)."""
    traces = sorted((tuple(w), tuple(o)) for w, o in traces)
    if not traces:
        raise ValueError("at least one reset observation required")
    edges, labels, visits = {0: {}}, {}, Counter()
    for word, obs in traces:
        if len(obs) != len(word) + 1:
            raise ValueError("expected reset and one observation per move")
        node = 0
        for j, symbol in enumerate(obs):
            if symbol not in range(4) or labels.setdefault(node, int(symbol)) != symbol:
                raise ValueError("invalid symbol or conflicting observations")
            visits[node] += 1
            if j < len(word):
                a = word[j]
                if a not in range(4):
                    raise ValueError("invalid action")
                if a not in edges[node]:
                    edges[node][a] = len(edges)
                    edges[len(edges)] = {}
                node = edges[node][a]
    edges = _merge(edges, labels, visits)
    by_symbol, by_action = defaultdict(Counter), defaultdict(Counter)
    for word, _ in traces:
        u = 0
        for a in word:
            v = edges[u][a]
            by_symbol[labels[u], a][v] += 1
            by_action[a][v] += 1
            u = v
    transitions = {}
    for u, row in edges.items():
        for a in range(4):
            if a in row:
                moves = ((row[a], 1.),)
            else:
                hist = by_symbol[labels[u], a] or by_action[a] or {u: 1}
                total = sum(hist.values())
                moves = tuple((v, n / total) for v, n in hist.items())
            transitions[u, a] = moves

    def predict(word):
        u, belief = 0, None
        for a in word:
            if belief is None and a in edges[u]:
                u = edges[u][a]
                continue
            if a not in range(4):
                raise ValueError("invalid action")
            if belief is None:
                belief = {u: 1.}
            nxt = defaultdict(float)
            for state, weight in belief.items():
                for dest, p in transitions[state, a]:
                    nxt[dest] += weight * p
            belief = nxt
        if belief is None:
            return labels[u]
        scores = [0.] * 4
        for state, weight in belief.items():
            scores[labels[state]] += weight
        return max(range(4), key=scores.__getitem__)

    return predict


if __name__ == "__main__":
    import random
    import time

    def toy(n, seed):
        rng = random.Random(seed)
        graph = [[rng.randrange(n) for _ in range(4)] for _ in range(n)]
        for _ in range(16):
            word = tuple(rng.randrange(4) for _ in range(8))
            u, obs = 0, [0]
            for a in word:
                u = graph[u][a]
                obs.append(u % 4)
            yield word, tuple(obs)

    assert fit([((0, 0, 0), (1, 2, 1, 2))])((0,) * 100) == 1
    assert fit([((), (2,))])((3, 1)) == 2
    try:
        fit([((1,), (0, 1)), ((1,), (0, 2))])
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting prefix accepted")
    for n in (4, 8, 16, 32):
        times = []
        for seed in range(24):
            traces = list(toy(n, seed))
            start = time.perf_counter()
            predict = fit(traces)
            times.append((time.perf_counter() - start) * 1000)
            for word, obs in traces:
                assert tuple(predict(word[:j]) for j in range(9)) == obs
            assert 0 <= predict((0, 2, 1, 3) * 80) <= 3
        print(f"{n:2d} toy states, mean {sum(times)/len(times):.2f} ms/fit, max {max(times):.2f}")
