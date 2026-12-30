"""Prove hidden state distinctions using only a command transcript.

If ut and vt have different terminal lamps, u and v cannot be the same
deterministic state. Include the empty continuation. A clique of incompatible
prefixes certifies a lower bound, without assuming transitivity of compatibility.
The independent verifier works backwards by stripping common last symbols.
"""


def _need(yes):
    if not yes:
        raise ValueError('invalid graph, transcript, or distinction certificate')


def _read(g, rows):
    _need(len(g) and all(len(r) == 4 and all(type(s) is int and 0 <= s < len(g)
                                           for s in r) for r in g))
    observations = {}
    for word, replies in rows:
        _need(len(word) + 1 == len(replies))
        _need(all(type(a) is int and 0 <= a < 4 for a in word))
        w = tuple(word)
        for i, y in enumerate(replies):
            _need(type(y) is int and 0 <= y < 4 and observations.setdefault(w[:i], y) == y)
    _need(bool(observations))
    return observations


def _indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _clique(adj):
    # Try every initial vertex. Restrict to the common neighbors after each
    # choice, preferring vertices leaving the most choices still possible.
    winner = []
    order = sorted(range(len(adj)), key=lambda v: -adj[v].bit_count())
    for first in order:
        group = [first]
        left = adj[first]
        while left and len(group) + left.bit_count() > len(winner):
            nxt = max(_indices(left), key=lambda v: (adj[v] & left).bit_count())
            group.append(nxt)
            left &= adj[nxt]
        if len(group) > len(winner):
            winner = group
    return winner


def _witness(s, u, v, t, data):
    return dict(state=s, u=list(u), v=list(v), t=list(t), yu=data[u+t], yv=data[v+t])


def certify(g, rows):
    """One shortest distinguishing suffix per false merge, and a clique.

    Ties minimize total access length, then suffix and shortlex prefix IDs.
    Pairs count distinct unordered pairs of incompatible prefixes, not proofs.
    """
    data = _read(g, rows)
    words = sorted(data, key=lambda w: (len(w), w))
    where = {w: i for i, w in enumerate(words)}
    states = [0]
    for w in words[1:]:
        states.append(g[states[where[w[:-1]]]][w[-1]])
    ends = {}
    for w, y in data.items():
        for i in range(len(w)+1):
            group = ends.setdefault(w[i:], [0]*4)
            group[y] |= 1 << where[w[:i]]
    adj = [0]*len(words)
    best = {}
    for t, groups in ends.items():
        if sum(bool(mask) for mask in groups) < 2:
            continue
        all_seen = sum(groups)
        # For the shortest proof with this suffix keep only the earliest
        # shortlex prefix per (state, output). Build the full adjacency too.
        used = {}
        for y, mask in enumerate(groups):
            for i in _indices(mask):
                adj[i] |= all_seen ^ mask
                used.setdefault(states[i], {}).setdefault(y, i)
        for s, choices in used.items():
            if len(choices) > 1:
                i, j = sorted(choices.values())[:2]
                key = (len(t), len(words[i])+len(words[j]), t, i, j)
                if s not in best or key < best[s]:
                    best[s] = key
    clique = [list(words[i]) for i in _clique(adj)]
    witnesses = [_witness(s, words[i], words[j], t, data)
                 for s, (_, _, t, i, j) in sorted(best.items())]
    return dict(lower=len(clique), clique=clique, prefixes=len(words),
                pairs=sum(x.bit_count() for x in adj)//2, witnesses=witnesses)


def verify(g, rows, certificate):
    """Independently reconstruct all pairs and shortest proofs, check the bound."""
    data = _read(g, rows)
    ws = sorted(data, key=lambda w: (len(w), w))
    ix = {w:i for i, w in enumerate(ws)}
    parent = [ix[w[:-1]] for w in ws]
    states = []
    for w in ws:
        s = 0
        for a in w:
            s = g[s][a]
        states.append(s)
    # Strip an arbitrary common tail from any two distinct observed outputs.
    # An adjacency bit is needed only once. Revisit it for shorter proofs.
    adj = [0]*len(ws)
    bits = [1 << i for i in range(len(ws))]
    best = {}
    for i, word in enumerate(ws):
        for j in range(i+1, len(ws)):
            if data[word] == data[ws[j]]:
                continue
            a, b = i, j
            while True:
                # Shortlex order of two prefixes survives a common suffix.
                adj[a] |= bits[b]
                s = states[a]
                if s == states[b]:
                    t = word[len(ws[a]):]
                    key = (len(t), len(ws[a])+len(ws[b]), t, a, b)
                    if s not in best or key < best[s]:
                        best[s] = key
                if not a or ws[a][-1] != ws[b][-1]:
                    break
                a, b = parent[a], parent[b]
    _need(certificate['prefixes'] == len(ws))
    _need(certificate['pairs'] == sum(x.bit_count() for x in adj))
    _need(certificate['witnesses'] == [_witness(s, ws[a], ws[b], t, data)
          for s, (_, _, t, a, b) in sorted(best.items())])
    clique = [tuple(w) for w in certificate['clique']]
    _need(len(clique) == certificate['lower'] == len(set(clique)) > 0)
    _need(all(x in ix for x in clique))
    members = sorted(ix[x] for x in clique)
    for i, a in enumerate(members):
        _need(all(adj[a] & bits[b] for b in members[i+1:]))
    return True
