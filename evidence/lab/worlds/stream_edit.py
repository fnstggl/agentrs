"""Public synthetic stream syntax. The deployment target is private to the host.

The source tags a text stream in three modes: ordinary, delimited region,
and field. A fourth symbol used to have no effect on mode. In practice it
may serve as a shortcut into another mode. On two held-out extensions it
introduces a literal or a bounded quotation that remembers the return mode.
No new output category is provided. Alphabet, display and state IDs vary.

The commissioning sample covers the old delimiter language only. Absence of
the fourth symbol is informative about *where* to investigate, deliberately.
It gives no evidence about which extension, contexts, depth or terminator.
It is sampled before any target is consulted. Eight sequences mean 48
commands and, if reset readings count too, 56 displayed labels.
"""
from random import Random


def _rng(seed, name):
    if type(seed) is not int:
        raise ValueError('expected integer seed')
    return Random('stream-edit-1/' + str(seed) + '/' + name)


def _permutation(seed, name, n):
    return _rng(seed, name).sample(range(n), n)


def commissioning(seed):
    """Return eight distinct length-six words, common to all targets."""
    alphabet = _permutation(seed, 'input', 4)
    r = _rng(seed, 'commission')
    # Two first symbols cover the delimiter and field modes from reset.
    # These are constraints on inputs alone, never on observed responses.
    codes = [r.randrange(243), 486 + r.randrange(243)]
    codes += r.sample([v for v in range(729) if v not in codes], 6)
    r.shuffle(codes)
    return [tuple(alphabet[(v // 3**j) % 3] for j in reversed(range(6)))
            for v in codes]


def _source(seed):
    # Columns in semantic order: open, close, separator, ordinary text.
    # Lexical variants include doubled delimiters, separators ending a
    # delimited region and fields closed by a delimiter or another separator.
    r = _rng(seed, 'source')
    return [[1, r.choice((0, 2)), 2, 0],
            [r.choice((0, 1, 2)), 0, r.choice((0, 1, 2)), 1],
            [1, r.choice((0, 2)), 0, 2]]


def _extend(seed, kind, graph, labels):
    if kind == 'keep':
        return
    if kind == 'relabel':
        delta = _rng(seed, 'relabel').choice((1, 2))
        labels[:] = [(v + delta) % 3 for v in labels]
        return
    if kind == 'practice':
        u, v = _rng(seed, 'practice').sample(range(3), 2)
        graph[u][3] = v
        return
    if kind not in ('escape', 'nest'):
        raise ValueError('unknown stream task')
    contexts = _rng(seed, 'contexts')
    affected = sorted(contexts.sample(range(3), contexts.choice((2, 3))))
    if kind == 'escape':
        # Quote the next character, even if it is another escape.
        for parent in affected:
            graph[parent][3] = len(graph)
            graph.append([parent] * 4)
            labels.append(labels[parent])
        return
    # Nested material is displayed as a field at every depth. A terminator
    # unwinds a single level. At the limit another opener is plain text.
    syntax = _rng(seed, 'quotation')
    close, limit = syntax.randrange(3), syntax.choice((1, 2))
    for parent in affected:
        first = len(graph)
        graph[parent][3] = first
        for level in range(limit):
            i = first + level
            row = [i] * 4
            row[close] = i-1 if level else parent
            row[3] = min(i+1, first+limit-1)
            graph.append(row)
            labels.append(2)


def device(seed, kind):
    """Return independent public source and host-only target, both reset to 0."""
    inputs = _permutation(seed, 'input', 4)
    displays = _permutation(seed, 'display', 4)

    def encode(g, y, tag):
        # A fresh latent renumbering does not change the language.
        order = [0] + [i+1 for i in _permutation(seed, tag, len(g)-1)]
        ids = {old: new for new, old in enumerate(order)}
        cols = [inputs.index(i) for i in range(4)]
        return dict(graph=[[ids[g[i][a]] for a in cols] for i in order],
                    labels=[displays[y[i]] for i in order])

    graph = _source(seed)
    labels = [0, 1, 2]
    source = encode(graph, labels, 'source-index')
    _extend(seed, kind, graph, labels)
    return source, encode(graph, labels, 'host-index')
