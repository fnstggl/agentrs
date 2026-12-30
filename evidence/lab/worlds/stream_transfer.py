"""Synthetic command transducer for a G2 stress test. Host side only.

A panel controls a three-position carriage. The fourth button previously
idled. On the new machine it temporarily exchanges the wiring of physical
buttons to old operations. Each press takes effect immediately. Every press
consumes one slot, including the fourth button. After a fixed number of slots
normal wiring resumes at the position reached, without a separate event.

Display codes report only position. The old three-button vocabulary is
exhaustively demonstrated at every position. No shifted behavior is shown
in commissioning. The source and setup stream are sampled independently of
the new wiring and duration. Positions of the target other than reset are
privately renumbered. No retries or selection based on solver performance.
"""
from itertools import permutations
from random import Random


def _setup(rng, graph, keys):
    # The three old buttons give direct access from reset to every position.
    # A path of two commands can therefore cover any specified old edge.
    paths = [(next(x for x in keys if graph[0][x]==s),a)
             for s in range(3) for a in keys]
    # Nine requirements, eight words. Combine two requirements with a
    # connecting command that reaches the start of the second transition.
    rng.shuffle(paths)
    first, second = paths.pop(), paths.pop()
    pos = graph[graph[0][first[0]]][first[1]]
    via = next(x for x in keys if graph[pos][x]==graph[0][second[0]])
    paths.append((*first,via,second[1]))
    words = [p+tuple(rng.choices(keys,k=6-len(p))) for p in paths]
    rng.shuffle(words)
    return words


def device(seed):
    """Return public source, private target and eight public setup words."""
    if type(seed) is not int:
        raise ValueError("integer seed required")
    def random(name):
        return Random(f"switchboard-v1/{name}/{seed}")
    buttons = random("layout").sample(range(4),4)
    keys, shift = buttons[:3], buttons[-1]
    labels = random("lamps").sample(range(4),3)
    r = random("actions")
    # Every position has distinct regular actions. Require the idle
    # operation to be distinguishable from all three over the whole panel.
    while True:
        source = []
        for pos in range(3):
            row = [pos]*4
            for a,t in zip(keys,r.sample(range(3),3),strict=True):
                row[a] = t
            source.append(row)
        if all(any(row[a]!=s for s,row in enumerate(source)) for a in keys):
            break
    setup = _setup(random("commission"), source, keys)
    duration = random("duration").randint(1,3)
    # Moving at least three buttons prevents a swap of two buttons with
    # coincident effects from being invisible at an individual position.
    options = [order for order in permutations(range(4))
               if sum(i!=j for i,j in enumerate(order))>=3]
    routing = random("routing").choice(options)
    target = [row.copy() for row in source]
    for pos,row in enumerate(target):
        row[shift] = 3*duration+pos
    for remaining in range(1,duration+1):
        for pos in range(3):
            target.append([3*(remaining-1)+source[pos][op] for op in routing])
    hidden_ids = list(range(1,len(target)))
    random("internal").shuffle(hidden_ids)
    order = [0,*hidden_ids]
    inv = {s:i for i,s in enumerate(order)}
    return (dict(graph=source,labels=labels),
            dict(graph=[[inv[t] for t in target[s]] for s in order],
                 labels=[labels[s%3] for s in order]), setup)
