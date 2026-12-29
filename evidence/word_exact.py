"""Final scoring only. No learner imports and no use of simulator internals.

Rebuild a reachable Moore machine from the public seed protocol. Never return
the target transitions, state alignment or hidden parameters to a learner.
"""
from collections import deque
from random import Random


def _materialize(initial, advance, read):
    """Number reachable states by shortest access word, starting with 0."""
    indices = {initial: 0}
    frontier = deque([initial])
    rows, colors = [], []
    while frontier:
        state = frontier.popleft()
        colors.append(read(state))
        row = []
        for a in range(4):
            nxt = advance(state, a)
            if nxt not in indices:
                indices[nxt] = len(indices)
                frontier.append(nxt)
            row.append(indices[nxt])
        rows.append(row)
    return {"graph": rows, "labels": colors}


def _rails(seed, coupled):
    rng = Random(seed)

    def axis():
        length = rng.randrange(3, 6)
        ring = rng.choice((False, True))
        delta = rng.sample([-1, 0, 0, 1], 4)
        active = {a for a, d in enumerate(delta) if d}
        # Lookup at each position for steps -1, 0, +1 respectively.
        prev = [length - 1 if ring else 0] + list(range(length - 1))
        nxt = list(range(1, length)) + [0 if ring else length - 1]
        moves = [prev, list(range(length)), nxt]
        return length, active, [moves[d + 1] for d in delta]

    height, actions, vertical = axis()
    while True:
        width, other, horizontal = axis()
        if len(actions & other) == 1:
            break
    lamps = [rng.randrange(4) for _ in range(width * height)]

    def advance(cell, action):
        row, col = divmod(cell, width)
        if not (coupled and row == height - 1):
            col = horizontal[action][col]
        return vertical[action][row] * width + col

    return _materialize(0, advance, lamps.__getitem__)


def _queue(seed, capacity):
    rng = Random(seed)
    rng.choice((2, 3))  # consumed even when the capacity is specified
    drop_oldest = rng.choice((False, True))
    turn = rng.choice((-1, 1))
    command = rng.sample(range(4), 4)
    lamp = rng.sample(range(4), 4)

    def advance(jobs, action):
        op = command[action]
        if op in (0, 1):
            if len(jobs) == capacity and not drop_oldest:
                return jobs
            return (jobs + (op,))[-capacity:]
        if op == 2:
            return jobs[1:]
        return jobs[-turn:] + jobs[:-turn]

    def read(jobs):
        if len(jobs) == capacity:
            return lamp[3]
        return lamp[jobs[0] if jobs else 2]

    return _materialize((), advance, read)


def _target(kind, seed):
    if kind in ("pair", "coupled"):
        return _rails(seed, kind == "coupled")
    if kind in ("queue2", "queue3"):
        return _queue(seed, int(kind[-1]))
    raise ValueError("unsupported system")


def _compare(target, export):
    graph, labels = export["graph"], export["labels"]
    size = len(graph)
    if (not size or len(labels) != size
            or any(type(y) is not int or not 0 <= y < 4 for y in labels)
            or any(len(row) != 4 or any(type(v) is not int or not 0 <= v < size
                                        for v in row) for row in graph)):
        raise ValueError("invalid finite-state export")
    # Every word leads to one pair in this product. No finite horizon cut-off.
    # Traversal must continue after the first mismatch to test the graph itself.
    origin = (0, 0)
    parents = {origin: None}
    pending = deque([origin])
    forward, backward = {}, {}
    witness = None
    iso = True
    while pending:
        state = pending.popleft()
        u, v = state
        if forward.setdefault(u, v) != v or backward.setdefault(v, u) != u:
            iso = False
        if witness is None and target["labels"][u] != labels[v]:
            witness = []
            p = state
            while parents[p] is not None:
                p, a = parents[p]
                witness.append(a)
            witness.reverse()
        for a, pair in enumerate(zip(target["graph"][u], graph[v])):
            if pair not in parents:
                parents[pair] = (state, a)
                pending.append(pair)
    return dict(exact=witness is None, isomorphic=iso,
                witness=witness, n=len(target["graph"]))


def audit(kind, wseed, export):
    """Return all-word output equivalence and reachable graph isomorphism.

    The graph comparison fixes the reset and command names but ignores lamps.
    A shortest counterexample is a list of commands, [] for a reset mismatch.
    It is None exactly if every finite word gives matching outputs.
    """
    return _compare(_target(kind, wseed), export)


if __name__ == "__main__":
    from word_world import rail
    from word_software import software

    def run(machine, word):
        at = 0
        obs = [machine["labels"][at]]
        for a in word:
            at = machine["graph"][at][a]
            obs.append(machine["labels"][at])
        return tuple(obs)

    rng = Random(611)
    total = 0
    for kind in ("pair", "coupled", "queue2", "queue3"):
        for seed in (0, 1, 2, 3, 4):
            sim = software(seed, int(kind[-1])) if kind.startswith("queue") else rail(seed, kind)
            ref = _target(kind, seed)
            for _ in range(500):
                actions = rng.choices(range(4), k=rng.randrange(127))
                assert run(ref, actions) == sim(actions)
                total += 1
            n = len(ref["graph"])
            perm = [0] + list(reversed(range(1, n)))  # involution
            renamed = dict(graph=[[perm[v] for v in ref["graph"][u]] for u in perm],
                           labels=[ref["labels"][u] for u in perm])
            check = audit(kind, seed, renamed)
            assert check == dict(exact=True, isomorphic=True, witness=None, n=n)
            renamed["labels"][0] ^= 1
            check = audit(kind, seed, renamed)
            assert not check["exact"] and check["isomorphic"] and check["witness"] == []
            renamed["labels"][0] ^= 1
            renamed["labels"][1] ^= 1
            w = audit(kind, seed, renamed)["witness"]
            assert w and run(renamed, w) != sim(w)
    constant = dict(graph=[[0]*4], labels=[0])
    redundant = dict(graph=[[0, 1, 0, 0], [1]*4], labels=[0, 0])
    assert _compare(constant, redundant) == dict(exact=True, isomorphic=False, witness=None, n=1)
    path = dict(graph=[[0, 1, 0, 0], [1, 1, 2, 1], [2]*4], labels=[0, 0, 2])
    assert _compare(path, constant)["witness"] == [1, 2]
    print(total, "toy histories matched, equivalence and witness checks passed")
