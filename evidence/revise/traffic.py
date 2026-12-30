"""Evaluator-only development source. A cache receives six anonymous IDs
over six ticks and reports one terminal decision. The event adapter stores
each field until a single lookup can be committed. Repeated IDs denote the
same object. No arithmetic meaning attaches to the identifier itself.

Each reset costs one unit, each categorical event one, each reply one.
One trace costs eight. The learner may pick any complete row of X. Expose
only that common action space, the commissioning sequence, any public
interface change, and purchased responses. Never pass y, kind, seed,
evaluator roles, private binding or labels for unqueried rows to a solver.

The input channel is fixed-length. A static classifier over the history is
possible. This tests construction of relations over nominal identities, not
discovery of variable-length storage. This is a new development source, not
a locked replication. Assessment against the full finite interface and on
novel equality partitions are different estimands, both worth reporting.
"""
from random import Random

import numpy as np

D = 6
GROUPS = {"structural": ("forward", "invalidate"), "control": ("unchanged", "relabel")}
KINDS = GROUPS["structural"] + GROUPS["control"]
_X = np.indices((4,) * D, dtype=np.uint8).reshape(D, -1).T.copy()
_X.setflags(write=False)


def _rng(seed, purpose):
    return Random(f"cache-v1/{purpose}/{int(seed)}")


def permutation(seed):
    """Public remapping. The new slot j carries the old position p[j]."""
    p = _rng(seed, "interface").sample(range(D), D)
    if p == list(range(D)):
        p.reverse()
    return tuple(p)


def names(seed):
    """Old name for each incoming recipient identifier. No name is fixed."""
    r = _rng(seed, "names")
    while True:
        p = r.sample(range(4), 4)
        if all(i != v for i, v in enumerate(p)):
            return tuple(p)


def _commission(seed):
    # Individually change every ID once. This reveals a reference dependency
    # but cannot produce two simultaneous conflicts. The same procedure is
    # used irrespective of hidden routing, scenario or reply.
    r = _rng(seed, "commission")
    a, b = r.sample(range(4), 2)
    first = [a * 1365, b * 1365]  # six repeats of each base-four digit
    for i in r.sample(range(D), D):
        base, changed = r.sample(range(4), 2)
        first.append(base * 1365 + (changed - base) * (4 ** i))
    return first


def _close(order, kind):
    # A direct cache hit can trigger two independent behaviors. Forwarding
    # affects misses, concurrent modifications can invalidate a hit.
    request, cached, current, previous, peer, old_peer = order
    hit = request == cached
    if kind == "forward" and not hit:
        aliases = {current: cached}
        if previous == peer:
            aliases.clear()
        hit = aliases.get(request) == cached
    if kind == "invalidate" and hit:
        changed = set()
        if current != previous:
            changed.add(current)
        if peer != old_peer:
            changed.add(peer)
        if len(changed) > 1:
            hit = False
    if kind == "relabel":
        hit = not hit
    return int(hit)


def episode(kind, seed, recipient=False):
    """Return (X[4096,6], y[4096], first[8]) in lexicographic order.

    True or 'fresh' changes routing privately as well as changing interface,
    names and output polarity. 'remap' preserves routing after public
    reindexing and is a weaker interface-only control. For a misleading
    transfer, change the kind on a recipient sharing the same seed.
    """
    if kind not in KINDS or not (type(recipient) is bool or recipient in ("fresh", "remap")):
        raise ValueError("unknown scenario")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("expected nonnegative integer seed")
    slots = _rng(seed, "dispatch").sample(range(D), D)
    if recipient and recipient != "remap":
        j = _rng(seed, "move").choice((3, 4, 5))
        a, b = slots.index(2), slots.index(j)
        slots[a], slots[b] = slots[b], slots[a]
    if recipient:
        slots = [slots[j] for j in permutation(seed)]
    translate = names(seed) if recipient else tuple(range(4))
    y = np.empty(len(_X), dtype=np.uint8)
    for i, message in enumerate(_X):
        order = [None] * D
        for role, name in zip(slots, message):
            order[role] = translate[name]
        y[i] = _close(order, kind) ^ int(bool(recipient))
    return _X.copy(), y, _commission(seed)
