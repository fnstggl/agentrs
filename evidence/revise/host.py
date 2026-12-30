"""Development host for a bounded deployment-approval workflow. Evaluator only.

    X, y, first = episode("rollback", 23)
    Xr, yr, rfirst = episode("rollback", 23, recipient="fresh")

X is the common legal action space. Each purchase resets, takes ten setting
events in order (column zero first), and returns one final bit. The learner
gets only X, a public cap and the purchased (x, reply) pairs, never the host,
the arrays of replies, the scenario key, or its seed. Keep row indices in the
log. Use the complement of the full purchase set for scoring across budgets.
One interaction costs 1 reset + 10 input events + 1 reply = 12 units.
No training labels, output noise, arbitrary horizon or domain transfer here.
"""
from random import Random
import numpy as np

D = 10
GROUPS = {"structural": ("scope", "rollback"), "control": ("unchanged", "relabel")}
KINDS = GROUPS["structural"] + GROUPS["control"]
_X = ((np.arange(1 << D)[:, None] >> np.arange(D - 1, -1, -1)) & 1).astype(np.uint8)
_X.setflags(write=False)


def _shuffle(seed, purpose):
    return Random(f"approval-v1/{purpose}/{int(seed)}").sample(range(D), D)


def permutation(seed):
    """Public interface change. New position j carries old position permutation[j]."""
    p = _shuffle(seed, "interface")
    if p == list(range(D)):
        p.reverse()
    return tuple(p)


def _route(seed, recipient):
    # Each deployment routes sensor events into a private work order.
    # Six other jobs record edits on separate sites, outside the query's scope.
    route = _shuffle(seed, "sites")
    if recipient == "fresh":
        # A different operator fills one site. Which operator is private.
        a = route.index(1)
        b = route.index(4 + _shuffle(seed, "staff")[0] % (D - 4))
        route[a], route[b] = route[b], route[a]
    if recipient:
        route = [route[j] for j in permutation(seed)]
    return route


def _close(order, kind):
    # Current feature and its preceding version are opposite sides of a toggle.
    versions = [not order[0], order[0]]
    if kind == "scope":
        # A staged local value needs both a release request and permission.
        staging = {}
        if order[2]:
            staging["site"] = order[1]
        if order[3]:
            versions.append(staging.get("site", versions[-1]))
    elif kind == "rollback":
        # Two distinct reviewers may revoke the latest toggle.
        signed = set()
        for reviewer in (1, 2, 3):
            if order[reviewer]:
                signed.add(reviewer)
        if len(signed) >= 2:
            versions.pop()
    status = versions[-1]
    if kind == "relabel":
        status = not status
    return int(status)


def episode(kind, seed, *, recipient=False):
    """Host-side table. False gives donor, True gives a remapping-only control.

    'fresh' additionally changes a private binding. Both recipients recode the
    goal as the complementary status. For misleading donors, switch kind while
    keeping seed and recipient protocol fixed. All variants share the same
    public prefix for a seed. Prefix selection never queries a device.
    """
    if kind not in KINDS or not (type(recipient) is bool or recipient == "fresh"):
        raise ValueError("unknown scenario")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("expected nonnegative integer seed")
    route = _route(seed, recipient)
    first = [1 << (D - 1 - j) for j in _shuffle(seed, "public")[:8]]
    replies = np.empty(len(_X), dtype=np.uint8)
    for i, word in enumerate(_X):
        pending = {}
        for site, event in zip(route, word):
            pending[site] = bool(event)
        replies[i] = _close(pending, kind) ^ int(bool(recipient))
    return _X.copy(), replies, first
