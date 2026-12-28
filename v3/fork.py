"""Small evidence-isolation reference. Connect adapter calls to the real learner.

All model-side state travels in an immutable bytes snapshot. Use trusted
tensor serialization, never load executable objects received from a peer.
The host owns raw example IDs, costs, and queries. An adapter sees only the
frozen prefix and one batch at a time. Query loss is computed last. This
reference deliberately serializes, so do not use its timing as a KPI.
"""
from hashlib import sha256
from math import isfinite
from copy import deepcopy


def _digest(b):
    if type(b) is not bytes or not b:
        raise ValueError("Use nonempty immutable state or forecast bytes")
    return sha256(b).hexdigest()


def _finite(v, positive=False):
    if type(v) not in (float, int) or not isfinite(v) or (positive and v <= 0):
        raise ValueError("Invalid charge or loss")
    return v


def run(adapter, examples, *, seed, query_ids, grade, cap, batch=8):
    """examples = ordered 32 (unique raw row ID, raw x, raw y) triples.

    adapter.start([(x,y)]*8,seed) -> (snapshot_bytes,cost)
    adapter.predict(snapshot_bytes,[x]) -> (forecast_bytes,cost)
    adapter.update(snapshot_bytes,forecast_bytes,[(x,y)],allow_structure)
        -> (new_snapshot_bytes,cost). All costs include prior model-side overhead.
    grade(snapshot_bytes) -> (loss,query_execution_cost). Never give this
    callable or its outputs to the learner. Charge diagnostics separately.
    """
    _finite(cap, True)
    ids = [i for i, _, _ in examples]
    qids = list(query_ids)
    if len(ids) != 32 or len(set(ids)) != 32 or not qids or set(qids).intersection(ids):
        raise ValueError("Need 32 distinct observations and disjoint private queries")
    if type(batch) is not int or batch <= 0 or 24 % batch:
        raise ValueError("Choose equal chunks dividing 24")
    xy = [(x, y) for _, x, y in examples]
    s0, c0 = adapter.start(deepcopy(xy[:8]), seed)
    _finite(c0, True)
    first = _digest(s0)
    saved = {"active8": (s0, c0, 8, [])}

    def continue_from_prefix(replay, edit):
        s, c, trace, seen = s0, c0, [], set(ids[:8])
        for k in range(0, 24, batch):
            positions = [j % 8 if replay else 8 + j for j in range(k, k + batch)]
            forecast, cost = adapter.predict(s, deepcopy([xy[j][0] for j in positions]))
            before, predicted = _digest(s), _digest(forecast)
            c += _finite(cost, True)
            s, cost = adapter.update(s, forecast, deepcopy([xy[j] for j in positions]), edit)
            c += _finite(cost, True)
            seen.update(ids[j] for j in positions)
            trace.append(dict(before=before, forecast=predicted, after=_digest(s),
                              distinct=len(seen), cost=c))
            if c > cap:
                raise ValueError("Over budget before scoring")
        return s, c, len(seen), trace

    saved["active32"] = continue_from_prefix(False, True)
    saved["replay32"] = continue_from_prefix(True, True)
    saved["noedit32"] = continue_from_prefix(False, False)
    if saved["active32"] != continue_from_prefix(False, True):
        raise ValueError("Identity replay diverged. Check RNG, external state or serialization.")
    result = {}
    for arm, (state, spent, n, trace) in saved.items():
        loss, cost = grade(state)
        total = spent + _finite(cost, True)
        if total > cap:
            raise ValueError("Over budget including queries")
        result[arm] = dict(arm=arm, start=first, end=_digest(state),
                           loss=_finite(loss), cost=total, distinct=n, trace=trace)
    return result
