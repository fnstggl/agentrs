"""Cross feedback and architecture independently in a real training episode.

Inputs are four host-owned operations described below. The investigator receives
only (snapshot, feedback) in decide. A fresh scorer never receives its author,
feedback or trial weights. The host must enforce that isolation in production.
This is a small deterministic replay path, not a throughput benchmark.
"""
from hashlib import sha256
from math import isfinite


def _bytes(x):
    if type(x) is not bytes or not x:
        raise ValueError("Expected nonempty immutable bytes")
    return x


def _id(x):
    return sha256(_bytes(x)).hexdigest()


def run(*, snapshot, factual, swapped, decide, topology, deploy, seed, cap):
    """Replay one real decision with an admissible alternative observation.

    snapshot includes the common probe charge, post-choice state and RNG.
    decide(snapshot, response) returns a plain dict
      action, graph, update (all canonical bytes), cost (positive cumulative).
    It must freeze a full proposal before seeing the next observation.
    topology(graph) -> normalized reachable structural bytes without constants.
    deploy(action,graph,update,seed) executes the action, trains the selected
    graph from scratch using the specified rule, scores absolute private loss,
    and returns (loss, incremental charge). Match compatibility, do not
    silently repair mismatched artifacts. Use deterministic cost units here.
    cap bounds each counterfactual. Report the sum separately as audit work.
    """
    def valid(n, positive=False):
        if type(n) not in (float, int) or not isfinite(n) or (positive and n <= 0):
            raise ValueError("Invalid loss or cost")
        return n

    valid(cap, True)
    _bytes(snapshot)
    if _bytes(factual) == _bytes(swapped):
        raise ValueError("Need a different matched observation")
    decisions = []
    for response in (factual, swapped, swapped, factual):
        d = decide(snapshot, response)
        if type(d) is not dict or set(d) != {"action", "graph", "update", "cost"}:
            raise ValueError("Invalid decision")
        for k in ("action", "graph", "update"):
            _bytes(d[k])
        valid(d["cost"], True)
        decisions.append(d.copy())
    if decisions[:2] != decisions[3:1:-1]:
        raise ValueError("Reversing replay order changed the proposal")
    a, b = decisions[:2]
    rows = {}
    def cell(live, action, graph, update):
        loss, cost = deploy(action, graph, update, seed)
        spent = live["cost"] + valid(cost, True)
        if spent > cap:
            raise ValueError("Probe plus deployment exceeded the cap")
        return {"loss": valid(loss), "cost": spent, "action": _id(action),
                "graph": _id(graph), "topology": _id(topology(graph)), "update": _id(update)}

    for name, live, other in (("own", a, b), ("swapped", b, a)):
        for change in ("none", "graph", "action", "update"):
            args = [(other if change == k else live)[k] for k in ("action", "graph", "update")]
            rows[name + "_" + change] = cell(live, *args)
    if cell(a, a["action"], a["graph"], a["update"]) != rows["own_none"]:
        raise ValueError("Fresh deployment did not reproduce")
    ref = rows["own_none"]
    return {"status": "PAIRED_DIAGNOSTIC_ONLY", "snapshot": _id(snapshot), "rows": rows,
            "action_changed": a["action"] != b["action"],
            "topology_changed": ref["topology"] != rows["swapped_none"]["topology"],
            "update_changed": a["update"] != b["update"],
            "feedback_benefit": rows["swapped_none"]["loss"] - ref["loss"],
            "graph_replacement_cost": rows["own_graph"]["loss"] - ref["loss"],
            "action_replacement_cost": rows["own_action"]["loss"] - ref["loss"],
            "update_replacement_cost": rows["own_update"]["loss"] - ref["loss"]}
