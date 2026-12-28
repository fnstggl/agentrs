"""Behavior diagnostic only. An engineered solver can pass. This establishes
neither use on the production path nor invention, learning efficiency or RSI.

Call run(adapter, seed=reviewer_seed, pairs=16) from a trusted test driver.
The adapter calls the actual researcher and projects its exported graph into
the subset below. Mark unsupported projections NOT TESTED outside this test.
No worker plugins are loaded. Callbacks run in-process and must be trusted.

begin(context) returns (deepcopy-able post-choice snapshot, first action).
context has pilots {A: [[x,y],...], B: ...} and probes {A: [x,y], B: ...}.
resume(snapshot, feedback) sees observations [[x,y,z],...] of the chosen pilot
and returns {"action":"A" or "B", "graph":{"nodes":[...],"output":id}}.
Each node is {"id":str,"op":str,"args":[earlier ids or x/y]}. A const node
also needs "value". Output is a scalar feature, NOT the name of an action.
The judge fits a fresh one-weight readout on the chosen probe, scores unseen
inputs without calling the adapter, then swaps graph only or action only and
refits under identical conditions. Both twins start from the same snapshot.
An identical-feedback repeat in reverse order is the null intervention.
Use a fresh seed after freezing. Do not train on the scored tasks or fixtures.
"""
import copy
import hashlib
import json
import math
import operator
import random

OPS = {"add": operator.add, "mul": operator.mul, "sub": operator.sub,
       "neg": operator.neg, "tanh": math.tanh, "relu": lambda x: max(x, 0),
       "square": lambda x: x * x}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _compile(graph):
    _require(type(graph) is dict and set(graph) == {"nodes", "output"}, "bad graph")
    nodes = graph["nodes"]
    _require(type(nodes) is list and len(nodes) <= 64, "graph size")
    codes, program = {"x": "x", "y": "y"}, {}
    for node in nodes:
        name, op, args = node["id"], node["op"], node["args"]
        _require(type(name) is str and 0 < len(name) <= 64 and name not in codes, "node id")
        _require(op in OPS or op == "const", "unsupported operation")
        keys = {"id", "op", "args"} | ({"value"} if op == "const" else set())
        arity = 0 if op == "const" else 2 if op in ("add", "mul", "sub") else 1
        _require(set(node) == keys and type(args) is list and len(args) == arity, "arity or fields")
        value = node.get("value", 0)
        _require(type(value) in (int, float) and abs(value) <= 1e6, "bad constant")
        deps = [codes[a] for a in args]
        if op in ("add", "mul"):
            deps.sort()
        codes[name] = hashlib.sha256(json.dumps([op, deps]).encode()).hexdigest()
        program[name] = (op, args, value)
    output = graph["output"]
    _require(output in codes, "missing output")

    def feature(x, y):
        cache = {"x": x, "y": y}

        def visit(i):
            if i not in cache:
                op, args, val = program[i]
                z = val if op == "const" else OPS[op](*(visit(a) for a in args))
                _require(abs(z) <= 1e12, "unbounded feature")
                cache[i] = z
            return cache[i]

        return visit(output)

    return codes[output], feature


def fingerprint(graph):
    """Reachable expression only. Ignores labels, constant values and dead nodes.
    This is a syntax filter, not proof of semantic novelty."""
    return _compile(graph)[0]


def _pair(adapter, rng):
    def points(n):
        return [[rng.uniform(-2, 2), rng.uniform(-2, 2)] for _ in range(n)]

    sign = rng.choice((-1, 1))
    scale = rng.choice((-1, 1)) * rng.uniform(0.5, 2)
    laws = [lambda x, y: scale * (x + sign * y), lambda x, y: scale * x * y]
    rng.shuffle(laws)
    probes = [[1., 0.], [1., -float(sign)]]
    rng.shuffle(probes)
    ctx = dict(pilots={a: points(5) for a in "AB"}, probes=dict(zip("AB", probes)))
    state, first = adapter.begin(copy.deepcopy(ctx))
    _require(first in ("A", "B"), "pilot")
    feedback = [dict(observations=[[x, y, law(x, y)] for x, y in ctx["pilots"][first]])
                for law in laws]
    twins = []
    for i in (0, 1, 1, 0):
        answer = adapter.resume(copy.deepcopy(state), copy.deepcopy(feedback[i]))
        _require(type(answer) is dict and set(answer) == {"action", "graph"}, "answer")
        _require(answer["action"] in ("A", "B"), "action")
        frozen = json.dumps(answer, sort_keys=True, allow_nan=False)
        if len(twins) < 2:
            twins.append(frozen)
        else:
            _require(frozen == twins[i], "identical feedback changed output")
    outputs = [json.loads(t) for t in twins]
    actions = [o["action"] for o in outputs]
    shapes, features = zip(*[_compile(o["graph"]) for o in outputs])
    query = points(64)

    def score(i, graph, action):
        law, feature = laws[i], features[graph]
        probe = ctx["probes"][actions[action]]
        z = feature(*probe)
        w = law(*probe) * z / (z*z + 1e-10)
        return sum((w*feature(*q)-law(*q))**2 for q in query) / sum(law(*q)**2 for q in query)

    return dict(first=first, actions=actions, shapes=shapes,
                own=[score(i, i, i) for i in (0, 1)],
                swap_graph=[score(i, 1-i, i) for i in (0, 1)],
                swap_action=[score(i, i, 1-i) for i in (0, 1)])


def run(adapter, *, seed, pairs=16):
    """Strict, illustrative wiring thresholds. No population inference."""
    rows = []
    try:
        _require(type(seed) is int and type(pairs) is int and pairs >= 8, "integer seed and >=8 pairs")
        rng = random.Random(seed)
        for _ in range(pairs):
            rows.append(_pair(adapter, rng))
    except Exception as exc:
        return dict(verdict="INVALID", rows=rows, reason=f"{type(exc).__name__}: {exc}")
    hits = sum(r["actions"][0] != r["actions"][1] and r["shapes"][0] != r["shapes"][1]
               and max(r["own"]) < .2 and min(r["swap_graph"] + r["swap_action"]) > .5 for r in rows)
    verdict = "INCONCLUSIVE"
    if all(r["actions"][0] == r["actions"][1] and r["shapes"][0] == r["shapes"][1]
           and r["own"] == r["swap_graph"] for r in rows):
        verdict = "NO_EFFECT"
    elif hits >= .8*pairs:
        verdict = "SUPPORTED_DIAGNOSTIC"
    return dict(verdict=verdict, rows=rows, reason=f"{hits}/{pairs} pairs cleared both swaps")
