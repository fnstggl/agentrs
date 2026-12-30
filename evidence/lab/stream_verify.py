"""Verify an exported stream editor on public synthetic devices.

Only the host and D01 interpreter are shared with the trial. Refit every table
from the recorded outputs. Independently check both live exports, every changed
edge, every paid answer and the materialized transition system. Enumerate state
pairs instead of sampling evaluation words. No solver or buyer imports.
"""
from collections import deque
from pathlib import Path
import json
import subprocess
import sys


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _host(seed, kind):
    from .worlds.stream_edit import commissioning, device
    return commissioning(seed), device(seed, kind)[1]


def _indices(seq, n):
    return isinstance(seq, (list, tuple)) and all(type(v) is int and 0 <= v < n for v in seq)


def _valid(graph):
    return (isinstance(graph, list) and 0 < len(graph) <= 4096 and
            all(_indices(row, len(graph)) and len(row) == 4 for row in graph))


def _walk(table, word):
    state = 0
    yield state
    for letter in word:
        state = table[state][letter]
        yield state


def _fit(table, rows):
    counts = [[0] * 4 for _ in table]
    for word, reply in rows:
        for state, v in zip(_walk(table, word), reply, strict=True):
            counts[state][v] += 1
    return [c.index(max(c)) for c in counts]


def _score(table, labels, hidden, length=14):
    """Exact equivalence at every reachable pair, then count length-L paths.

    Duplicate successors matter for probability. Keep one entry per input.
    """
    true, outputs = hidden['graph'], hidden['labels']
    queue = deque([(0, 0)])
    next_pair = {}
    same = {}
    while queue:
        i, j = pair = queue.popleft()
        if pair in next_pair:
            continue
        same[pair] = labels[i] == outputs[j]
        next_pair[pair] = list(zip(table[i], true[j], strict=True))
        queue.extend(next_pair[pair])
    mass = {(0, 0): 1}
    for _ in range(length):
        later = {}
        for pair, n in mass.items():
            for dest in next_pair[pair]:
                later[dest] = later.get(dest, 0) + n
        mass = later
    require(sum(mass.values()) == 4 ** length, 'probability mass')
    hits = sum(n for pair, n in mass.items() if same[pair])
    return [hits / 4 ** length, all(same.values())]


# This worker receives only the artifact, number of states and command words.
# In particular it never sees answers, expected states, or the source machine.
_CHILD = """
import json, runpy, sys
raw, size, words = json.load(sys.stdin)
p = runpy.run_path(sys.argv[1])['Program'].load(raw)
all_steps = [[p.step((i,), a) for a in range(4)] for i in range(size)]
json.dump([p.initial, all_steps, [p.run(w + [0]) for w in words]], sys.stdout)
"""


def _deploy(raw, size, words, clean):
    if clean:
        path = Path(__file__).resolve().with_name('graph.py')
        result = subprocess.check_output(
            [sys.executable, '-I', '-B', '-S', '-c', _CHILD, str(path)],
            input=json.dumps([raw, size, words]), text=True, timeout=30)
        return json.loads(result)
    from .graph import Program
    p = Program.load(raw)
    steps = [[p.step((i,), a) for a in range(4)] for i in range(size)]
    return p.initial, steps, [p.run(list(w) + [0]) for w in words]


def _verify_export(raw, graph, labels, words, clean):
    initial, steps, readings = _deploy(raw, len(graph), words, clean)
    require(tuple(initial) == (0,), 'wrong reset')
    for i, row in enumerate(steps):
        for a, (dst, y) in enumerate(row):
            require(tuple(dst) == (graph[i][a],) and y == labels[i],
                    'deployed table or fresh readout differs')
    for word, readings_one in zip(words, readings, strict=True):
        require(readings_one == [labels[s] for s in _walk(graph, word)],
                'bad execution trace')


def _verify_cut(graphs, edge):
    live = graphs['live']
    require(graphs['restored'] == live, 'restoration differs from live graph')
    expected = [list(row) for row in live]
    if edge is not None:
        require(_indices(edge, max(len(live), 4)) and len(edge) == 4, 'malformed edge')
        i, a, old, new = edge
        require(i < len(live) and a < 4 and old == live[i][a] and
                old != new and new < len(live), 'inconsistent edge')
        expected[i][a] = new
    require(graphs['cut'] == expected, 'cut must match the one recorded edge')


def audit(row, clean=True):
    """Return arm -> budget string -> [terminal accuracy, all-input equality]."""
    data, graphs, late = row['data'], row['graphs'], row.get('late', {})
    require({'live', 'cut', 'restored'} <= graphs.keys(), 'missing causal arms')
    require(not (graphs.keys() & late.keys()), 'late arm overwrites a frozen arm')
    require(all(_valid(t) for t in [*graphs.values(), *late.values()]), 'bad transitions')
    _verify_cut(graphs, row['edge'])
    prefix, hidden = _host(row['seed'], row['kind'])
    require(len(data) == 32 and len(prefix) == 8, 'bad evidence count')
    for j, (word, reply) in enumerate(data):
        require(_indices(word, 4) and _indices(reply, 4), 'invalid command or response')
        if j < 8:
            require(tuple(word) == tuple(prefix[j]), 'commissioning word changed')
        else:
            require(len(word) == (10 if j < 16 else 12), 'wrong command budget')
        require(list(reply) == [hidden['labels'][s] for s in _walk(hidden['graph'], word)],
                'transcript does not match host')
    # Additional probes exercise the reset and the dummy terminal read on unseen lengths.
    probes = [list(w) for w, _ in data] + [[], list(range(4)) * 4, [3, 2, 1, 0] * 4]
    scores = {}
    for arm, table in {**graphs, **late}.items():
        scores[arm] = {}
        for n in ((32,) if arm in late else (16, 32)):
            labels = _fit(table, data[:n])
            if arm == 'live':
                _verify_export(row['programs'][str(n)], table, labels, probes, clean)
            scores[arm][str(n)] = _score(table, labels, hidden)
    return scores
