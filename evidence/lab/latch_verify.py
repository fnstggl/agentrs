"""Independent replay of recorded latch refits and deployment.

Only the D01 Program interpreter is shared with the experiment. The transcript
and the scored questions are inputs to this audit, not evidence of how they were
sampled. The deployed process receives only serialized code and input commands.
"""
import json
from pathlib import Path
import subprocess
import sys

from .graph import Program


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _between(x, limit):
    return type(x) is int and 0 <= x < limit


def _transition(graph):
    """Materialize all 32 (state, command) transitions from the reported pins."""
    if graph is None:
        return [[x % 2 for x in range(16)] for _ in (0, 1)]
    _require(type(graph) in (list, tuple) and len(graph) == 6, "bad latch")
    inner, a, b, c, d, root = graph
    _require(_between(inner, 256) and _between(root, 256), "invalid mask")
    _require(all(_between(j, 4) for j in (a, b, c, d)), "invalid pin")
    table = [[], []]
    for x in range(16):
        pins = [(x >> j) & 1 for j in (a, b, c, d)]
        index = 4 * pins[0] + 2 * pins[1] + pins[2]
        z = (inner >> index) & 1
        for state in (0, 1):
            table[state].append((root >> (4*z + 2*pins[3] + state)) & 1)
    return table


def _trace(table, word):
    state = 0
    states = []
    for symbol in word:
        state = table[state][symbol]
        states.append(state)
    return states


def _fit(states, labels):
    """One vote per terminal observation. Unvisited and tied states emit 0."""
    counts = [[0, 0], [0, 0]]
    for s, y in zip(states, labels, strict=True):
        counts[s][y] += 1
    return [int(one > zero) for zero, one in counts]


def _deploy(raw, words, clean):
    if not clean:
        program = Program.load(raw)
        return [program.run(word) for word in words]
    child = """
import json, runpy, sys
raw, words = json.load(sys.stdin)
program = runpy.run_path(sys.argv[1])['Program'].load(raw)
json.dump([program.run(w) for w in words], sys.stdout)
"""
    result = subprocess.check_output(
        [sys.executable, "-I", "-B", "-S", "-c", child,
         str(Path(__file__).resolve().with_name("graph.py"))],
        input=json.dumps([raw, words]), text=True)
    return json.loads(result)


def audit(row, clean=False):
    """Verify both budgets, the specific edge cut and every live output step."""
    data, questions, arms = row['data'], row['questions'], row['arms']
    _require(len(data) == 32 and len(questions) == 256, "wrong observation count")
    words, labels = zip(*(list(data) + list(questions)), strict=True)
    _require(all(_between(y, 2) for y in labels), "invalid terminal label")
    _require(all(type(w) in (tuple, list) and 0 < len(w) <= 4096
                 and all(_between(x, 16) for x in w) for w in words), "bad command")
    _require({'live', 'cut', 'restore'} <= arms.keys(), "missing intervention")
    live = arms['live']
    _transition(live)
    expected_cut = None if live is None else [240, *live[1:]]
    _require(arms['cut'] == expected_cut, "wrong edge ablation")
    _require(arms['restore'] == live, "failed edge restoration")
    for k in ('16', '32'):
        _require(arms.keys() == row['scores'][k].keys(), f"missing score at {k}")
    for name, graph in arms.items():
        table = _transition(graph)
        paths = [_trace(table, w) for w in words]
        final = [p[-1] for p in paths]
        for n in (16, 32):
            k = str(n)
            readout = _fit(final[:n], labels[:n])
            correct = sum(readout[final[i]] == labels[i] for i in range(32, 288))
            score = row['scores'][k][name]
            _require(type(score) in (int, float) and score == correct/256,
                     f"{name} at {k}: expected {correct}/256, got {score}")
            if name == 'live':
                actual = _deploy(row['programs'][k], words, clean)
                for j, (trace, states) in enumerate(zip(actual, paths, strict=True)):
                    _require(trace == [readout[s] for s in states],
                             f"export diverged at budget {k}, word {j}")
    return True
