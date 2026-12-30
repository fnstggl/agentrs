"""Independent G2 relay grader. Only the D01 interpreter is shared.

A context is four base-4 symbols, oldest first. Bit c in a truth table is the
answer at context c. Fit from zero on *every* observed symbol, including repeats.
Never read a target in the readout fitter, nor use a stored class partition.
"""
from itertools import product
from pathlib import Path
import json
import subprocess
import sys

from .graph import Program

WORDS = tuple(product(range(4), repeat=4))


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _integer(x, bound):
    _check(type(x) is int and 0 <= x < bound, "out of range or non-integer")
    return x


def _eval(node, context):
    if type(node) is int:
        return (context >> _integer(node, 8)) & 1
    _check(type(node) in (tuple, list) and len(node) == 4, "bad circuit node")
    mask = _integer(node[0], 256)
    address = 0
    for branch in node[1:]:
        address = 2 * address + _eval(branch, context)
    return (mask >> address) & 1


def truth(graph):
    """Interpret the unlabelled circuit directly, without array or learner code."""
    return sum(_eval(graph, c) << c for c in range(256))


def _contexts(word):
    context = 0
    for a in word:
        context = (4 * context + _integer(a, 4)) % 256
        yield context


def fit(graph, records):
    """Majority at each of the two readout entries. Unseen and tied yield 0."""
    votes = [0, 0]
    for word, outputs in records:
        _check(len(word) == len(outputs) > 0, "one observation per command")
        for c, y in zip(_contexts(word), outputs):
            votes[_eval(graph, c)] += 2 * _integer(y, 2) - 1
    return [int(v > 0) for v in votes]


def _run(raw, words, clean):
    if not clean:
        program = Program.load(raw)
        return [program.run(w) for w in words]
    # Only the public serialized artifact and input symbols enter this process.
    child = """
import json, runpy, sys
raw, words = json.load(sys.stdin)
model = runpy.run_path(sys.argv[1])['Program'].load(raw)
json.dump([model.run(w) for w in words], sys.stdout)
"""
    result = subprocess.check_output(
        [sys.executable, "-I", "-B", "-S", "-c", child,
         str(Path(__file__).resolve().with_name("graph.py"))],
        input=json.dumps([raw, words]), text=True)
    return json.loads(result)


def verify(graph, records, program_string, target_mask_int, *, clean=False):
    """Check deployment and return exact uniform four-symbol terminal accuracy."""
    records = list(records)
    labels = fit(graph, records)
    partition = truth(graph)
    target = _integer(target_mask_int, 1 << 256)
    words = WORDS + tuple(w for w, _ in records)
    traces = _run(program_string, words, clean)
    for w, trace in zip(words, traces, strict=True):
        expected = [labels[(partition >> c) & 1] for c in _contexts(w)]
        _check(trace == expected, f"export mismatch for {w}: {trace} vs {expected}")
    return sum(traces[c][-1] == (target >> c) & 1 for c in range(256)) / 256


def _remove_edge(graph):
    if type(graph) is int:
        return graph
    changed = list(graph)
    for j in range(1, 4):
        if isinstance(graph[j], (list, tuple)):
            changed[j] = graph[j][1]
            break
    else:
        changed[1] = graph[2]
    return changed


def audit(row, *, clean=False):
    """Audit one saved recipient. No replay of the buyer or task generation.

    The recorded target is a grading reference, not proof that a draw was honest.
    The live export must execute. Other arms are reconstructed from geometry.
    """
    data, events = row['data'], row['events']
    target = _integer(int(row['truth'], 16), 1 << 256)
    _check(len(data) == 32 and len(events) == 8, "wrong budget")

    def observed(records, arm):
        seen = set()
        for i, (word, labels) in enumerate(records):
            contexts = list(_contexts(word))
            _check(contexts and list(labels) == [(target >> c) & 1 for c in contexts],
                   f"{arm} record {i} disagrees with target")
            seen.update(contexts)
        return seen

    # A single common mask removes all contexts, including prefixes, observed
    # in any of the live 32 traces. Never derive separate masks per budget.
    unseen = set(range(256)) - observed(data, 'live')
    if 'count' in row:
        _check(len(unseen) == row['count'], "wrong held-out count")
    for i, event in enumerate(events, 8):
        _check(list(event['word']) == list(data[i][0]), f"wrong purchase at {i}")
    graph = row['graph']
    _check(_remove_edge(graph) == row['cut'], "wrong edge removed")
    _check(row['restored'] == graph, "failed restoration")
    tables = {}

    omitted = object()

    def check_scores(sample, name, candidate, score=omitted, held_out=omitted):
        key = json.dumps(candidate)
        if key not in tables:
            tables[key] = truth(candidate)
        table = tables[key]
        readout = fit(candidate, sample)
        misses = {c for c in range(256)
                  if readout[(table >> c) & 1] != ((target >> c) & 1)}
        if score is not omitted:
            _check(score == 1 - len(misses)/256, f"wrong {name} score")
        if held_out is not omitted:
            _check(unseen and held_out == 1 - len(misses & unseen)/len(unseen),
                   f"wrong {name} unseen score")

    def panel(k, arms, scores, masked):
        _check(arms and arms.keys() == scores.keys(), f"missing score or graph at {k}")
        if masked is not None:
            _check(arms.keys() == masked.keys(), f"missing unseen score at {k}")
        for name, candidate in arms.items():
            check_scores(data[:k], f"{name} at {k}", candidate, scores[name],
                         omitted if masked is None else masked[name])

    if 'cross' in row:
        cross = row['cross']
        check_scores(data[16:], 'early fit late', graph, held_out=cross['early_fit_late'])
        check_scores(data[:16], 'late fit early', cross['reverse'],
                     held_out=cross['late_fit_early'])
    if row.get('early') is not None:
        early = row['early']
        panel(8, early['arms'], early['scores'], early['unseen'])
    if 'initial' in row:
        check_scores(data[:8], 'initial', row['arms']['16']['prefix'], row['initial'])
    for k in ('16', '32'):
        arms, scores = row['arms'][k], row['scores'][k]
        _check(arms['live'] == graph and arms['cut'] == row['cut']
               and arms['restore'] == graph, f"changed graph at {k}")
        deployed = verify(graph, data[:int(k)], row['programs'][k], target, clean=clean)
        _check(deployed == scores['live'], f"wrong deployment score at {k}")
        panel(int(k), arms, scores, row['unseen'][k] if 'unseen' in row else None)

    # Each alternate buyer acquired its own middle block. Only the original
    # eight and final sixteen measurements are shared with the live buyer.
    for name, arm in row.get('alternatives', {}).items():
        middle = arm['data']
        _check(len(middle) == 8, f"wrong {name} budget")
        observed(middle, name)
        sample = data[:8] + middle
        check_scores(sample, f"{name} buyer at 16", arm['graph'], arm['quality'])
        check_scores(sample + data[16:], f"{name} buyer at 32", arm['graph'], arm['late'])
    return True
