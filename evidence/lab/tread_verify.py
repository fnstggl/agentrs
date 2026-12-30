"""Fresh terminal-only readout and independent grading of frozen Tread graphs.

One JSON job per process. No search, candidate scores or saved labels enter
the deployment. Repeated purchases cost another row.
"""
import json
import sys

from word_exact import _compare
from .export import compile_table, materialize
from .graph import Program


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON key")
    return result


def word_ok(w):
    return (type(w) is list and len(w) <= 4095 and
            all(type(a) is int and 0 <= a < 4 for a in w))


def table_ok(g):
    return (type(g) is list and 1 <= len(g) <= 32 and
            all(type(row) is list and len(row) == 4 and
                all(type(s) is int and 0 <= s < len(g) for s in row) for row in g))


def end(g, w):
    s = 0
    for a in w:
        s = g[s][a]
    return s


def tally(g, rows):
    counts = [[0, 0] for _ in g]
    for w, bit in rows:
        counts[end(g, w)][bit] += 1
    return counts


def execute(g, labels, exam, gold, target):
    program = Program.load(compile_table(g, labels).dump())
    # Check even unreachable states of a severed graph.
    observed = materialize(program, len(g))
    require(observed == dict(graph=g, labels=labels), "graph or labels changed")
    pred = [program.run(w + [0])[-1] for w in exam]
    require(pred == [labels[end(g, w)] for w in exam], "independent walk differs")
    exact = _compare(target, observed)["exact"]
    hits = sum(p == y for p, y in zip(pred, gold, strict=True))
    # Post-hoc oracle lower bound. No gold data goes to fitting.
    floor = sum(min(row) for row in tally(g, zip(exam, gold, strict=True)))
    require(hits + floor <= len(exam) and (not exact or hits == len(exam)),
            "inconsistent grade")
    return dict(hits=hits, floor=floor, exact=exact, states=len(g),
                pred="".join(map(str, pred)), labels=labels)


def grade(job, target):
    rows, exam, graphs = job["rows"], job["exam"], job["graphs"]
    require(type(rows) is list and len(rows) == 32 and
            all(type(r) is list and len(r) == 2 and word_ok(r[0])
                and type(r[1]) is int and r[1] in (0, 1) for r in rows), "bad paid trace")
    require(type(exam) is list and len(exam) == 256 and all(map(word_ok, exam)),
            "bad exam")
    seen = set(map(tuple, exam))
    require(len(seen) == 256 and all(tuple(w) not in seen for w, _ in rows),
            "duplicate or purchased exam word")
    require(type(graphs) is dict and graphs and
            all(type(name) is str and name and table_ok(g) for name, g in graphs.items()),
            "bad frozen graph")
    for key in ("only16", "only32"):
        xs = job[key]
        require(type(xs) is list and all(type(x) is str and x in graphs for x in xs)
                and len(xs) == len(set(xs)), "bad horizon filter")
    require(set(job["only16"]).isdisjoint(job["only32"]), "excluded at both caps")

    def truth(w):
        return target["labels"][end(target["graph"], w)]

    require(all(truth(w) == bit for w, bit in rows), "paid label mismatch")
    gold = [truth(w) for w in exam]
    cache = {}
    report = {}
    for name, g in graphs.items():
        report[name] = {}
        for k, excluded in ((16, job["only32"]), (32, job["only16"])):
            if name in excluded:
                continue
            counts = tally(g, rows[:k])
            labels = [int(b > a) for a, b in counts]
            key = (tuple(map(tuple, g)), tuple(labels))
            if key not in cache or name=="restored":
                cache[key] = execute(g, labels, exam, gold, target)
            report[name][str(k)] = dict(cache[key], occupied=sum(a + b > 0 for a, b in counts))
    return report


def verify(job):
    from .worlds.tread import device
    require(type(job) is dict and
            set(job) == {"history", "job", "kind", "rows", "exam", "graphs", "only16", "only32"},
            "bad job fields")
    require(type(job["history"]) is int and type(job["job"]) is int and
            type(job["kind"]) is str, "bad device handle")
    return grade(job, device(job["history"], job["job"], job["kind"]))


if __name__ == "__main__":
    data = json.load(sys.stdin, object_pairs_hook=unique_object)
    print(json.dumps(verify(data), separators=(",", ":"), sort_keys=True))
