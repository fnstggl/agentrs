"""A discrete-event production line. Holds physical workers, queues and jobs."""
from collections import deque
from heapq import heappop, heappush
from itertools import count
from random import Random
from lab.graph import check

KINDS = ('keep', 'invert', 'reroute', 'join', 'block')


def systems(g):
    rng = Random(7021610+g)
    order = rng.sample(range(12), 12)
    block = sorted(rng.sample(range(11), 4))
    sign = 1-2*rng.randrange(2)
    line = ['serial', list(range(12)), []]
    return dict(keep=(line, 1), invert=(line, -1), reroute=(['serial', order, []], sign),
                join=(['join', order, []], sign), block=(['block', order, block], sign))


def simulate(system, jobs):
    (kind, order, blocked), sign = system
    jobs = list(jobs)
    check(1 <= len(jobs) <= 8 and sign in (-1, 1))
    check(kind in ('block', 'join', 'serial') and sorted(order) == list(range(12)))
    check((kind == 'block' and len(set(blocked)) == len(blocked) == 4
           and set(blocked) <= set(range(11))) or (kind != 'block' and not blocked))
    events = []
    sequence = count()
    clock = 0
    for j, row in enumerate(jobs):
        check(len(row) == 13 and all(type(i) is int for i in row)
              and 0 <= row[0] <= 72 and all(0 <= v <= 6 for v in row[1:]))
        clock += row[0]
        heappush(events, (clock, next(sequence), -1, j))
    queue = [deque() for _ in order]
    busy = [None]*12
    together = [0]*len(jobs)
    results = [None]*len(jobs)

    def start(i):
        while busy[i] is None and queue[i]:
            j, holder = queue[i].popleft()
            busy[i] = j
            end = clock + jobs[j][order[i]+1]
            heappush(events, (end, next(sequence), i, j))
            if holder is None:
                break
            check(busy[holder] == j)
            busy[holder] = None
            i = holder

    def submit(i, j, holder=None):
        queue[i].append((j, holder))
        start(i)

    while events:
        clock, _, i, j = heappop(events)
        if i == -1:
            submit(0, j)
            if kind == 'join':
                submit(4, j)
            continue
        check(busy[i] == j)
        if i in blocked:
            submit(i+1, j, i)
            continue
        if i == 11:
            check(results[j] is None)
            results[j] = sign*clock
        elif kind == 'join' and i in (3, 7):
            together[j] += 1
            if together[j] == 2:
                submit(8, j)
        else:
            submit(i+1, j)
        busy[i] = None
        start(i)
    check(all(t is not None for t in results) and all(w is None for w in busy))
    check(all(not q for q in queue))
    return results


def initial(i):
    check(i in (0, 1))
    return [[72]+[6*int(r == 6*i+j) for r in range(12)] for j in range(6)]


def port(system):
    purchases = 0
    def inspect(lot):
        nonlocal purchases
        check(len(lot) == 6 and purchases < 32)
        if purchases < 2:
            check(lot == initial(purchases))
        y = simulate(system, lot)
        purchases += 1
        return y
    return inspect


def draw(rng, n):
    return [[rng.randrange(7) for _ in range(13)] for _ in range(n)]


def tests(g):
    rng = Random(7031610+g)
    return [draw(rng, 8) for _ in range(128)]
