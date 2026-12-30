"""Synthetic tests for the conventional inverse, independent of experimental data."""
from random import Random


def simulate(graph,tape,weights,offset):
    hist = [[0]*8,[0]*8]
    data = [offset]
    for sample in tape:
        values = []
        for i,(p,q,d) in enumerate(graph):
            num = 3*hist[-1][i]+2*hist[-1-d][p]+hist[-1][q]+16*sample[i]
            values.append(round(num/8))
        data.append(offset+sum(v*w for v,w in zip(values,weights)))
        hist.append(values)
    return data


def fixture(seed,delayed=False,length=32):
    rng = Random(seed+5862430)
    weights = rng.sample([1,1,2,2,3,3,4,4],8)
    offset = rng.randint(-8,8)
    delay = rng.sample(range(8),3)
    graph = [[*rng.sample([j for j in range(8) if j!=i],2),int(delayed and i in delay)]
             for i in range(8)]
    rows = []
    for j in range(length):
        tape = [[rng.randrange(-1,2) for _ in range(8)] for _ in range(8)]
        if not j:
            tape[:7] = [[0]*8]*7
        rows.append([tape,simulate(graph,tape,weights,offset)])
    return graph,weights,rows

if __package__:
    from .thermal_inverse import solve
else:
    from thermal_inverse import solve


def shared_rows(delayed):
    # The first two zones have identical inputs and transitions. Swapping
    # their two unequal coefficient roles downstream leaves all traces intact.
    _,weights,rows = fixture(101)
    graph = [[2,3,0],[2,3,0],[0,1,0],[4,5,0],[5,6,delayed],[6,7,delayed],
             [7,2,delayed],[2,3,0]]
    for tape,y in rows:
        for u in tape:
            u[1] = u[0]
        y[:] = simulate(graph,tape,weights,1)
    return graph,weights,rows


def check():
    result = {}
    for j in range(8):
        for d in (0,1):
            target,weights,rows = fixture(j,d)
            for n in (16,32):
                graph,counts = solve(rows[:n],weights)
                result[f'{j}/{d}/{n}'] = dict(counts,recovered=graph==target)
    # Separate small-prefix stress check, including any censored runs.
    for j in range(3):
        target,weights,rows = fixture(j,True)
        graph,counts = solve(rows[:8],weights)
        result[f'{j}/1/8'] = dict(counts,recovered=graph==target)
    return result


if __name__=='__main__':
    import json
    print(json.dumps(check(),sort_keys=True,separators=(',',':')))
