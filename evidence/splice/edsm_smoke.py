"""Small reproducible check on independently generated public fixtures."""
from json import dumps
from random import Random

if __package__:
    from .edsm import fit
else:
    from edsm import fit


def run(table, word):
    state = 0
    for a in word:
        state = table[3 * state + a]
    return state


def fixture(k, seed, fixed):
    rng = Random(seed)
    while True:
        hidden = [rng.randrange(k) for _ in range(3 * k)]
        bits = [rng.randrange(2) for _ in range(k)]
        reached = [0]
        for x in reached:
            for t in hidden[3*x:3*x+3]:
                if t not in reached:
                    reached.append(t)
        if len(reached) == k and len(set(bits)) > 1:
            break
    samples = {}
    while len(samples) < 160:
        length = 8 if fixed else rng.randint(1, 8)
        word = tuple(rng.randrange(3) for _ in range(length))
        samples[word] = bits[run(hidden, word)]
    return list(samples.items())


def check():
    records = []
    for fixed in [False, True]:
        for k in (3, 4, 5):
            for i in range(3):
                seed = 420010 + 10 * k + i
                rows = fixture(k, seed, fixed)
                for n in [16, 32]:
                    paid = rows[:n]
                    answer = fit(3, paid)
                    table, stats = answer['table'], answer['stats']
                    record = {name: stats[name] for name in (
                        'states', 'greedy_states', 'attempts', 'unions', 'excluded_through',
                        'work_capped', 'pool_capped', 'pool', 'status'
                    )}
                    if table is not None:
                        majority = int(sum(b for _, b in paid) * 2 > n)
                        labels = {run(table, word): b for word, b in paid}
                        assert all(labels[run(table, word)] == b for word, b in paid)
                        record['correct'] = sum(labels.get(run(table, word), majority) == bit
                                                for word, bit in rows[32:])
                    records.append(dict(k=k, seed=seed, fixed=fixed, n=n, **record))
    return records


if __name__ == '__main__':
    print('[\n' + ',\n'.join(dumps(x, sort_keys=True) for x in check()) + '\n]')
