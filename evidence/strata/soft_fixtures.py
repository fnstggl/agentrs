"""Small independent, public examples for the nonphysical strip estimator."""
from hashlib import sha256
import json
from random import Random

if __package__:
    from . import soft
else:
    import soft


def make(seed, budget, mode):
    rng = Random(72198047+seed)
    def walk():
        h = [rng.randrange(12)]
        for _ in range(15):
            h.append(max(0, min(11, h[-1]+rng.randrange(3)-1)))
        return h
    centers = [walk(), walk()]
    def response(word):
        count = 0
        prev = False
        for token in word:
            i, j = divmod(token, 12)
            hit = token != 192 and any(abs(c[i]-j) <= 1 for c in centers)
            count += int(hit and not (mode and prev))
            prev = hit
        return count
    def random_word(n):
        return [rng.randrange(192) for _ in range(n)]
    queries = [[192]*32]+[[v for t in random_word(16) for v in (t, 192)] for _ in range(7)]
    queries += [random_word(32) for _ in range(24)]
    probes = [random_word(48) for _ in range(128)]
    probes += [[12*x+y for _ in range(3) for x, y in enumerate(walk())] for _ in range(128)]
    return [[q, response(q)] for q in queries[:budget]], probes, list(map(response, probes))


def results():
    for seed in range(4):
        for mode in (0, 1):
            for budget in (16, 32):
                rows, words, truth = make(seed, budget, mode)
                spec, info = soft.solve(rows)
                vm = soft.build(spec)
                values = soft.batch(spec, words).tolist()
                for j in (0, 127, 128, 255):
                    if vm.run(words[j])[-1] != values[j]:
                        raise ValueError('D01 parity')
                errs = [abs(a-b) for a, b in zip(values, truth)]
                yield dict(seed=seed, budget=budget, mode=mode, selected=info['mode'],
                           paid_misses=info['paid_misses'], iterations=info['iterations'],
                           uniform=[errs[:128].count(0), sum(errs[:128])],
                           walks=[errs[128:].count(0), sum(errs[128:])],
                           code=sha256(vm.dump().encode()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(list(results()), sort_keys=True, indent=2))
