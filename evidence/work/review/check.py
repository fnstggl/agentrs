"""Independent check of the single D09 historical replay and collision, from evidence/."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(obj):
    return sha256(json.dumps(obj).encode()).hexdigest()


def target(x, carry):
    # Evaluation only. Channels zero and one form a little-endian digit.
    c, y = divmod(carry + (x & 3) + (x >> 2), 2)
    return y, c


def run(step, word):
    state = 0
    out = []
    for x in word:
        y, state = step(x, state)
        out.append(y)
    return out


def collision(w, data):
    t = w["greedy"]
    compatible = w["compatible"]
    for table in [t, *compatible]:
        require(all(run(lambda x, s: table[s][x], a) == b for a, b in data), "paid responses")
    # Pairwise incompatible histories: each pair has an observed common
    # suffix with distinct replies. Hence the four-state examples are minimal.
    clique = [[], [6], [3, 3, 5], [4, 5, 7, 5, 7, 5, 7]]

    for a, b in combinations(clique, 2):
        def suffix(prefix):
            return {tuple(x[len(prefix):len(prefix)+j]): y[len(prefix):len(prefix)+j]
                    for x, y in data if x[:len(prefix)] == prefix for j in (1, 2)}
        left, right = suffix(a), suffix(b)
        require(any(left[k] != right[k] for k in left.keys() & right.keys()), "state lower bound")
    require(len(compatible) == 2 and all(len(m) == 4 for m in compatible), "minimum")
    for n in range(1, len(w["future"]) + 1):
        for word in product(range(8), repeat=n):
            predictions = [run(lambda x, s: table[s][x], word) for table in compatible]
            if predictions[0] != predictions[1]:
                require(list(word) == w["future"] and predictions == w["forecasts"], "separation")
                break
        else:
            continue
        break
    else:
        raise ValueError("no disagreement")
    visited = {(0, 0): []}
    queue = [(0, 0)]
    losses = 0
    counts = defaultdict(Counter)
    for s, c in queue:
        for x, (actual, after) in enumerate(t[s]):
            y, carry = target(x, c)
            counts[s, x][y] += 1
            losses += y != actual
            if (after, carry) not in visited:
                queue.append((after, carry))
                visited[after, carry] = visited[s, c] + [x]
    floor = sum(min(hist[0], hist[1]) for hist in counts.values())
    require((8 * len(visited), losses, floor, 0) == tuple(w[k] for k in ("n", "errors", "floor", "split_floor")),
            "loss decomposition")
    choices = [(visited[s, c], visited[s, d]) for s, c in visited for z, d in visited
               if s == z and c % 2 != d % 2]
    shortest = min(choices, key=lambda ab: (sum(map(len, ab)), ab))
    require(list(shortest) == w["histories"], "minimum total length")
    for j, prefix in enumerate(shortest):
        state, = w["z"][0]
        x = w["z"][1]
        require(visited[state, w["split"][j]] == prefix, "same key")
        require(run(target, prefix + [x])[-1] == w["required"][j], "required")
        require(t[state][x][0] == w["deployed"][j], "emitted")
    return dict(states_min=4, incompatible=clique, shortest_total=shortest,
                shortest_max=min(choices, key=lambda ab: (max(map(len, ab)), ab)),
                errors=losses, floor=floor, transitions=8 * len(visited))


def solve(data):
    # Independent specialization for these two actual searches. All eight
    # input bits are pinned at reset and the only reversible gate is XOR.
    base = [next(y[0] for x, y in data if x[0] == i) for i in range(8)]
    traces = []
    counts = [Counter() for _ in range(16)]
    pinned = {}
    for inputs, outputs in data:
        u = [base[x] ^ y for x, y in zip(inputs, outputs)]
        require(u[0] == 0, "reset")
        keys = [x + 8 * b for x, b in zip(inputs[:-1], u)]
        pinned[keys[0]] = u[1]
        for i, b in zip(keys, u[1:]):
            counts[i][b] += 1
        traces.append((keys, u[1:]))
    choices = []
    for i, hist in enumerate(counts):
        order = sorted((0, 1), key=lambda b: -hist[b])
        choices.append([pinned[i]] if i in pinned else order if len(hist) == 2 else order[:1])
    bill = Counter(rows=47 * len(data), proposals=1)
    valid = []
    for mask in product(*choices):
        bill["proposals"] += 1
        cells = defaultdict(set)
        starts = {}
        for k, u in traces:
            v = [b ^ mask[i] for i, b in zip(k, u)]
            if starts.setdefault(k[0], v[1]) != v[1]:
                bill["reject_reset"] += 1
                break
            for i, z, b in zip(k, v, v[1:]):
                cells[i + 16 * z].add(b)
                bill["rows"] += 1
        else:
            if any(len(bits) > 1 for bits in cells.values()):
                bill["reject_ambiguity"] += 1
            else:
                last = [int(1 in cells.get(i, ())) for i in range(32)]
                valid.append(([base, list(mask), last], 32 - len(cells)))
    require(len(valid) == 1, "one residual fit")
    model, blanks = valid[0]
    return model, dict(bill, solutions=1, empty_terminal=blanks)


def program(m):
    def step(x, s):
        y = m[0][x] ^ (s & 1)
        u = m[1][x + 8 * (s & 1)] ^ (s >> 1)
        v = m[2][x + 8 * s]
        return y, u + 2 * v
    return step


def graph(m):
    # D01 canonical layout for a two-register XOR realization.
    nodes = [["input"], ["constant", 0], ["read", 0], ["read", 1],
             ["gather", 0, m[0]], ["affine", 2, 2, 0], ["combine", 4, 5],
             ["gather", 6, [0, 1, 1, 0]], ["affine", 2, 8, 0], ["combine", 0, 8],
             ["gather", 9, m[1]], ["affine", 3, 2, 0], ["combine", 10, 11],
             ["gather", 12, [0, 1, 1, 0]], ["affine", 3, 16, 0], ["combine", 9, 14],
             ["write", 0, 13], ["gather", 15, m[2]], ["write", 1, 17]]
    return sha256(json.dumps(dict(initial=[0, 0], nodes=nodes, out=7), separators=(",", ":")).encode()).hexdigest()


def next_pair(model, observations):
    seen = set()
    step = program(model)
    for x, _ in observations:
        s = 0
        for a in x[:-2]:
            seen.add(8 * s + a)
            s = step(a, s)[1]
    if len(seen) == 32:
        return None, None
    for n in range(1, 5):  # four states, hence shortest path at most three
        for word in product(range(8), repeat=n):
            s = 0
            for a in word[:-1]:
                s = step(a, s)[1]
            k = 8 * s + word[-1]
            if k not in seen:
                probe = [*word, 0, 0]
                alt = [*model[:2], model[2].copy()]
                alt[2][k] ^= 1
                return [probe, [run(step, probe), run(program(alt), probe)], k], alt
    return None, None


def replay(r, data):
    require(r["prior"] == [6, 14] and len(r["paid"]) == 4, "supplier")
    past = data[:12]
    m, cost = solve(past)
    bills = [cost]
    profiles = []
    for i in range(12, 17):
        probe, alt = next_pair(m, past) if i != 16 else (None, None)
        step = program(m)
        profiles.append(dict(n=i, graph=graph(m), state=digest([[m, 6], past]), searches=len(bills),
                             classes=[graph(m)] + ([graph(alt)] if alt else []), forecast=probe,
                             deployed=digest([run(step, a) for a in product(range(8), repeat=3)])))
        if i == 16:
            break
        word = data[i][0].copy()
        if probe:
            word[:len(probe[0])] = probe[0]
        x, y = r["paid"][i - 12]
        require(x == word and y == run(target, x), "action and reply")
        past.append([x, y])
        if alt and y[:len(probe[0])] == probe[1][1]:
            m = alt
        if y != run(program(m), x):
            m, cost = solve(past)
            bills.append(cost)
    require(bills == r["search"] and profiles == r["prefixes"], "inference or forecast")
    for x, y in past + data[16:]:
        require(run(step, x) == y, "identity refit")
    require(r["refit"] == [[2, 0], [2, 0]], "refit")
    # Constructive bisimulation to carry. Here the learned state equals it.
    require(r["exact"] and all(step(x, s) == target(x, s)
                               for s in range(4) for x in range(8)), "exactness")
    return dict(prefixes=len(profiles), candidates=sum(b["proposals"] for b in bills),
                search_rows=sum(b["rows"] for b in bills), all_input_transitions=32)


def main():
    obj = json.loads(Path("work/regression.json").read_text())
    r, w = obj["replay"], obj["witness"]
    require(r["seed"] == w["seed"] == 572080 and w["w"] == [1, 2, 1], "fixture")
    rng = Random(572080)
    words = [[i % 8] + [rng.randrange(8) for _ in range(23)] for i in range(32)]
    data = [[x, run(target, x)] for x in words]
    print(json.dumps(dict(collision=collision(w, data[:16]), replay=replay(r, data)), sort_keys=True))


if __name__ == "__main__":
    main()
