"""Reconstruct the three training histories directly from public seeds."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from lab.future_pairs import PairNet

ROOT = Path('splice')
SUFFIXES = tuple((s,) for s in range(3)) + tuple(product(range(3), repeat=2))


def digest(x):
    return sha256(json.dumps(x, separators=(',', ':'), sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def datahash(items):
    return sha256(b''.join(np.asarray(x).tobytes() for x in items)).hexdigest()


def check(condition):
    if not condition:
        raise ValueError('training review mismatch')


def request_set(random, n):
    ws = [(x,) for x in random.sample([0, 1, 2], 3)]
    while len(ws) < n:
        if len(ws) % 2:
            options = list(filter(lambda word: len(word) != 8, ws))
            extra = random.choice(options) + (random.randrange(3),)
        else:
            extra = tuple(random.randrange(3) for _ in range(random.randrange(2, 9)))
        if extra not in ws:
            ws.append(extra)
    return ws


def classes(trans, labels):
    # Refine the behavioural equivalence partition, retaining the first
    # stable partition even when the device has unreachable states.
    old = tuple(labels)
    for r in range(len(labels)):
        keys = {}
        new = tuple(keys.setdefault((labels[i], *(old[x] for x in row)), len(keys))
                    for i, row in enumerate(trans))
        if len(keys) == len(set(old)):
            return new, r
        old = new
    raise ValueError('unstable partition')


def behavior(trans, labels, start=0):
    # Compare response functions on NONEMPTY words only. Ignore the initial
    # emission. Canonicalize reachable successor classes in access order.
    color, rounds = classes(trans, labels)
    check(rounds <= 2)
    index, queue, out = {}, [], []
    def encode(row):
        for q in row:
            if color[q] not in index:
                index[color[q]] = len(index)
                queue.append(q)
        return tuple(index[color[q]] for q in row)
    out.append(encode(trans[start]))
    for q in queue:
        out.append((labels[q], *encode(trans[q])))
    return tuple(out), color


def composition_functions():
    found = set()
    for order in permutations(range(3)):
        trans = []
        for x, y in product(range(2), repeat=2):
            operations = (2 * (1 - x) + y, 3 * x, 0)
            trans.append(tuple(operations[o] for o in order))
        for pulse in ((0,0,1,1), (0,1,0,1), (1,0,0,1), (0,0,0,1)):
            for flip, reset in product(range(2), range(4)):
                found.add(behavior(trans, [b ^ flip for b in pulse], reset)[0])
    return found


def sample(batch, slot):
    base = f'splice/course/{batch}/{slot}'
    dim = 3 + slot % 2
    rng = Random(base + '/device')
    trans = [[rng.randrange(dim) for _ in range(3)] for _ in range(dim)]
    labels = [rng.randrange(2) for _ in range(dim)]
    words = request_set(Random(base + '/words'), 16 if batch % 2 == 0 else 32)
    return trans, labels, words


def independent_rows(words, replies):
    """Build the inputs by directly matching the terminal suffix of a paid extension."""
    n = len(words)
    order = list(dict.fromkeys(c for w in words for c in w))
    check(sorted(order) == [0, 1, 2])
    sign = replies[words[0]]
    index = {w: i for i, w in enumerate(words)}
    tok = np.zeros((n, 8), dtype=np.int8)
    vis = np.zeros((n, 13), dtype=np.int8)
    for w, i in index.items():
        tok[i, :len(w)] = [1 + order.index(v) for v in w[::-1]]
        bit = 1 if replies[w] != sign else -1
        vis[i, 0] = bit
        for size in (1, 2):
            if w[:-size] in index:
                suffix = tuple(order.index(x) for x in w[-size:])
                vis[index[w[:-size]], 1 + SUFFIXES.index(suffix)] = bit
    return tok, vis, order, sign


def longer_conflicts(words, replies):
    # Only initial words are eligible as paid prefixes and paid extensions.
    paid = set(words)
    shared = {}
    for w in words:
        for start in range(1, len(w)+1):
            if w[:start] in paid:
                bucket = shared.setdefault(w[start:], [[], []])
                bucket[replies[w]].append(w[:start])
    def opposite(suffixes):
        return {tuple(sorted((x, y))) for s in suffixes
                for x in shared[s][0] for y in shared[s][1]}
    local = opposite(s for s in shared if len(s) <= 2)
    return 2 * len(opposite(shared) - local)


def episode(batch, slot):
    trans, labels, words = sample(batch, slot)
    fn, colors = behavior(trans, labels)
    endpoints, replies = {}, {}
    def buy(w):
        if w not in replies:
            q = 0
            for event in w:
                q = trans[q][event]
            endpoints[w], replies[w] = colors[q], labels[q]
        return replies[w]
    for w in words:
        buy(w)
    tok, vis, order, sign = independent_rows(words, replies)
    suffixes = [tuple(order[i] for i in q) for q in SUFFIXES]
    y = np.array([[buy(w + suffix) ^ sign for suffix in suffixes]
                  for w in words], dtype=np.int8)
    bill = [len(words), sum(map(len, words)), len(replies), sum(map(len, replies))]
    # Check the full measured future, including the present, against exact
    # behavioural classes. The classes are discarded before each fit.
    mapping = {}
    for i, w in enumerate(words):
        key = vis[i, 0], y[i].tobytes()
        check(mapping.setdefault(key, endpoints[w]) == endpoints[w])
    check(len(set(mapping.values())) == len(mapping))
    return (tok, vis, y), bill, fn, longer_conflicts(words, replies)


def masks(vis, y):
    # Eligible iff there is no already observed opposite bit in a common slot.
    eligible = ~((vis[:, :, None] * vis[:, None, :] == -1).any(-1))
    for i in range(vis.shape[1]):
        eligible[:, i, i] = False
    diff = (y[:, :, None] != y[:, None, :]).any(-1)
    return eligible, diff


def reconstruct(purchases):
    copy = composition_functions()
    functions, data = Counter(), []
    bill = np.zeros(4, dtype=np.int64)
    counts = np.zeros(4, dtype=np.int64)
    long_paid = {"16": 0, "32": 0, "episodes": 0}
    rotation = {m: np.zeros(4, dtype=np.int64) for m in ("rotate", "within")}
    check(len(purchases['batches']) == 256)
    for i, record in enumerate(purchases['batches']):
        samples, bills, fns, longer = zip(*(episode(i, j) for j in range(32)))
        functions.update(fns)
        long_paid[str(len(samples[0][0]))] += sum(longer)
        long_paid["episodes"] += sum(x > 0 for x in longer)
        arrays = tuple(np.stack(items) for items in zip(*samples))
        check(record['index'] == i and record['sha'] == datahash(arrays))
        subtotal = np.sum(bills, axis=0)
        check(subtotal.tolist() == record['bill'])
        bill += subtotal
        _, vis, y = arrays
        eligible, diff = masks(vis, y)
        unknown = vis[:, :, 1:] == 0
        check(np.all((vis[:, :, 1:] > 0)[~unknown] == y[~unknown]))
        counts += [eligible.sum(), diff[eligible].sum(), unknown.sum(), y[unknown].sum()]
        for shift, counter in enumerate(rotation.values(), 1):
            counter += [np.roll(diff, shift, axis=0)[eligible].sum(),
                        np.roll(y, shift, axis=0)[unknown].sum(),
                        (~np.roll(eligible, shift, axis=0))[eligible].sum(),
                        (~np.roll(unknown, shift, axis=0))[unknown].sum()]
        data.append(tuple(torch.from_numpy(d) for d in arrays))
    check(bill.tolist() == purchases['bill'] and counts.tolist() == purchases['counts'])
    overlap = copy & functions.keys()
    multip = lambda opts: {str(k): sum(len(f) == k + 1 for f in opts) for k in range(1, 5)}
    return data, dict(bill=bill.tolist(), counts=counts.tolist(), longer_conflicts=long_paid,
                      rotation={m: v.tolist() for m, v in rotation.items()},
                      batches=len(data), episodes=len(data) * 32,
                      distinct_behaviors=multip(functions), composition_behaviors=multip(copy),
                      match_kinds=multip(overlap), match_episodes=multip(
                          [f for f in overlap for _ in range(functions[f])]))


def local_loss(model, x, v, y, shift):
    a, b, mask = model(x, v)
    labels = torch.cat([y[-shift:], y[:-shift]]) if shift else y
    goal = (labels.unsqueeze(1) != labels.unsqueeze(2)).any(3)
    def average(logits, expected, keep):
        losses = F.binary_cross_entropy_with_logits(logits, expected.float(), reduction='none')
        return (losses * keep).sum() / max(1, int(keep.sum()))
    return average(a, labels, v[:, :, 1:] == 0) + average(b, goal, mask)


def fingerprint(model):
    return datahash([p.detach().numpy() for p in model.parameters()])


def local_check(path, net, opt, full, mode):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    check(all(torch.equal(v, saved['model'][k]) for k,v in net.state_dict().items()))
    check(saved['optimizer']['param_groups'] == opt.state_dict()['param_groups'])
    for k, value in opt.state_dict()['state'].items():
        check(all(torch.equal(x, saved['optimizer']['state'][k][j]) for j,x in value.items()))
    check(all(v['mode'] == mode for v in saved['log']))
    check([[v['batch'], v['loss'], v['gradient']] for v in saved['log']] == full)


def replay(data, mode, local=False):
    torch.manual_seed(48183)
    net = PairNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    out = dict(initial=fingerprint(net), history=[])
    shift = {'true': 0, 'rotate': 1, 'within': 2}[mode]
    full = []
    for epoch in range(4):
        stream = list(range(256))
        Random(epoch + 1763).shuffle(stream)
        trace = []
        for i in stream:
            opt.zero_grad(set_to_none=True)
            loss = local_loss(net, *data[i], shift)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            trace.append([i, float(loss.detach()), float(gradient)])
        full.extend(trace)
        if local:
            local_check(ROOT/'.cache'/'pair'/mode/f'pass-{epoch + 1}.pt', net, opt, full, mode)
        out['history'].append(dict(sha=fingerprint(net), loss=sum(v[1] for v in trace) / 256,
                                   peak=max(v[2] for v in trace), trace=digest(trace)))
    return out


def compare(replay, published):
    check(replay['initial'] == published['initial'])
    for a,b in zip(replay['history'], published['history'], strict=True):
        check(all(b[k] == v for k, v in a.items()))


def published():
    out = json.loads((ROOT / 'traces.json').read_bytes())
    out['within'] = json.loads((ROOT / 'within.json').read_bytes())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='also check local pass checkpoints')
    parser.add_argument('--purchases-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, review = reconstruct(json.loads((ROOT / 'purchases.json').read_bytes()))
    if not args.purchases_only:
        reports = published()
        checked = {}
        for m in ('true', 'rotate', 'within'):
            actual = replay(data, m, args.local)
            compare(actual, reports[m])
            checked[m] = digest(actual)
        review.update(replay=checked, steps_per_mode=1024)
    print(json.dumps(review, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
