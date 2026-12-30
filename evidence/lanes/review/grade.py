"""Verify data, commitments, deployment grades, exact errors and contrasts from eight archives."""
import base64
from collections import Counter
import json
import lzma
import math
from pathlib import Path
from random import Random
import sys
import numpy as np

from completion import estimate
from deployment import (OLD, assemble, canonical, check, digest, disagreement, execute,
                        key, predict, validate, words)


KINDS = ('direct', 'memory', 'keep', 'recode')
BUYERS = ('repeat', 'passive', 'paired', 'active')
BASE = ('start', 'library', 'random', 'local', 'structural')
BANDS = ('iid', 'ties')


def read(root, h):
    file = root / f'pilot-{h}.xz.b64'
    checks = {Path(f).name: d for d, f in
              (s.split() for s in (root/'pilot.sha256').read_text().splitlines())}
    raw = file.read_bytes()
    check(checks[file.name] == digest(raw), 'archive digest')
    data = lzma.decompress(base64.b64decode(raw.strip(), validate=True))
    rows = [json.loads(line) for line in data.splitlines()]
    check([(r['group'], r['kind']) for r in rows] == [(h, k) for k in KINDS], 'panel coverage')
    return rows


def law(h, kind):
    if kind in ('keep', 'recode'):
        return OLD, int(kind == 'recode')
    rng = Random(1731081+h)
    rule = []
    for _ in range(4):
        lanes = list(range(8))
        rng.shuffle(lanes)
        members = [[lanes[j], lanes[j+1], 0] for j in range(0, 8, 2)]
        rule.append(sorted(members, key=lambda e: min(e[:2])))
    if kind == 'memory':
        for j in rng.sample(range(4), 2):
            rule[-1][j][-1] = 1
    return rule, 0


def stream(h, phase, n, width=2, ties=False):
    rng = Random('routing/line/%d/%s' % (h, phase))
    def wave():
        return [rng.randrange(8) for _ in range(8)] if ties else rng.sample(range(8), 8)
    return [[wave() for _ in range(width)] for _ in range(n)]


def offers(h):
    first = [[[0]*8]*2]+[[q[0], q[0]] for q in stream(h, 'start', 7)]
    menu = [stream(h, f'ordered/{i}', 32)+stream(h, f'ties/{i}', 32, ties=True) for i in range(8)]
    repeat = [[q[0], q[0]] for q in stream(h, 'repeat', 8)]
    return first, menu, repeat, stream(h, 'later', 16)


def invert(values, head):
    return 7-values if head else values


def measurements(d, public, ref, head, held):
    x = np.asarray(d['paid'])
    check(x.shape == (32, 3, 8) and x.dtype.kind in 'iu' and x.max() < 8 and x.min() >= 0, 'paid')
    first, menu, repeat, later = public
    q = x[:, :2].tolist()
    check(q[:8] == first and q[16:] == later, 'opening or continuation')
    fixed = dict(passive=[m[0] for m in menu], repeat=repeat,
                 paired=[[[0]*8, b] for a, b in first[1:]]+[menu[-1][0]])
    buyer = d['buyer']
    if buyer in fixed:
        check(fixed[buyer] == q[8:16], 'fixed design')
    check(not {digest(p) for p in q}.intersection(held), 'held overlap')
    check(np.array_equal(x[0, 2], [7*head]*8), 'calibration')
    normalized = invert(x[:, 2], head)
    check(np.array_equal(normalized, predict(ref, q)), 'paid response')
    log = d['session']['log']
    check(len(log) == 8, 'purchase count')
    for k, z in enumerate(log, 8):
        before = dict(prefix=digest(d['paid'][:k]), query=q[k], decision=z['decision'])
        check(digest(before) == z['seal'] and all(z[a] == value for a, value in before.items()),
              'chronological seal')
    check(digest(d['cap']['16']) == d['lock'], 'early commitment')
    for cap in ('16', '32'):
        n = int(cap)
        case = d['cap'][cap]
        function = d['functional'][cap]
        check(digest(d['paid'][:n]) == case['paid'] == function['paid'], 'evidence commitment')
        check(case['head'] == function['head'] == head, 'fresh polarity')
        fits = lambda g: np.array_equal(predict(g, q[:n]), normalized[:n])
        check(fits(OLD) == case['keep'] == function['stats']['original'], 'safeguard')
        check(set(case['raw']) == set(BASE), 'unprotected arms')
        check(case['raw']['start'] == OLD, 'initial rule')
        for g in case['raw'].values():
            if g is not None:
                validate(g)
        chosen = case['raw']['structural']
        check(chosen is None or fits(chosen), 'inconsistent inverse')
        arms = {s: OLD if case['keep'] else v for s, v in case['raw'].items()}
        arms['unprotected'] = chosen
        check(arms == case['graphs'], 'protected arms')
        check(set(case['exports']) == set(arms), 'export arm list')
        spec = function['spec']
        validate(spec)
        paid = x[:n].copy()
        paid[:, 2] = normalized[:n]
        policy, counters = estimate(paid)
        check(policy == spec and counters == function['stats'], 'functional search or selection')
        errs = int((predict(spec, q[:n]) != normalized[:n]).any(1).sum())
        check(errs == function['errors'] and (not errs or function['stats']['empty']), 'interpolation')
    if all(v['structural']['complete'] for v in d['cap'].values()):
        m = d['cap']['32']
        z = d['revision']
        check(z['selected'] == m['graphs']['unprotected'] and z['rank'] == m['rank']
              and z['size'] == m['structural']['classes'] and z['set'] == m['structural']['digest']
              and z['weights'] == digest(m['structural']['weights']), 'chronological conditioning')


def targets(d, cap, reference):
    result = {'reference': (reference, None), 'sentinel': (OLD, None)}
    for n in (('16', '32') if cap == '32' else ('16',)):
        suffix = '' if n == '16' else n
        v = d['cap'][n]
        for tag, g in v['graphs'].items():
            result[tag+suffix] = g, v['exports'][tag]
        fit = d['functional'][n]
        result['functional'+suffix] = fit['spec'], fit['hash']
    if cap == '32':
        result['chronological'] = d['revision']['selected'], None
    return result


def score(y, truth):
    delta = np.abs(y.astype(np.int16)-truth.astype(np.int16))
    return [int(np.count_nonzero(~delta.any(1))), int(delta.size-np.count_nonzero(delta)), int(delta.sum())]


def assess(spec, expected, tag, head, target, reference, cache, queries, tokens, count):
    if spec is None:
        check(expected == dict(missing=True, head=head, hash=None, pred=None,
                               iid=[0, 0, 28672], ties=[0, 0, 28672]), 'missing row cost')
        count['missing'] += 1
        return
    sentinel = tag == 'sentinel'
    program = assemble(spec, sentinel)
    raw = canonical(program)
    code = digest(raw)
    if code not in cache:
        direct = predict(spec, queries)
        if sentinel:
            direct[:, 0] = (direct[:, 0]+1) % 8
        y = execute(raw, tokens)
        check(np.array_equal(direct, y), 'D01 interpreter divergence')
        cache[code] = (y, key(spec), raw)
        count['replayed_programs'] += 1
    values, law_key, payload = cache[code]
    check(payload == raw, 'byte identity')
    y = invert(values, head)
    got = dict(hash=code, pred=digest(y.tobytes()), head=head, bytes=len(raw),
               nodes=len(program['nodes']), cells=len(program['initial']),
               iid=score(y[:512], target[:512]), ties=score(y[512:], target[512:]))
    count['graded_arms'] += 1
    if sentinel:
        check(got['iid'][0] == got['ties'][0] == 0, 'sentinel accepted')
    else:
        p, t = disagreement(law_key, key(reference))
        witness = expected['exact']['witness']
        check((witness is None) == (t[0] == 0), 'witness presence')
        if witness is not None:
            a, b = witness
            check(all(type(i) is int and i in (0, 1) for i in a) and len(a) == 8
                  and sorted(b) == list(range(8)), 'witness syntax')
            pred = predict(spec, [witness])
            check(not np.array_equal(pred, predict(reference, [witness])), 'false witness')
            count['separators'] += 1
            count['perfect_iid_with_separator'] += int(got['iid'][0] == 512)
            count['perfect_both_with_separator'] += int(got['iid'][0] == got['ties'][0] == 512)
        got['exact'] = dict(iid=p, ties=t, witness=witness)
    check(got == expected, 'grade mismatch in ' + tag)


def group(root, h, count):
    data = read(root, h)
    public = offers(h)
    queries = stream(h, 'goals', 512, 4)+stream(h, 'ties', 512, 4, True)
    held = {digest(q[-2:]) for q in queries}
    check(len(held) == 1024, 'held collisions')
    tokens = [words(q) for q in queries]
    cache = {}
    for r in data:
        kind = r['kind']
        ref, head = law(h, kind)
        validate(ref)
        check((ref, head) == (r['graph'], r['head']) and digest(public) == r['public'], 'law')
        truth = invert(predict(ref, queries), head)
        check(digest(list(zip(tokens, truth.tolist()))) == r['goals'], 'held commitment')
        check(set(r['paths']) == set(BUYERS), 'path inventory')
        for buyer, d in r['paths'].items():
            check((d['buyer'], d['kind'], d['group']) == (buyer, kind, h), 'case linkage')
            measurements(d, public, ref, head, held)
            count['paths'] += 1
            count['resets'] += len(d['paid'])
            for name, early in d['scores']['16'].items():
                check(early == d['scores']['32'][name], 'frozen export drift')
        for cap in ('16', '32'):
            appearances = 0
            hashes = set()
            for d in r['paths'].values():
                records = d['scores'][cap]
                roles = targets(d, cap, ref)
                check(set(records) == set(roles), 'missing graded role')
                for tag, (spec, export) in roles.items():
                    result = records[tag]
                    if export is not None:
                        check(result['hash'] == export, 'frozen export commitment')
                    assess(spec, result, tag, head, truth, ref, cache, queries, tokens, count)
                    if spec is not None:
                        hashes.add(result['hash'])
                    appearances += 1
            meter = r['judge'][cap]
            check((meter['programs'], meter['fits'], meter['frames']) ==
                  (len(hashes), appearances, len(hashes)*43*1024), 'judge work')
            count['judge_programs'] += len(hashes)
            count['judge_frames'] += len(hashes)*43*1024
    return data


def paired_bounds(gaps, tests):
    # Dynamic convolution of integer paired differences, eight groups drawn eight times.
    check(len(gaps) == 8, 'contrast groups')
    avg = sum(gaps)/4096
    alpha = .05/(4*tests)
    width = math.sqrt(math.log(1/alpha)/4)
    if all(x == 0 for x in gaps):
        width = min(width, 1-alpha**(1/8))
    bounds = [round(100*x, 5) for x in (avg, max(-1., avg-width), min(1., avg+width))]
    ci = None
    if max(gaps) > min(gaps):
        prob = Counter({0: 1})
        for _ in range(8):
            new = Counter()
            for diff, mass in prob.items():
                for g in gaps:
                    new[diff+g] += mass
            prob = new
        check(sum(prob.values()) == 8**8, 'resampling denominator')
        ci, cum = [], 0
        for diff, mass in sorted(prob.items()):
            cum += mass
            if cum >= .025*8**8 and not ci:
                ci.append(round(100*diff/4096, 5))
            if cum >= .975*8**8:
                ci.append(round(100*diff/4096, 5))
                break
    return [bounds, ci]


def summarize(records, report, counts):
    costs = report['cost']
    check(costs['judge_fits'] == counts['graded_arms']+counts['missing'], 'arm count')
    for tag in ('judge_frames', 'judge_programs', 'resets'):
        check(counts[tag] == costs[tag], 'meter total')
    check([costs[k] for k in ('waves', 'inputs', 'readings')] ==
          [m*counts['resets'] for m in (2, 16, 8)], 'purchase units')
    meters = Counter()
    truncated = []
    for (k, b), paths in records.items():
        for d in paths:
            for cap, entry in d['functional'].items():
                info = entry['stats']
                if info['capped']:
                    truncated.append([d['group'], k, b, int(cap)])
                meters.update({name: int(v) for name, v in info.items() if v is not None})
                counts['functional_fits'] += 1
                counts['functional_errors_on_paid'] += entry['errors']
    for name, z in meters.items():
        check(costs['cold_'+name] == z, 'functional work')
    cells, gaps = report['cells'], {}
    active = {}
    check(len(cells) == 32, 'cell count')
    for (k, b), paths in records.items():
        for cap, suffix in (('16', ''), ('32', '32')):
            name = '/'.join((k, b, cap))
            cell = cells[name]
            hits = [d['scores'][cap] for d in paths]
            raw = [d['cap'][cap] for d in paths]
            check(cell['programs'] == [[s['structural']['direct'], s['structural']['delayed']] for s in raw]
                  and cell['classes'] == [s['structural']['classes'] for s in raw]
                  and cell['permutation'] == [s['rank']['primary_classes'] for s in raw]
                  and cell['old'] == sum(s['keep'] for s in raw), 'support fields')
            if b == 'active' and cap == '16':
                check(cell['trajectory'] == [[e['decision'].get('classes') for e in d['session']['log']]
                                             for d in paths], 'active trajectory')
            table = cell['comparator']
            check(set(table) == set(hits[0]), 'report arms')
            for tag, row in table.items():
                observed = [s[tag] for s in hits]
                derived = {}
                for band in BANDS:
                    v, q, a = zip(*(s[band] for s in observed))
                    exact = [s['exact'][band] for s in observed if 'exact' in s]
                    derived[band] = list(v)
                    derived[band+'_lanes'] = sum(q)
                    derived[band+'_abs'] = sum(a)
                    derived[band+'_perfect'] = sum(n == 0 for n, z in exact)
                    if len(exact) == 8:
                        derived[band+'_exact_errors'] = list(map(sum, zip(*exact)))
                check(derived == row, 'aggregate '+name+'/'+tag)
            method = 'structural'+suffix
            actual = table[method]['iid']
            contrast = lambda a, c: [i-j for i, j in zip(a, c, strict=True)]
            for rival in (*BASE[:4], 'functional', 'unprotected'):
                gaps[name+'/search-'+rival] = contrast(actual, table[rival+suffix]['iid'])
            if cap == '32':
                gaps[name+'/rebuilt-frozen'] = contrast(actual, table['structural']['iid'])
            if b != 'active':
                alt = [p['scores'][cap][method]['iid'][0] for p in records[k, 'active']]
                gaps[name+'/active-buyer'] = contrast(alt, actual)
            elif cap == '16':
                active[k] = {arm: [sum(table[arm]['iid']), sum(table[arm]['ties']),
                                   table[arm]['ties_perfect']] for arm in ('structural', 'functional')}
    claimed = report['paired']
    check(set(gaps) == set(claimed), 'contrast inventory')
    for k, v in gaps.items():
        check(claimed[k] == paired_bounds(v, len(gaps)), 'paired contrast '+k)
    return dict(counts=dict(counts), cells=len(cells), contrasts=len(gaps), active16=active,
                capped=sorted(truncated), functional_work=dict(meters))


def verify(root):
    count = Counter()
    records = {(k, b): [] for k in KINDS for b in BUYERS}
    for h in range(8):
        for r in group(root, h, count):
            for b, d in r['paths'].items():
                records[r['kind'], b].append(d)
    report = json.loads((root/'report.json').read_bytes())
    return summarize(records, report, count)


if __name__ == '__main__':
    path = Path(sys.argv[1] if len(sys.argv) > 1 else 'lanes')
    print(json.dumps(verify(path), indent=2, sort_keys=True))
