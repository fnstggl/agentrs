"""Whole-pilot replay without importing the experiment's modules."""
import base64
from collections import Counter
import json
import lzma
import math
from pathlib import Path
from random import Random
import sys
import numpy as np

from execution import build, evaluate, soft_scores
from material import engine, key, require, scores, sha, support


KINDS = ('dose', 'recovery', 'keep', 'code')
BUYERS = ('active', 'coded', 'passive')
OLD = [[5]*16, [5]*16, 0]


def read(root, h):
    p = root / f'pilot-{h}.xz.b64'
    raw = p.read_bytes()
    manifest = {Path(f).name: code for code, f in
                (x.split() for x in (root/'pilot.sha256').read_text().splitlines())}
    require(sha(raw) == manifest[p.name], 'archive commitment')
    data = list(map(json.loads, lzma.decompress(base64.b64decode(raw.strip(), validate=True)).splitlines()))
    require([(d['group'], d['kind']) for d in data] == [(h, k) for k in KINDS], 'case coverage')
    return data


def walk(rng):
    path = [rng.randrange(12)]
    for _ in range(15):
        z = path[-1]+rng.randrange(3)-1
        path.append(min(11, max(0, z)))
    return path


def words(h, name, n, size):
    rng = Random('strip/%d/%s' % (h, name))
    return [[rng.randrange(192) for _ in range(size)] for _ in range(n)]


def fixed(h):
    opening = [[192]*32]+[[v for k in q for v in (k, 192)] for q in words(h, 'start', 7, 16)]
    coded = [[i for i in opening[1][::2] for _ in range(2)]]
    for sites in words(h, 'coded', 7, 4):
        coded.append([u for j, token in enumerate(sites) for _ in range(2**j) for u in (token, 192)]
                     +[192]*2)
    return opening, {'passive': words(h, 'passive', 8, 32), 'coded': coded}, words(h, 'late', 16, 32)


def challenge(h):
    rng = Random(f'strip/{h}/passes')
    structured = [[12*x+y for _ in range(3) for x, y in enumerate(walk(rng))] for _ in range(512)]
    goals = words(h, 'fresh', 512, 48)+structured
    require(len(set(map(tuple, goals))) == 1024, 'duplicate goal')
    return goals


def flip(v, head):
    return 64-v if head else v


def witness(g, ref):
    mode, mask = key(g)
    expected, other = key(ref)
    for i, (x, y) in enumerate(zip(mask, other)):
        if x != y:
            return max(v for v in range(12*i, 12*i+12) if ((x ^ y) >> (v%12)) & 1)
    if mode != expected:
        return max(v for v in range(12) if mask[0] >> v & 1)
    return None


def validate_program(spec, name, ref, head, queries, truth, memo, totals):
    totals['arms'] += 1
    if spec is None:
        totals['missing_appearances'] += 1
        return dict(hash=None, head=head, missing=True, iid=[0, 48*512], smooth=[0, 48*512])
    physical = not isinstance(spec, dict)
    raw = build(spec)
    digest = sha(raw)
    if digest not in memo:
        y, n, c = evaluate(raw, queries)
        direct = scores(spec, queries) if physical else soft_scores(spec, queries)
        require(np.array_equal(y, direct), 'D01 mismatch in '+name)
        memo[digest] = (raw, y, n, c)
        totals['group_programs'] += 1
    code, v, nodes, cells = memo[digest]
    require(raw == code, 'byte identity')
    y = flip(v, head)
    error = abs(truth-y)
    entry = dict(head=head, hash=digest, pred=sha(y.astype(np.uint8).tobytes()),
                 size=len(code), nodes=nodes, cells=cells)
    for tag, block in zip(('iid', 'smooth'), (error[:512], error[512:])):
        entry[tag] = [len(block)-int(np.count_nonzero(block)), int(block.sum())]
    if physical:
        q = witness(spec, ref)
        require((q is None) == (key(spec) == key(ref)), 'signature')
        entry.update(equivalent=q is None, witness=q, effective=sha(key(spec)), mode=spec[2])
        if q is not None:
            ask = [[q]*32]
            answer = int(scores(spec, ask)[0])
            require(answer != int(scores(ref, ask)[0]), 'false separator')
            require(answer == int(evaluate(raw, ask)[0][0]), 'separator in D01')
            totals['separators'] += 1
            totals['perfect_primary_separable'] += int(entry['iid'][0] == 512)
    else:
        totals['field_appearances'] += 1
    return entry


def purchases(h, kind, name, path, ref, head):
    require((path['group'], path['kind'], path['buyer']) == (h, kind, name), 'path identity')
    paid = path['paid']
    q, y = zip(*paid)
    opening, plan, later = fixed(h)
    require(len(q) == 32 and list(q[:8]) == opening and list(q[16:]) == later, 'paid designs')
    if name in plan:
        require(list(q[8:16]) == plan[name], 'fixed plan')
    require(all(len(w) == 32 and all(type(t) is int and 0 <= t <= 192 for t in w) for w in q),
            'tokens')
    require(all(type(a) is int for a in y) and y[0] == 64*head, 'polarity fit')
    clean = flip(np.asarray(y), head)
    require(np.array_equal(clean, scores(ref, q)), 'paid observations')
    log = path['session']['log']
    require(len(log) == 8, 'seals')
    for j, item in enumerate(log, 8):
        action = item['decision']
        require(sha(action) == item['seal'] and sha(paid[:j]) == action['prefix']
                and q[j] == action['question'], 'purchase linkage')
    for record in (path, path['exact'], path['soft']):
        require(sha(record['fits']['16']) == record['seal'], 'sealed parameters')
    return [[word, int(a)] for word, a in zip(q, clean)]


def candidates(path, n, rows, head, ref, solver, cache, totals):
    cap = str(n)
    v = path['fits'][cap]
    q, y = zip(*rows)
    protected = np.array_equal(scores(OLD, q), y)
    raw = v['raw']
    require(set(raw) == {'start', 'library', 'random', 'local', 'pooled'} and raw['start'] == OLD,
            'control inventory')
    for g in raw.values():
        key(g)
    require(int(np.square(scores(raw['local'], q)-y).sum()) == v['control']['best'], 'local loss')
    arms = {tag: OLD if protected else g for tag, g in raw.items()}
    arms['unprotected'] = raw['pooled']
    require(arms == v['graphs'] and set(arms) == set(v['exports']), 'protection or export')
    hashes = dict(v['exports'])
    for keyname in ('exact', 'soft'):
        record = path[keyname]
        require(record['arm'] == keyname and all(record[i] == path[i] for i in ('group','kind','buyer')),
                'challenger identity')
        f = record['fits'][cap]
        expected = (sha(path['paid'][:n]), head, protected)
        for z in (v, f):
            require((z['paid'], z['head'], z['keep']) == expected, 'fit binding')
        spec = f['spec']
        if keyname == 'exact':
            support(solver, cache, rows, ref, f, totals)
        if spec is not None:
            predictions = scores(spec, q) if keyname == 'exact' else soft_scores(spec, q)
            require(int(np.square(predictions-y).sum()) == f['errors'], 'paid SSE')
            require(np.array_equal(evaluate(build(spec), q)[0], predictions), 'paid deployment')
        else:
            require(f['errors'] is None, 'missing paid fit')
        arms[keyname] = OLD if protected else spec
        arms['raw_'+keyname] = spec
        hashes[keyname] = f['hash']
        hashes['raw_'+keyname] = f['raw_hash']
    return {name: (spec, hashes[name]) for name, spec in arms.items()}


def replay(h, data, solver, search, totals):
    rng = Random(47218060+h)
    material = [walk(rng), walk(rng)]
    queries = challenge(h)
    memo = {}
    for r in data:
        kind = r['kind']
        head = int(kind == 'code')
        ref = OLD if kind in ('keep', 'code') else [*material, int(kind == 'recovery')]
        require((ref, head) == (r['ref'], r['head']), 'source mismatch')
        truth = flip(scores(ref, queries), head)
        require(sha(list(zip(queries, truth.tolist()))) == r['goals'], 'goal hash')
        require(set(r['paths']) == set(BUYERS), 'buyer coverage')
        billed = {16: [], 32: []}
        for b, path in r['paths'].items():
            clean = purchases(h, kind, b, path, ref, head)
            totals.update(paths=1, resets=len(clean), symbols=sum(len(w) for w, _ in clean))
            roles = {'reference': (ref, None)}
            for n in (16, 32):
                more = candidates(path, n, clean[:n], head, ref, solver, search, totals)
                suffix = '32' if n == 32 else ''
                roles.update({k+suffix: pair for k, pair in more.items()})
                result = path['scores'][str(n)]
                require(set(roles) == set(result), 'role inventory')
                for tag, (spec, frozen) in roles.items():
                    got = validate_program(spec, tag, ref, head, queries, truth, memo, totals)
                    require(result[tag] == got, 'grade failed '+tag)
                    if tag != 'reference':
                        require(frozen == got['hash'], 'export digest '+tag)
                    billed[n].append(got['hash'])
                if n == 32:
                    require(all(result[k] == early for k, early in path['scores']['16'].items()),
                            'changed frozen assessment')
        for n, calls in billed.items():
            meter = r['judge'][str(n)]
            distinct = len(set(calls)-{None})
            require((meter['programs'], meter['fits'], meter['frames']) ==
                    (distinct, len(calls), 48*1024*distinct), 'judge charge')
            totals.update(vm_programs=distinct, vm_frames=48*1024*distinct, vm_fits=len(calls))


def inference(values, n):
    alpha = .05/(4*n)
    mean = sum(values)/4096
    radius = math.sqrt(math.log(1/alpha)/4)
    if not any(values):
        radius = 1-alpha**.125
    bounds = [round(100*x, 5) for x in (mean, max(-1., mean-radius), min(1., mean+radius))]
    interval = None
    if len(set(values)) > 1:
        mass = {0: 1}
        for _ in range(8):
            updated = Counter()
            for x, count in mass.items():
                for y in values:
                    updated[x+y] += count
            mass = updated
        interval, seen = [], 0
        for z, count in sorted(mass.items()):
            seen += count
            if not interval and seen >= .025*8**8:
                interval.append(round(100*z/4096, 5))
            if seen >= .975*8**8:
                interval.append(round(100*z/4096, 5))
                break
    return [bounds, interval]


def aggregate(root, data, totals):
    report = json.loads((root/'report.json').read_bytes())
    cells = report['cells']
    require(len(cells) == 24, 'report cells')
    for k in ('resets', 'symbols', 'vm_fits', 'vm_frames', 'vm_programs'):
        require(report['cost'][k] == totals[k], 'cost '+k)
    for k, name in [('classes', 'witnesses'), ('complete', 'complete_fits'), ('missing', 'no_witness')]:
        require(report['cost'][k] == totals[name], 'support total')
    comparisons = {}
    for kind in KINDS:
        rows = [r for r in data if r['kind'] == kind]
        require([r['group'] for r in rows] == list(range(8)), 'group order')
        for b in BUYERS:
            paths = [r['paths'][b] for r in rows]
            for cap, suffix in (('16', ''), ('32', '32')):
                label = '/'.join((kind, b, cap))
                cell = cells[label]
                arms = cell['arms']
                scores_by_group = [p['scores'][cap] for p in paths]
                require(set(arms) == set(scores_by_group[0]), 'reported roles')
                require(cell['support'] == [p['exact']['fits'][cap]['stats']['count'] for p in paths]
                        and cell['complete'] == [p['exact']['fits'][cap]['stats']['complete'] for p in paths]
                        and cell['field_sse'] == [p['soft']['fits'][cap]['errors'] for p in paths]
                        and cell['safeguarded'] == sum(p['fits'][cap]['keep'] for p in paths), 'report diagnostics')
                for tag, expected in arms.items():
                    entries = [p[tag] for p in scores_by_group]
                    actual = dict(missing=sum(v.get('missing', False) for v in entries),
                                  exact=None if 'soft' in tag else sum(v.get('equivalent', False) for v in entries))
                    for band in ('iid', 'smooth'):
                        actual[band] = [v[band][0] for v in entries]
                        actual[band+'_abs'] = sum(v[band][1] for v in entries)
                    require(actual == expected, 'aggregate grade')
                def hits(method, who=b):
                    return [r['paths'][who]['scores'][cap][method]['iid'][0] for r in rows]
                def delta(a, c):
                    return [i-j for i, j in zip(a, c, strict=True)]
                for rival in ('start', 'library', 'local', 'random', 'exact', 'soft'):
                    comparisons[label+'/pooled-'+rival] = delta(hits('pooled'+suffix), hits(rival+suffix))
                for arm in ('pooled', 'exact', 'soft'):
                    now = hits(arm+suffix)
                    if suffix:
                        comparisons[label+'/'+arm+'-rebuild'] = delta(now, hits(arm))
                    if b != 'active':
                        comparisons[label+'/'+arm+'-active'] = delta(hits(arm+suffix, 'active'), now)
    require(set(comparisons) == set(report['paired']), 'contrast coverage')
    for name, values in comparisons.items():
        require(report['paired'][name] == inference(values, len(comparisons)), 'paired bound')
    totals.update(verified_cells=len(cells), paired=len(comparisons))


def run(root):
    data, cache, totals = [], {}, Counter()
    with engine() as solver:
        for h in range(8):
            rows = read(root, h)
            replay(h, rows, solver, cache, totals)
            data.extend(rows)
    aggregate(root, data, totals)
    totals['unique_complete_branches'] = len(cache)
    return dict(totals)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1] if len(sys.argv) > 1 else 'strata')), indent=2, sort_keys=True))
