"""Check proxy selection independently of the projection and deployment runners."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json
import os
import subprocess
import tempfile

ROOT = Path('splice')
N = 256
ARGS = tuple(product(('iid3', 'iid4', 'copy'), range(32)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(o):
    return sha256(json.dumps(o, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def sample(rng, span):
    length = rng.randint(*span)
    return tuple(rng.choice((0, 1, 2)) for _ in range(length))


def test_pair(law, i):
    key = f'splice/test-pair/{law}/{i}'
    model = Random(key + '/device')
    if law == 'copy':
        ops = [0, 1, 2]
        model.shuffle(ops)
        index, flip, first = model.randrange(4), model.randrange(2), model.randrange(4)
        t, b = [], []
        for x, y in product(range(2), repeat=2):
            b.append(flip ^ (x, y, 1 ^ x ^ y, x*y)[index])
            t.extend((2*(1-x)+y, 3*x, 0)[a] for a in ops)
    else:
        k, first = int(law[-1]), 0
        t = [model.randrange(k) for _ in range(3*k)]
        b = [model.randrange(2) for _ in range(k)]

    def emit(w):
        v = first
        for a in w:
            v = t[3*v+a]
        return b[v]

    rnd = Random(key + '/words')
    paid = [(a,) for a in rnd.sample((0,1,2), 3)]
    while len(paid) < 32:
        if len(paid) % 2 == 1:
            w = rnd.choice([v for v in paid if len(v) <= 7]) + (rnd.randrange(3),)
        else:
            w = sample(rnd, (2,8))
        if w not in paid:
            paid.append(w)
    exam = fresh(rnd, set(paid), 64)
    return [(w, emit(w)) for w in paid], exam, list(map(emit, exam))


def fresh(rng, used, n):
    items = []
    for span in ((2,8), (9,14)):
        for _ in range(n//2):
            w = sample(rng, span)
            while w in used:
                w = sample(rng, span)
            used.add(w)
            items.append(w)
    return items


def proxy(rows):
    return fresh(Random('project/101'), {w for w,_ in rows}, N)


def compile_oracle(folder):
    # Only array widths and loop bounds change from the reviewed 64-query oracle.
    code = (ROOT / 'review' / 'bit_sum.cpp').read_text()
    for old, new in [('Count,64>', 'Count,256>'), ('Word,96>', 'Word,288>'),
                     ('paid+64', 'paid+256'), ('j<64', 'j<256')]:
        require(code.count(old) == 1, 'unexpected finite checker source')
        code = code.replace(old, new)
    cpp = Path(folder) / 'extended.cpp'
    cpp.write_text(code)
    exe = Path(folder) / 'extended'
    subprocess.run(['g++', '-std=c++17', '-O3', cpp, '-o', exe],
                   env=dict(os.environ, TMPDIR=str(folder)), check=True)
    return exe


def oracle(exe, n, contexts):
    payload = [n, len(contexts)]
    for rows, words in contexts:
        require(len(rows) == n and len(words) == N, 'malformed oracle requests')
        for w, y in rows:
            payload.extend([len(w), *w, y])
        for w in words:
            payload.extend([len(w), *w])
    out = subprocess.check_output([exe], input=' '.join(map(str, payload)).encode())
    lines = [list(map(int, s.split())) for s in out.splitlines()]
    require(len(lines) == 2*len(contexts) and all(len(v) == N+1 for v in lines), 'oracle reply')
    return list(zip(lines[::2], lines[1::2], strict=True))


def combine(profiles, recorded):
    """A uniform prior within each size. Cross-multiply by the OTHER volume."""
    v3, v4 = 8*3**9, 16*4**12
    require(2*v3*v4*N < 2**63, 'int64 bound')
    for (mass, *yes), report, volume in zip(profiles, recorded, (v3,v4), strict=True):
        require(0 <= mass <= volume and all(0 <= y <= mass for y in yes), 'bad support')
        require(type(report['visits']) is int and 0 <= report['visits'] <= 30_000_000, 'visit limit')
        require(report['count'] == mass, 'size evidence')
        require(report['sha'] == digest([[mass-y, y] for y in yes]), 'size forecast vector')
    mixture = [a*v4+b*v3 for a,b in zip(*profiles, strict=True)]
    require(mixture[0] > 0, 'empty mixture')
    return mixture


def table(code):
    t = [int(x,16) for x in code]
    require(3 <= len(t) <= 48 and len(t)%3 == 0 and max(t) < len(t)//3, 'transition range')
    return t


def end(t, w):
    v = 0
    for a in w:
        v = t[3*v+a]
    return v


def train(t, rows, require_fit):
    # Global majority with ties to zero. State ties also go to zero.
    seen = [[0,0] for _ in range(len(t)//3)]
    for w, y in rows:
        seen[end(t,w)][y] += 1
    if require_fit:
        require(all(not min(x) for x in seen), 'mixed labels in a frozen choice')
    prior = int(sum(y for w,y in rows)*2 > len(rows))
    return [int(b > a) if a+b else prior for a,b in seen]


def prediction(t, rows, qs):
    bits = train(t, rows, True)
    return sum(bits[end(t,w)] << j for j,w in enumerate(qs))


def exact(v, posterior):
    # Sum correct mass directly, then check the signed dot-product identity.
    total, *yes = posterior
    positive = 0
    hits = 0
    for j, y in enumerate(yes):
        if v & (1 << j):
            positive += 2*y - total
            hits += y
        else:
            hits += total - y
    require(hits == total*len(yes) - sum(yes) + positive, 'signed equivalence')
    return hits


def rank(codes, vectors, totals, denom, summary):
    require(len(codes) > 0, 'empty pool')
    best = max(totals[c] for c in codes)
    tied = [c for c in codes if totals[c] == best]
    short = min(map(len,tied))
    last = [c for c in tied if len(c) == short]
    summary.update(decisions=1, top_tie=int(len(tied)>1),
                   different_forecast_tie=int(len({vectors[c] for c in tied})>1),
                   length_break=int(tied[0] != last[0]), stable_order=int(len(last)>1))
    return [last[0], best, denom]


def select(rows, qs, banks, p, summaries):
    """Only public observations, proxy words, committed programs and their posterior."""
    extra = banks['merge']['pool']
    require(len(extra) == 1, 'missing or multiple extra choices')
    all_codes = dict.fromkeys(banks['true']['pool'] + banks['prior']['pool'] + extra)
    vectors = {c: prediction(table(c), rows, qs) for c in all_codes}
    scores = {c: exact(v, p) for c,v in vectors.items()}
    out = {}
    for arm in ('true', 'prior'):
        codes = banks[arm]['pool']
        require(len(codes) == len(set(codes)), 'duplicate candidate in original bank')
        # Use Hamming distances against DISTINCT vectors, weighting each once.
        unique = set(vectors[c] for c in codes)
        mass = len(unique)*len(qs)
        by_value = {v: mass - sum((v^g).bit_count() for g in unique) for v in unique}
        medoid = {c: by_value[vectors[c]] for c in codes}
        for tag, choices, scoreset, den in (
                ('medoid', codes, medoid, mass),
                ('project', codes, scores, p[0]*len(qs)),
                ('add', codes + extra, scores, p[0]*len(qs))):
            key = arm+'-'+tag
            out[key] = rank(choices, vectors, scoreset, den, summaries[key])
        prev, added = out[arm+'-project'], out[arm+'-add']
        require(added[1] >= prev[1], 'bank augmentation')
        summaries[arm+'-add'].update(outside=int(extra[0] not in codes),
            changed=int(added[0] != prev[0]), improved=int(added[1] > prev[1]))
    return out


def grade(code, initial, late, exam, answers):
    # Derive deployment bytes independently. A singleton has a dummy second row.
    t = table(code)
    if len(t) == 3:
        t += [0]*3
    raw = dict(initial=[0], out=4, nodes=[
        ['input'], ['read',0], ['affine',1,3,0], ['combine',2,0],
        ['gather',3,t], ['write',0,4]])
    def score(batch, exact_fit):
        head = train(t, batch, exact_fit)
        return sum(head[end(t,w)] == y for w,y in zip(exam,answers,strict=True))
    return [score(initial,True), score(late,False), digest(raw)]


def score_all(banks, prefix, late, goals, truth, original):
    """Only after choosing the programs, verify the empirical hindsight ranges."""
    choices = dict.fromkeys(c for arm in ('true','prior','merge') for c in banks[arm]['pool'])
    values = {}
    for c in choices:
        t = table(c)
        ends = [end(t,w) for w in goals]
        def hits(data):
            head = train(t,data,False)
            return sum(head[s] == y for s,y in zip(ends,truth,strict=True))
        values[c] = hits(prefix), hits(late)
    out = {}
    for arm in ('true','prior','merge'):
        codes = banks[arm]['pool']
        first = codes[0]
        a, b = values[first]
        report = original[arm]
        require((first,a,b) == (report['pick'],report['hits'],report['late']), 'original choice')
        out[arm] = [a,b]
        if arm != 'merge':
            top = [max(values[c][j] for c in codes) for j in (0,1)]
            require(top[0] == report['best'], 'original hindsight')
            out[arm+'-ceiling'] = top
            out[arm+'-augmented-ceiling'] = [max(x,y) for x,y in
                  zip(top,values[banks['merge']['pool'][0]],strict=True)]
    return out


def inspect(fitted, sources, histograms):
    projected = json.loads((ROOT/'projected.json').read_bytes())
    grades = json.loads((ROOT/'projected_grade.json').read_bytes())
    source_grades = json.loads((ROOT/'outcomes.json').read_bytes())
    tie = {a+'-'+b: Counter() for a,b in product(('true','prior'), ('medoid','project','add'))}
    tally = Counter()
    overlap = {str(n):Counter() for n in (16,32)}
    counts = {law: {} for law in ('iid3','iid4','copy','all')}
    maximum = []
    for k, args in enumerate(zip(ARGS, sources, fitted, projected, grades, source_grades, strict=True)):
        (law,i), (rows,test,answers), (name,j,*proofs), record, grade_record, original = args
        require((name,j) == (law,i), 'fitted order')
        for obj, field in ((record,'results'),(grade_record,'grades'),(original,'data')):
            require((obj['law'],obj['index']) == (law,i) and len(obj[field]) == 2, 'record order')
        for stage,n in enumerate((16,32)):
            paid = rows[:n]
            member = f'{law}-{i}-{n}'
            cache = json.loads((ROOT/'.cache'/'fits'/(member+'.json')).read_bytes())
            before = cache['results']
            require(cache['case'] == member and cache['sha'] == digest(before) == proofs[stage],
                    'source commitment')
            require(before['input'] == digest(paid), 'source rows')
            chosen = record['results'][stage]
            qs = proxy(paid)
            require(len(set(qs)) == N and set(qs).isdisjoint(dict(paid)), 'proxy overlap')
            require(chosen['words'] == digest(qs), 'proxy identity')
            require(len(chosen['mass']) == 2, 'two priors')
            stats = overlap[str(n)]
            stats.update(proxy=len(qs), future=len(set(qs)&dict(rows[n:]).keys()),
                         short_goals=len(set(qs)&set(test[:32])),
                         long_goals=len(set(qs)&set(test[32:])))
            profiles = histograms[n][k]
            posterior = combine(profiles, chosen['mass'])
            maximum.append(max(v['visits'] for v in chosen['mass']))
            tally.update(contexts=1, unsupported_three=int(profiles[0][0] == 0),
                         unsupported_four=int(profiles[1][0] == 0),
                         proxy_tie=sum(2*x == posterior[0] for x in posterior[1:]),
                         reported_visits=sum(v['visits'] for v in chosen['mass']))
            pools = before['bank']
            decisions = select(paid, qs, pools, posterior, tie)
            require(digest(decisions) == digest(chosen['picks']), 'chosen program, numerator or denominator')
            actual = {tag: grade(choice[0],paid,rows,test,answers) for tag,choice in decisions.items()}
            require(digest(actual) == digest(grade_record['grades'][stage]), 'deployment')
            all_scores = score_all(pools, paid, rows, test, answers, original['data'][stage]['grades'])
            all_scores.update(actual)
            for tag, pair in all_scores.items():
                for group in (law,'all'):
                    total = counts[group].setdefault(tag,[0,0,0])
                    if stage == 0:
                        total[0] += pair[0]
                        total[1] += pair[1]
                    else:
                        require(pair[0] == pair[1], 'same refit on fresh observations')
                        total[2] += pair[0]
    return dict(checks=tally, decisions=tie, overlap=overlap, hits=counts, max_reported_visits=max(maximum),
                counter_digests={str(n):digest(v) for n,v in histograms.items()})


def main():
    selected = json.loads((ROOT/'selection.json').read_bytes())
    fixtures = [test_pair(*a) for a in ARGS]
    with tempfile.TemporaryDirectory() as root:
        exe = compile_oracle(root)
        hist = {n: oracle(exe, n, [(rows[:n], proxy(rows[:n])) for rows,_,_ in fixtures])
                for n in (16,32)}
    return inspect(selected, fixtures, hist)


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True, indent=2))
