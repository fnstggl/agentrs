"""Reconstruct the screen, observed costs and posterior scopes from raw units."""
from collections import Counter
from pathlib import Path
import base64
import json
import lzma
import sys
from lab.graph import check
from work.route import canonical, commit_once, digest
from .host import KINDS

HERE = Path(__file__).parent
BUYERS = ('uniform', 'balanced', 'active')
PHASES = ('fit', 'judge', 'profiles')


def files(buyer):
    for phase in PHASES:
        if phase != 'profiles':
            yield f'{phase}/{buyer}.key'
        for g in range(16):
            for k in KINDS:
                yield f'{phase}/{g}-{k}-{buyer}.json'


def data(buyer, mode, root):
    file = HERE/(buyer+'.xz.b64')
    load = lambda p: json.loads((root/p).read_bytes())
    if mode == 'pack':
        commit_once(file, base64.encodebytes(lzma.compress(canonical({p: load(p) for p in files(buyer)}))))
    values = json.loads(lzma.decompress(base64.decodebytes(file.read_bytes())))
    check(set(values) == set(files(buyer)))
    for p, v in values.items():
        if p.endswith('.key'):
            for f, h in v.items():
                check(digest(Path(f).read_bytes()) == h)
        if mode == 'unpack':
            dest = root/p
            dest.parent.mkdir(exist_ok=True, parents=True)
            commit_once(dest, canonical(v))
        if mode in ('match', 'pack'):
            got = load(p)
            if (v != got if p.endswith('.key') else v[0] != got[0]):
                raise ValueError(p)
    return values


def summary(records, k, buyer):
    time = Counter()
    work = Counter()
    table = Counter()
    status = {}
    for g in range(16):
        f = f'{g}-{k}-{buyer}.json'
        (r, paid), (s, grading), (profiles, proof) = [records[a+'/'+f] for a in PHASES]
        check(len(r['tape']) == len(r['log']) == 32)
        status[g] = {}
        time.update(grade=grading[0], proof=proof)
        time['peak_kib'] = max(time['peak_kib'], paid['peak_kib'])
        for t, v in paid.items():
            if t != 'peak_kib':
                time[t] += v[0]
        work['runs'] += s['executions']
        if buyer == 'active':
            for event in r['log']:
                if event['inverse'] is not None:
                    work['acquisition_fits'] += 1
                    work['bounded_acquisition_fits'] += not event['inverse']['complete']
                q = event['query']
                work['separation_checks'] += q.get('oracle_calls', 0)
                work['splitting_sheets'] += bool(q.get('separators'))
                work['simulated_rows'] += q.get('proposed_predictions', 0)+q.get('paid_predictions', 0)
        for name, grade in s['scores'].items():
            method, lock, n = name.split('-')
            check(grade['body'] == r['locks'][lock]['graphs'][method]['digest'])
            check(len(grade['outputs']) == 768)
            for m in ('hits', 'sheets', 'measured'):
                table[name+'-'+m] += grade[m]
        for n in ('16', '32'):
            lock = r['locks'][n]
            check(digest(canonical(r['tape'][:int(n)])) == lock['prefix'])
            inverse = lock['solver']
            for item in inverse['laws'].values():
                for field in ('stump_trials', 'halves', 'joins', 'blocks'):
                    work[field] += item[field]
            p = profiles[n]
            z = dict(truncated=inverse['truncated'], count=inverse['count'], fallback=lock['fallback'])
            if p['complete']:
                calc = p['calculus']
                z.update(classes=p['stats']['classes'], separate=p['stats']['sheets'],
                         best=calc['best'], upper=calc['unrestricted'], gap=calc['gap'])
            status[g][n] = z
    return dict(scores=table, work=work, time=time, status=status)


def report(mode='read', path=None):
    check(mode in ('read', 'pack', 'match', 'unpack'))
    results = {}
    for b in BUYERS:
        raw = data(b, mode, Path(path) if path else None)
        results[b] = {k: summary(raw, k, b) for k in KINDS}
        results[b]['sha256'] = digest((HERE/(b+'.xz.b64')).read_bytes())
    return results


if __name__ == '__main__':
    print(canonical(report(*sys.argv[1:])).decode())
