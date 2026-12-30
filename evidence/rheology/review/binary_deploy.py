"""Reconstruct additional competitive deployments after checking the primary files."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import base64
import json
import lzma
import numpy as np

if __package__:
    from . import deployed as d
else:
    import deployed as d


def verify():
    encoded = Path('rheology/addition.xz.b64').read_bytes().strip()
    raw = lzma.decompress(base64.b64decode(encoded,validate=True))
    entries = list(map(json.loads,raw.splitlines()))
    rows = [q for buyer in d.BUYERS for q in d.archive(buyer)[0]]
    d.check(len(entries)==len(rows),'membership')
    counts,tally,methods = Counter(),{},Counter()
    high = 0
    for row,addition in zip(rows,entries):
        h,k,b = [row[key] for key in ('group','kind','policy')]
        d.check([h,k,b]==[addition[key] for key in ('group','kind','policy')],'identity')
        d.check(addition['paid']==d.r.sha(row['paid']),'inputs')
        words,labels = zip(*row['paid'])
        paid = d.f.values(words)
        law = d.r.device(h,k)
        d.check(tuple(d.r.readings(law,paid))==labels,'replies')
        held = d.both(d.r.goals(h))
        truth = d.r.readings(law,held)
        for field in ('caps','specs','stats'):
            d.check(set(addition[field])=={'16','32'},'budgets')
        work = row['trace'][-1]['cost']
        for n in (16,32):
            cap = str(n)
            stats = addition['stats'][cap]
            methods[stats['method']] += 1
            counts['censored'] += int(stats['capped'])
            expected = d.meter(stats,paid[:n],np.abs(np.asarray(labels[:n])-labels[0]))
            d.check(stats['words']==expected,'meter')
            work += expected
            req = addition['caps'][cap]
            d.check(req['gold']==truth.tolist(),'truth')
            tags = ['16'] if n==16 else ['16','32']
            for field in ('outputs','score','mae'):
                d.check(set(req[field])==set(tags),'tags')
            aliases = {}
            for tag in tags:
                spec = addition['specs'][tag]
                out,_ = d.deployment(spec,'',None,paid[:n],held,None,labels[:n])
                errors = abs(truth-out[3])
                correct = int(np.count_nonzero(errors<=20))
                d.check(out==req['outputs'][tag] and req['score'][tag]==correct
                        and req['mae'][tag]==errors.mean(),'deployment')
                other = 'integer' if tag=='16' else 'integer32'
                previous = row['specs'][other]
                if out[0]==d.r.assembly(d.r.coefficients(previous))[0]:
                    d.check(out==row['caps'][cap]['outputs'][other],'other output')
                    aliases[tag] = other
                counts['nominal_steps'] += out[4]
                if tag not in aliases:
                    counts['executed_steps'] += out[4]
                counts['deployments'] += 1
                tally.setdefault(f'{k}_{b}',Counter())[f'{cap}_from_{tag}'] += correct
            d.check(aliases==req['aliases'],'aliases')
            counts['aliases'] += len(aliases)
        high = max(high,work)
        d.check(work<=10_000_000,'cumulative work')
    return dict(source=sha256(raw).hexdigest(),rows=len(entries),totals=tally,
                counts=counts,max_cumulative=high,methods=methods)


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
