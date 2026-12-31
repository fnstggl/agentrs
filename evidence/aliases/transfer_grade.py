"""Grade recipient artifacts only after they have been closed."""
from math import sqrt,log,comb
import json
import gzip
from .recipient import relabel
from . import host
from .judge import grade,over
from .acquire import ROOT,measure
from work.route import require,canonical,commit_once


def one(r):
    g,k,x,y = r['g'],r['k'],r['tape']['x'],r['tape']['y']
    require(r['tape']['prices']==host.charges(x) and len(y)==len(x)==8,'charges')
    spec = (k,host.source(g,k)[1],1-host.source(r['source'],k)[2])
    words = host.goals(g)
    targets = [host.effects(spec,relabel(w,r['rotation']))[1] for w in words]
    out = {}
    for cohort,data in r['cohort'].items():
        methods = {}
        for name,a in data['arms'].items():
            bad = over(r['price']) or over(r['fitcost']) or over(a['cost'])
            z = grade(a['raw'],x,y,words,targets,bad)
            require(z['hash']==a['hash'],'packet')
            methods[name] = z
        require(methods['none']==methods['deleted'] and
                methods['restored']==methods['intact'],'refit')
        out[cohort] = methods
    require(out['related']['none']==out['misleading']['none'],'baseline')
    return out


def main():
    rec = json.loads(gzip.decompress((ROOT/'recipients.json.gz').read_bytes()))
    require([(r['g'],r['k']) for r in rec]==[(g,k) for g in range(98010,98018)
            for k in host.KINDS[3:]],'coverage')
    rows = []
    for r in rec:
        arms,cost = measure(one,r)
        rows.append(dict(g=r['g'],k=r['k'],arms=arms,cost=cost))
    totals = {}
    for k in host.KINDS[3:]:
        totals[k] = {}
        for q in ('related','misleading'):
            totals[k][q] = {a:[sum(s['arms'][q][a]['hits'] for s in rows if s['k']==k),
                                sum(r['cohort'][q]['arms'][a]['used'] for r in rec if r['k']==k)]
                                for a in rows[0]['arms'][q]}
    m = 2*comb(12,2)
    print(totals)
    print('acquisition, conditioning, assembly, judge CPU')
    print(sum(s['price']['cpu'] for s in rec),sum(s['fitcost']['cpu'] for s in rec),
          sum(a['cost']['cpu'] for s in rec for q in s['cohort'].values() for a in q['arms'].values()),
          sum(s['cost']['cpu'] for s in rows))
    dest = ROOT/'transfers.json.gz'
    commit_once(dest,gzip.compress(canonical(dict(rows=rows,totals=totals,contrasts=m,
                           radius=sqrt(2*log(40*m)/8))),mtime=0))


if __name__=='__main__':
    main()
