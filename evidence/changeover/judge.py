"""Clean grading process. Deserialize the saved structure at each deployment."""
import sys
import json
from .collect import read,archive,measure,ROOT
from .check import score
from .host import goals,world,bill
from work.route import digest,require,canonical


def allowed(cost,seconds):
    return 0<=cost['cpu']<=seconds and 0<cost['kib']<=4194304


def grade(arm,buyer):
    proposals = read(arm,buyer)
    tapes = read('tapes',buyer)
    fixed = (json.loads((ROOT/f'{buyer}.json').read_bytes())['cost']
             if buyer in ('balanced','variance') else None)

    def trial(g,k):
        t = tapes[g,k]
        d = t['data']
        eligible = allowed(t['cost'],30)
        if fixed:
            eligible &= allowed(fixed,30) and t['cost']['cpu']+fixed['cpu']<=30
        s = world(g,k)
        w = goals(g)
        target = [bill(s,a) for a in w]
        caps = {}
        for label,n,m in [('16',16,16),('frozen',16,32),('cold',32,32)]:
            entry = proposals[g,k]['caps'][str(n)]
            require(entry['sha']==digest(canonical([d['x'][:n],d['y'][:n]])),'input')
            ok = eligible and allowed(entry['cost'],15)
            unit = {}
            for model,rec in entry['models'].items():
                raw = rec['raw']
                result = score(raw,d['x'][:m],d['y'][:m],w,target)
                unit[model] = dict(**result,eligible=ok,credit=result['hits'] if ok else 0,
                                   raw_sha=digest(raw.encode()))
            caps[label] = unit
        require({a:b['raw_sha'] for a,b in caps['16'].items()}==
                {a:b['raw_sha'] for a,b in caps['frozen'].items()},'freeze')
        return caps

    def unit(g,k):
        caps,c = measure(trial,g,k)
        return dict(g=g,k=k,caps=caps,cost=c)

    archive('grade-'+arm,buyer,unit)


if __name__=='__main__':
    grade(*sys.argv[1:])
