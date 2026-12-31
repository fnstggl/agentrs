"""Execute saved graphs in a clean process. No solver imports."""
import sys
from lab.allot import build
from work.route import canonical,digest,require
from .collect import read,archive,measure
from . import host


from .judge import evaluate,check


def test(t,f):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    w = host.goals(g)
    s = host.site(g,k)
    target = [host.clean(s,a) for a in w]
    caps = {}
    for label,n,m in [('16',16,16),('frozen',16,32),('cold',32,32)]:
        part = f['caps'][str(n)]
        require(part['sha']==digest(canonical([x[:n],y[:n]])),'wrong receipts')
        ok = check(t['cost'],30) and check(part['cost'],15)
        out = {}
        for name,h in part['models'].items():
            if h['kind']=='induced':
                from lab.allot_rule import emit
                raw = emit(h['rule'],h['v'],h['edit']).dump()
                require(len(h['v'])==2 and h['edit'] in ('cut','sham','none'),'model')
            else:
                raw = build(h['kind'],h['v']).dump()
            require(digest(raw.encode())==h['sha'] and len(raw)==h['bytes'],'round trip')
            q = evaluate(raw,x[:m],y[:m],w,target)
            out[name] = dict(**q,eligible=ok,credit=q['hits'] if ok else 0)
            if label=='frozen':
                require(q['sha']==caps['16'][name]['sha'],'frozen bytes')
        if 'live' in out:
            require(out['live']==out['restore'],'restored predictions')
            require(all(out['live'][j]==out['sham'][j] for j in ('head','counts','pred','hits')),
                    'sham')
        caps[label] = out
    return dict(caps=caps)


def run(arm,buyer):
    tapes = read('tapes',buyer)
    fits = read(arm,buyer)
    def unit(g,k):
        t = tapes[g,k]
        result,c = measure(test,t,fits[g,k])
        return dict(g=g,k=k,cost=c,**result)
    archive('grade-'+arm,buyer,unit)


if __name__=='__main__':
    run(*sys.argv[1:])
