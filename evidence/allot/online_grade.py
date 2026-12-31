"""Isolated service readout, including failed requests."""
from work.route import digest,require,canonical
from .collect import read,measure,archive
from .judge import evaluate,check
from . import host
from lab.allot import build
from lab.allot_rule import emit


def verify(row,tape):
    g,k = row['g'],row['k']
    s = host.site(g,k)
    w = host.goals(g)
    target = [host.clean(s,q) for q in w]
    records = {}
    for policy,log in row['services'].items():
        records[policy] = {}
        for label,q in log['decisions'].items():
            a = q['model']
            raw = (emit(a['rule'],a['v']) if a['kind']=='induced' else build(a['kind'],a['v'])).dump()
            n = int(label)
            x,y = (tape['data'][field][:n] for field in ('x','y'))
            require(digest(raw.encode())==q['sha'] and q['x_sha']==digest(canonical([x,y])),
                    'request')
            score = evaluate(raw,x,y,w,target)
            require(score['head']==q['head'],'new head')
            ok = log['eligible'] and check(tape['cost'],30)
            records[policy][label] = dict(hits=score['hits'],credit=score['hits'] if ok else 0,
                                         absolute=score['absolute'],sha=digest(canonical(score)))
    require(records['final']==records['final_empty'],'one-call cutoff')
    return records


def run():
    services = read('service','challenge')
    tapes = read('tapes','challenge')
    def unit(g,k):
        out,c = measure(verify,services[g,k],tapes[g,k])
        return dict(g=g,k=k,decisions=out,cost=c)
    archive('grade-service','challenge',unit)


if __name__=='__main__':
    run()
