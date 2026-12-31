"""Compare a carried partition frontier with the actual cold reconstruction."""
from collections import Counter
import sys
from work.route import canonical,digest,require
from .collect import read,archive,measure
from . import challenge,host
from .judge import evaluate,budget
from lab.bitcost import build,execute,refit

ARMS = ('live','reset','one','single')
TIMES = (4,8,16,32)


def serve(prefixes,carry):
    result = {}
    state = kind = None
    for x,y in prefixes:
        n = len(x)
        old = 0
        if not carry:
            state = kind = None
        cost = Counter()
        if kind is None:
            kind,_ = challenge.choose(x[:3],y[:3],True,cost)
            if cost['guard']:
                require(x[3]==[15]*10,'mode check')
                kind,_ = challenge.choose(x[:4],y[:4],True,cost)
        if kind in challenge.DYNAMIC:
            if state is None:
                state = challenge.Bank(kind,y[:3])
                start = 3
            else:
                old = start = len(state.cost)
                state.work = Counter()
            for i in range(start,n):
                state.expand()
                state.consume(x[i],y[:i+1])
            state.expand()
            mode,level = kind,0
            v = state.complete(x)
            cost.update(state.work)
            stored = (state.tab.nbytes+state.left.nbytes+state.prob.nbytes+
                      len(canonical([kind,state.m,state.cost,state.meter,state.peak])))
            fingerprint = digest(state.tab.tobytes()+state.left.tobytes()+state.prob.tobytes()
                             +canonical([kind,state.m,state.cost,state.meter]))
            info = dict(channels=state.m,retained=len(state.tab),state=fingerprint)
        else:
            mode,level = challenge.choose(x,y,False,cost)
            v = challenge.CONTROL.copy()
            stored = len(kind.encode())
            info = dict(channels=0,retained=0,state=digest(kind.encode()))
        p = build(mode,v,level).dump()
        head = refit(execute(p,x),y)
        result[str(n)] = dict(sha=digest(p.encode()),bytes=len(p),kind=mode,v=v,level=level,
            head=head.tolist(),prefix=digest(canonical([x,y])),resume=old,counts=dict(cost),
            stored=stored if carry else 0,**info)
    return result


def run():
    tapes,bench = read('tapes','challenge'),read('challenge','challenge')
    def unit(g,k):
        tape = tapes[g,k]['data']
        j = (g+host.LAWS.index(k))%4
        order = ARMS[j:]+ARMS[:j]
        services = {}
        for a in order:
            end = a in ('one','single')
            history = ((tape['x'][:n],tape['y'][:n]) for n in ([32] if end else TIMES))
            out,c = measure(serve,history,a in ('live','single'))
            ok = budget(tapes[g,k]['cost']) and c['cpu']<=(15 if end else 60) and c['kib']<=4194304
            for n,r in out.items():
                if n in ('16','32'):
                    model = bench[g,k]['caps'][n]['models']['challenge']
                    require(model['sha']==r['sha'],'common cap')
            services[a] = dict(decisions=out,cost=c,eligible=ok)
        live = services['live']['decisions']
        for r in services.values():
            for n,q in r['decisions'].items():
                require(all(q[h]==live[n][h] for h in ('sha','prefix','head','state')),'cache')
        return dict(g=g,k=k,order=order,services=services)
    archive('service','challenge',unit)


def grade():
    tapes,raw = read('tapes','challenge'),read('service','challenge')
    def verify(g,k):
        s = host.site(g,k)
        w = host.goals(g)
        target = [host.clean(s,z) for z in w]
        tape = tapes[g,k]['data']
        data = {}
        for a,log in raw[g,k]['services'].items():
            data[a] = {}
            for n,r in log['decisions'].items():
                p = build(r['kind'],r['v'],r['level']).dump()
                x,y = tape['x'][:int(n)],tape['y'][:int(n)]
                require(digest(canonical([x,y]))==r['prefix'],'future')
                q = evaluate(p,x,y,w,target)
                require(q['sha']==r['sha'] and q['head']==r['head'],'price')
                data[a][n] = dict(hits=q['hits'],credit=q['hits'] if log['eligible'] else 0,
                                 sha=digest(canonical(q)))
        return data
    def unit(g,k):
        z,c = measure(verify,g,k)
        return dict(g=g,k=k,cost=c,results=z)
    archive('grade-service','challenge',unit)


if __name__=='__main__':
    {'run':run,'grade':grade}[sys.argv[1]]()
