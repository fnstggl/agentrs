"""Compare a carried incidence bank with the actual cold reconstruction."""
from collections import Counter
import sys
from work.route import canonical,digest,require
from .collect import read,archive,measure
from . import challenge,host
from .judge import evaluate,budget
from lab.makespan import build,execute,refit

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
        if state is None:
            kind = challenge.first(y[:3])
            state = challenge.Bank(kind,y[:3])
            start = 3
        else:
            old = start = len(state.counts)
            state.work = Counter()
        words = list(map(challenge.symbolic,x))
        for i in range(start,n):
            state.expand()
            state.consume(words[i],y[:i+1])
        state.expand()
        if state.control:
            mode,bit = state.control[0]
            v = [r.copy() for r in challenge.CONTROL]
        else:
            mode,bit = kind,0
            v = state.pick(words)
        cost.update(state.work)
        data = (state.tab.tobytes()+state.info.tobytes()+state.prob.tobytes()+
                canonical([kind,state.m,state.counts,state.cost,state.control,state.peak]))
        stored = len(data)
        info = dict(channels=state.m,retained=len(state.tab),state=digest(data))
        p = build(mode,v,bit).dump()
        head = refit(execute(p,x),y)
        result[str(n)] = dict(sha=digest(p.encode()),bytes=len(p),kind=mode,v=v,bit=bit,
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
                p = build(r['kind'],r['v'],r['bit']).dump()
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
