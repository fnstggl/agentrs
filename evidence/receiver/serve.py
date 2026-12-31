"""Online requests. Expose only current or earlier words before a decision."""
from pathlib import Path
import resource,sys
from lab.patch_flow import LINEAR,ROUTE,build,results,check
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .screen import KINDS,goals,answers,load,charges
from .mass import draw,library
from .review.solver import Posterior
from .retain import costs,graph,weights,matchings,rank
import numpy as np

MODES = ('fresh','keep','plain','flat','reservoir','cache','sample','installed')
CAPS = (4,8,16,32)


def generate(x,y,mode,w):
    if y[0]!=y[1]:
        return [ROUTE],{}
    if mode=='installed' or all(v!=y[0] for v in y[2:]):
        return [LINEAR],{}
    h = Posterior()
    for q,v in zip(x,y,strict=True):
        h.append(q,v)
    n = 1 if mode=='sample' else 2048
    rows,features,bill = draw(3,h.data,n,19096350)
    if mode=='sample':
        return [graph(rows[0])],bill
    if mode=='reservoir':
        js = []
        taken = set()
        for i,row in enumerate(rows):
            code = tuple(row)
            if code not in taken:
                taken.add(code)
                js.append(i)
                if len(js)==8:
                    break
        bill['visited'] = js[-1]+1 if len(js)==8 else n
    else:
        v = costs(features,w['flat' if mode=='flat' else 'live'])
        if mode in ('fresh','cache'):
            js = [int(v.argmin())]
        else:
            order = np.argsort(v,kind='stable')
            diverse,plain,*_ = rank(rows,order)
            js = plain if mode=='plain' else diverse
            bill['stable_sort'] = n
        bill['valuations'] = n
    return [graph(rows[j]) for j in js],bill


def reply(m,a):
    mode,approve,eligible = m
    if mode=='linear':
        return 0
    if mode=='route':
        return int(not (a[-2]&4))
    def matches(g,p,q):
        x = (int(not ((p^q)&16)),int(not ((p^q)&8)),p>>2&1,q>>2&1,p>>1&1,q>>1&1,p&1,q&1)
        return any(x[i]==b and x[j]==v for i,b,j,v in g)
    p,q = (a[0]//2)&31,(a[1]//2)&31
    first = matches(approve,p,q)
    if len(a)==2:
        return int(first)
    s = (a[2]//2)&31
    if first:
        return int(not matches(approve,q,s))
    return int(matches(eligible,p,q) and matches(approve,s,q) and
               (mode=='latch' or matches(eligible,s,q)))


def request(mode,w,state,dx,dy,q):
    x,y,old,raw,errors = state
    x,y = x+dx,y+dy
    count = 0
    choices = []
    if mode not in ('fresh','sample','installed'):
        for m in old:
            for a,v in zip(dx,dy,strict=True):
                count += 1
                if reply(m,a)^v!=1-y[0]:
                    break
            else:
                choices.append(m)
    hit = bool(choices)
    proposals = {}
    if not hit:
        choices,proposals = generate(x,y,mode,w)
    chosen = choices[0]
    cached = bool(old and old[0]==chosen)
    if not cached:
        raw = build(chosen).dump()
        errors = 0
        xx,yy = x,y
    else:
        xx,yy = dx,dy
    errors += int((results(raw,xx)!=yy).sum())
    n = len(x)
    sign = int(2*errors>n)
    z = (results(raw,q)^sign).tolist()
    state = [x,y,choices,raw,errors]
    record = dict(sha=digest(raw.encode()),choices=choices,sign=sign,paid=[errors,n-errors],
                  retained=hit,cached=cached,fit_rows=len(xx),compatibility=count,
                  proposals=proposals,answers=z,state_bytes=len(canonical(state)))
    return record,state


def stream(mode,w,tape,queries,truth,deadlines):
    prev = 0
    state = [[],[],[],'',0]
    spent = elapsed = 0.
    failed = False
    report = {}
    for n in deadlines:
        t = now()
        row,state = request(mode,w,state,tape['x'][prev:n],tape['y'][prev:n],queries[n])
        cpu,wall = since(t)
        spent += cpu
        elapsed += wall
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        failed = failed or spent>4 or row['state_bytes']>2**20 or peak>2**20
        score = sum(u==v for u,v in zip(row['answers'],truth[n],strict=True))
        prev = n
        report[str(n)] = dict(result=row,raw=score,hits=0 if failed else score,failed=failed,
                              cpu=spent,wall=elapsed,peak=peak)
    return report


def run(root):
    t = now()
    dest = root/'serve'
    dest.mkdir(exist_ok=True)
    w = weights(root)
    library()
    matchings()
    draw(3,[],1,19096350)
    inp = load(root/'pool'/'seek'/'key')
    check(w==inp['weights'] and all(digest(Path(p).read_bytes())==v for p,v in inp['files'].items()))
    code = {p:digest(Path(p).read_bytes()) for p in ('receiver/requests.md','receiver/serve.py','receiver/host.py')}
    commit_once(dest/'key',canonical(dict(prior=inp,files=code)))
    if not (dest/'setup').exists():
        commit_once(dest/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (dest/name).exists():
                continue
            t = now()
            tape = load(root/'buy'/'seek'/name)[0]['tape']
            def test(n):
                pool = goals(1300000+64*g+n)
                return [v for j,v in enumerate(pool) if j%64<8]
            queries = {n:test(n) for n in CAPS}
            truth = {n:answers(g,k,q) for n,q in queries.items()}
            data = dict(charges=charges(tape['x']),inputs=digest(canonical(list(queries.values()))),
                        labels=digest(canonical(list(truth.values()))),methods={})
            bill = dict(fixture=since(t))
            for mode in MODES:
                online = stream(mode,w,tape,queries,truth,CAPS)
                once = stream(mode,w,tape,queries,truth,(32,))['32']
                data['methods'][mode] = dict(online=online,once=once)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest/name,canonical([data,bill]))
        print(g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
