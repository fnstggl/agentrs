"""Generic retained beam versus warm-index fresh fits. No generated purchases."""
import ctypes as ct

from .collect import archive,read,measure
from . import active
from lab.changeover import build,execute,refit
from work.route import require,digest


def setup():
    lib = active.lib()
    p = ct.c_void_p
    lib.snapshot.argtypes = lib.footprint.argtypes = [p]
    lib.snapshot.restype = p
    lib.footprint.restype = ct.c_int64
    with active.engine() as h:
        active.append(h,[],10.)


def answer(h,x,y):
    values = (ct.c_int*30)()
    scores = (ct.c_double*6)()
    kind = active.lib().coa_choose(h,values,scores)
    require(kind>=0,'unknown model')
    recipe = values[:10] if kind<2 else [values[i:i+10] for i in (0,10,20)]
    raw = build(active.LAWS[kind],recipe).dump()
    head = refit(execute(raw,x),y)
    return dict(sha=digest(raw.encode()),bytes=len(raw),head=head.tolist(),
                updates=active.stats(h)['updates'],work=active.stats(h))


def serve(policy,x,y):
    results = {}
    footprint = 0
    if policy=='retain':
        with active.engine() as h:
            for i,(w,price) in enumerate(zip(x,y,strict=True),1):
                active.append(h,w,price)
                if i==16:
                    footprint = active.lib().footprint(h)
                    view = active.lib().snapshot(h)
                    require(view,'snapshot')
                    try:
                        results['16'] = answer(view,x[:16],y[:16])
                    finally:
                        active.lib().coa_close(view)
            results['32'] = answer(h,x,y)
    else:
        for n in ([16,32] if policy=='fresh' else [32]):
            with active.engine() as h:
                for w,price in zip(x[:n],y[:n],strict=True):
                    active.append(h,w,price)
                results[str(n)] = answer(h,x[:n],y[:n])
    count = sum(v['updates'] for v in results.values()) if policy=='fresh' else results['32']['updates']
    return dict(outputs=results,copied=footprint,updates=count)


def run():
    _,setup_cost = measure(setup)
    tapes = read('tapes','active')
    grades = read('grade-tree','active')
    order = ['retain','fresh','final']
    index = {key:i for i,key in enumerate(tapes)}
    def case(g,k):
        data = tapes[g,k]['data']
        records = {}
        for policy in order[::1 if index[g,k]%2==0 else -1]:
            out,c = measure(serve,policy,data['x'],data['y'])
            ok = c['cpu']<=(15 if policy=='final' else 30) and c['kib']<=4194304
            matched = True
            for n,v in out['outputs'].items():
                ref = grades[g,k]['caps']['16' if n=='16' else 'cold']['tree']
                if v['sha']!=ref['raw_sha'] or v['head']!=ref['head']:
                    matched = False
            records[policy] = dict(**out,cost=c,eligible=ok,same=matched)
        return dict(g=g,k=k,setup=setup_cost if index[g,k]==0 else None,records=records)
    archive('service','active',case)


if __name__=='__main__':
    run()
