"""Request matched fits and separately meter caching in the conventional solver."""
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import star
from .collect import measure,read,archive
from .judge import budget,evaluate
from lab.pulse import execute,refit,build
from work.route import require,canonical,digest
from . import host

POLICIES = ('fresh','matrix','grid','one','single')
DEADLINES = (4,8,16,32)


def serve(policy,prefixes):
    records,counts = {},Counter()
    keep = policy in ('matrix','grid','single')
    saved = policy in ('grid','single')
    handles = {}
    start_grid = star.calibration_forms

    def grid(forms,y,work):
        # Work on a fresh copy. The underlying method modifies log weights in place.
        if 'grid' in handles:
            work['restored_grids']+=1
            return np.frombuffer(handles['grid'],dtype='<f8').reshape(4,-1).copy()
        data = start_grid(forms,y,work)
        if saved:
            handles['grid'] = np.stack(data).astype('<f8').tobytes()
        return data

    # A local callback leaves the registered solver unchanged on disk. One process.
    with patch.object(star,'calibration_forms',grid):
        for x,y in prefixes:
            obs = star.orient(y)
            k = handles.get('mode',b'').decode()
            if not k:
                k = star.commission(obs,counts)
            if keep:
                handles['mode'] = k.encode()
            if k=='static':
                kind,v = star.static(x,y,counts)
            else:
                kind = k
                if 'rows' in handles:
                    past = np.frombuffer(handles['rows'],dtype='<f8').reshape(-1,16,16)
                    forms = np.concatenate([past,star.bank(x[len(past):],kind)])
                    counts['restored_rows']+=len(past)
                else:
                    forms = star.bank(x,kind)
                if keep:
                    handles['rows'] = forms.astype('<f8').tobytes()
                params = star.conditional(forms,obs,counts)
                v = star.optimize(forms,obs,kind,params,counts)
            raw = build(kind,v).dump()
            h = refit(execute(raw,x),y)
            records[str(len(x))] = dict(kind=kind,v=v,head=h.tolist(),sha=digest(raw.encode()),
                 bytes=len(raw),stored=sum(map(len,handles.values())),
                 state={t:digest(b) for t,b in handles.items()},input=digest(canonical([x,y])))
    return dict(records=records,counts=dict(counts))


def service():
    tapes = read('tapes','star')
    orig = read('star','star')
    order = list(tapes)
    def unit(g,k):
        row = tapes[g,k]['data']
        result = {}
        j = order.index((g,k))%len(POLICIES)
        names = POLICIES[j:]+POLICIES[:j]
        for name in names:
            final = name in ('single','one')
            seq = ([32] if final else DEADLINES)
            prefixes = ((row['x'][:n],row['y'][:n]) for n in seq)
            z,c = measure(serve,name,prefixes)
            for label,v in z['records'].items():
                if label in ('16','32'):
                    require(orig[g,k]['caps'][label]['models']['star']['sha']==v['sha'],'grade mismatch')
            good = budget(tapes[g,k]['cost']) and c['cpu']<=(15 if final else 60) and c['kib']<=4194304
            result[name] = dict(**z,cost=c,eligible=good)
        for name,d in result.items():
            for n,r in d['records'].items():
                require(all(r[f]==result['fresh']['records'][n][f] for f in
                        ('sha','input','head','kind','v','bytes')),'unequal')
        return dict(g=g,k=k,schedules=result,order=names)
    archive('requests','star',unit)


def grade():
    raw,tapes = read('requests','star'),read('tapes','star')
    def check(g,k):
        w = host.goals(g)
        targets = [host.clean(host.site(g,k),a) for a in w]
        tape = tapes[g,k]['data']
        data = {}
        for name,entry in raw[g,k]['schedules'].items():
            data[name] = {}
            for label,item in entry['records'].items():
                s = build(item['kind'],item['v']).dump()
                m = int(label)
                x,y = tape['x'][:m],tape['y'][:m]
                require(item['input']==digest(canonical([x,y])),'history')
                q = evaluate(s,x,y,w,targets)
                require(q['head']==item['head'] and q['sha']==item['sha'],'fit')
                data[name][label] = dict(hits=q['hits'],credit=q['hits'] if entry['eligible'] else 0,
                                         digest=digest(canonical(q)))
        return data
    def unit(g,k):
        r,c = measure(check,g,k)
        return dict(g=g,k=k,grade=r,cost=c)
    archive('grade-requests','star',unit)


if __name__=='__main__':
    import sys
    {'service':service,'grade':grade}[sys.argv[1]]()
