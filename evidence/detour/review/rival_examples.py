"""Disjoint local exercises for the direction-based buyer and both cold replays."""
from hashlib import sha256
import json
import random
import resource
import time

if __package__:
    from . import rival
else:
    import rival


def respond(mode,word,add,pages):
    out=[]
    for start in (0,1):
        if len(word)==9:
            here=(pages[0][0]+start)%4
            for raw in pages:
                links=list(zip(*(iter(raw[1:]),)*4))
                path=[here,here]
                for code in word:
                    a=code//5
                    b=[x for x in range(6) if x!=a][code%5]
                    target=links[a][path[-1]]
                    if target==path[-1-mode]:
                        target=links[b][path[-1]]
                    path.append(target)
                here=path[-1]
        else:
            page=pages[-1]
            here=(page[0]+start)%4
            if word:
                here=page[1+here+4*word[0]]
        out.append((here+add)%4)
    return out


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':')).encode()


def fixture(mode,word,add):
    given,seen,locks=[],[],[]
    def ask(order):
        assert len(order)==2 and all(len(p)==25 for p in order)
        assert all(type(v) is int and 0<=v<4 for p in order for v in p)
        locks.append(sha256(canonical([given,seen,order])).hexdigest())
        reply=respond(mode,word,add,order)
        given.append(order)
        seen.append(reply)
        return reply[:]
    start=time.process_time()
    data=rival.buyer(ask)
    buyer=time.process_time()-start
    assert len(given)==32 and given==data['x'] and seen==data['y']
    assert locks==[e['before'] for e in data['events']]
    assert list(range(32))==[e['n'] for e in data['events']]
    assert data['work']['count'] and data['work']['complete']
    generation=[]
    for e in data['events']:
        if 'offers' in e:
            assert 0<=e['selected']<e['offers'] and sum(e['forecast'])==e['sample']
            generation.append(e['offers']*e['sample'])
    work=data['work']
    assert sum(generation)==work.get('menu_evaluations',0)
    fits=[]
    for n in (16,32):
        before=time.process_time()
        picked,bill=rival.solve(given[:n],seen[:n])
        cpu=time.process_time()-before
        assert all(respond(*picked,add,given[i])==seen[i] for i in range(n))
        exact=picked==[mode,word]
        assert bill['complete'] and (exact or bill['count']>1)
        if bill.get('full_bank'):
            assert [mode,word] in bill['offered']
        if n==32:
            assert bill['count']==work['count']
            assert bill.get('tested')==work.get('tested')
        fits.append(dict(n=n,cpu=cpu,count=bill['count'],selected=picked,recovered=exact,
                         tests=bill.get('tested',bill.get('short_evaluations')),
                         compiled_primaries=bill.get('primary_generated',0)))
    return dict(target=[mode,word],offset=add,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                receipt=sha256(canonical(data)).hexdigest(),work=work,buyer_cpu=buyer,fits=fits)


def run():
    records=[]
    for seed in range(13002,13010):
        rng=random.Random(seed)
        law=[rng.randrange(30) for _ in range(9)]
        d=rng.randrange(4)
        for mode in [0,1]:
            records.append(dict(seed=seed,**fixture(mode,law,d)))
    for mode in [0,1]:
        records.append(dict(stress='constant',**fixture(mode,[0]*9,3)))
        records.append(dict(stress='alternating',**fixture(mode,[0,5]*4+[0],2)))
    for d in [0,1]:
        records.append(dict(control='empty',**fixture(0,[],d)))
    for j in range(6):
        records.append(dict(control='single',**fixture(0,[j],j%4)))
    return records


if __name__=='__main__':
    print(canonical(run()).decode())
