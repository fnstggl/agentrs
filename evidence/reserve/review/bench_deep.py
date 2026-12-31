"""Verify the longer fit against the same logged prefixes and no extra acquisitions."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

if __package__:
    from . import bench_check as c,bench_search as search
else:
    import bench_check as c,bench_search as search
h,r,check = c.h,c.r,c.check


def buyer(root,name,held):
    tapes,meta = r.tapes(root,name)
    tables = {a:r.read(root,a+'-'+name) for a in ('base','checks','fit','deep','longer')}
    meters,peak = defaultdict(list),defaultdict(Counter)
    units,seen,work = {},{},Counter()
    cases = []
    for key,t in tapes.items():
        check(all(tab[key]['sha']==t['sha'] for tab in tables.values()),'shared purchases')
        units[key] = {}
        start = tables['base'][key]['arms']['start']
        ref = tables['checks'][key]['arms']['start']
        units[key]['start'] = c.deploy(key,t,held[key],start,ref,'start')[0]
        fitted,scored = [tables[a][key]['arms'] for a in ('deep','longer')]
        check(set(fitted)==set(scored)=={'deep','deep-cold','best','best-cold'},'all longer arms')
        for n,suffix in ((16,''),(32,'-cold')):
            main,extra = [fitted[a+suffix] for a in ('deep','best')]
            w = main['work']
            r.same([w,main['fit']],[extra['work'],extra['fit']],'shared search')
            first = w['first']
            r.same([first['kind'],first['jobs']],[extra['kind'],extra['jobs']],'first solution')
            short = tables['fit'][key]['arms']['rival'+suffix]
            m = c.vm.released(main['kind'],main['jobs'])
            work.update(search.calls(t,n,w,False,m,True))
            meters['search'].append(main['fit'])
            for a in ('deep','best'):
                tag = a+suffix
                c.charge(fitted[tag])
                result,cost,split = c.deploy(key,t,held[key],fitted[tag],scored[tag],tag)
                peak[fitted[tag]['kind']] |= Counter(cost)
                units[key][tag] = result
                sig = r.digest([t['x'][:n],t['y'][:n],a])
                check(seen.setdefault(sig,fitted[tag]['raw'])==fitted[tag]['raw'],'prefix identity')
                meters[tag].append(fitted[tag]['cost'])
                meters['emission'].append(fitted[tag]['emission'])
                meters['grade'].extend(z['cost'] for z in scored[tag].values())
                work.update(graphs=1,grades=len(result),paid_bits=sum(14*int(k) for k in result),
                    held_bits=3072*len(result),invalid=sum(not z['passed'] for z in result.values()))
            if key[1] not in ('Reserve','Fill'):
                continue
            true,flip = h.world(*key)
            check(search.objective(true,search.observations(t['x'][:n],t['y'][:n]))==0,
                 'attainable objective')
            info = dict(g=key[0],k=key[1],n=n,energy=w['best'],short=short['work']['best'],
                wrong_law=m[0]!=true[0],equivalent=h.witness(m,true) is None,miss=w['paid_errors'])
            if n==32 and w['best']>0 and m[0]!='single':
                info['neighbors'] = search.terrain(t['x'],t['y'],m,w['best'])
            cases.append(info)
    return dict(data=meta['sha'],archives={k:r.digest(list(t.values())) for k,t in tables.items()},
                work=work,units=r.digest(list(units.values())),cases=cases,hardware=peak,
                meters={k:r.timing(rows) for k,rows in meters.items()},results=c.group(units))


def report(root,names):
    held,ledger = r.cases(root)
    return dict(goals=ledger['sha'],buyers={name:buyer(root,name,held) for name in names})


if __name__=='__main__':
    print(r.canonical(report(Path('reserve'),sys.argv[1:] or (*r.FIXED,'rival','mix'))).decode())
