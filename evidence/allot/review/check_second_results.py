"""Reconcile all 179 portfolio entries with the individual deployments."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import json
import numpy as np
if __package__:
    from . import check_allocation_bounds as ab
else:
    import check_allocation_bounds as ab

s=ab.s
v=ab.v
check=v.check


def timing(records):
    values=list(records)
    return dict(cpu=sum(x['cpu'] for x in values),max_cpu=max(x['cpu'] for x in values),
                wall=sum(x['wall'] for x in values),peak_kib=max(x['kib'] for x in values))


@lru_cache(500)
def plane(req,slot):
    # Product order for all 65,536 input pairs. Pack before comparison.
    a=np.asarray(v.projections(req),np.int16)
    b=np.asarray(v.projections(slot),np.int16)
    return int.from_bytes(np.packbits(np.less_equal.outer(a,b)).tobytes(),'little')


def code(q):
    return plane(*map(tuple,q))


def match(folder,header):
    expected=ab.PLAN
    keys={}
    clocks={}
    hashes={'report.json'}
    size=Counter()
    max_err=0.
    for buyer,arms in expected.items():
        tapes=v.archive(folder,'tapes',buyer)
        oracle=v.archive(folder,'grade-oracle',buyer)
        price=[v.evidence(t,buyer) for t in tapes]
        clocks[buyer]=dict(**timing(t['cost'] for t in tapes),
                           acquisitions=sum(v.tariff(x)['actions'] for x,y in price))
        hashes.update((f'tapes-{buyer}.json.gz',f'grade-oracle-{buyer}.json.gz'))
        truth=[]
        for t,ref,(x,y) in zip(tapes,oracle,price,strict=True):
            g,k=t['g'],t['k']
            site=v.site(g,k)
            goals=v.goals(g)
            actual=v.direct(k,site['v'],x+goals)
            clean=v.clean(site,actual[32:])
            check(ref['target']==clean and ref['caps']['32']['counts']==actual,'oracle')
            truth.append((site,actual,clean))
        for arm in arms:
            raw=v.archive(folder,'grade-'+arm,buyer)
            fits=v.archive(folder,arm,buyer)
            if arm=='sites' or buyer=='invest':
                hashes.update((f'{arm}-{buyer}.json.gz',f'grade-{arm}-{buyer}.json.gz'))
            clocks[f'{arm}-{buyer}']=dict(grade=timing(r['cost'] for r in raw),
                  fit=timing(f['caps'][cap]['cost'] for f in fits for cap in ('16','32')))
            for name in raw[0]['caps']['16']:
                tag=buyer+('-sites-' if arm=='sites' else '-')+name
                check(tag not in keys,'duplicate model')
                keys[tag]=(buyer,arm,name)
                levels=header['summary'][tag]
                diagnostics=header['metrology'][tag]
                check(set(levels)==set(v.LAWS) and set(diagnostics)==set(v.LAWS[3:]),'laws')
                for k in v.LAWS:
                    acc=[]
                    diag=[]
                    for t,f,r,(site,actual,clean) in zip(tapes,fits,raw,truth,strict=True):
                        if t['k']!=k:
                            continue
                        caps=[]
                        profile=[]
                        models=[f['caps'][cap]['models'][name] for cap in ('16','32')]
                        for stage,(cap,n) in s.d.STAGES.items():
                            rule=f['caps'][cap]
                            record=r['caps'][stage][name]
                            ok=v.allowed(t['cost'],30) and v.allowed(rule['cost'],15)
                            delta=[abs(a-b) for a,b in zip(record['pred'],clean,strict=True)]
                            hit=sum(e<=.9 for e in delta)
                            err=abs(sum(delta)-record['absolute'])
                            max_err=max(max_err,err)
                            check(err<1e-8 and record['sha']==rule['models'][name]['sha'],'model')
                            check(record['hits']==hit and record['eligible'] is ok and
                                  record['credit']==hit*int(ok),'measurement')
                            caps.append((int(ok)*hit,sum(delta),int(not ok)))
                            seen=record['counts']
                            check(len(seen)==n+128,'trace length')
                            agree=[int(a==b) for a,b in zip(seen,actual[:n]+actual[32:],strict=True)]
                            profile.append([sum(agree[:16]),sum(agree[16:n]) if n==32 else None,
                                            sum(agree[n:]),site['sign']*record['head'][1]])
                            size.update(grades=1,forecasts=len(delta))
                        acc.append(caps)
                        if k in v.LAWS[3:]:
                            goal=code(site['v'])
                            planes=[65536-(code(m['v'])^goal).bit_count() for m in models]
                            diag.append(dict(plane=planes,alignment=profile,
                                             rule=[m.get('rule',m['kind']) for m in models]))
                            size.update(planes=2,unused_projections=sum(
                                m['kind']=='induced' and m['rule'][0]==0 for m in models))
                    metrics=s.d.collect(acc)
                    reported=levels[k]
                    check(reported['by_group']==metrics['groups'] and reported['hits']==list(metrics['hits'])
                          and reported['failed']==sum(x[2] for row in acc for x in row),'group metrics')
                    check(reported['solved']==[sum(row[i][0]>=104 for row in acc) for i in range(3)]
                          and reported['freeze']==metrics['frozen'] and reported['reopen']==metrics['cold'],
                          'crossings')
                    check(all(abs(a-b/1024)<1e-11 for a,b in zip(reported['absolute'],metrics['absolute'],
                          strict=True)),'mean absolute')
                    reference=header['summary']['challenge-sites-live'][k]['hits']
                    difference=[100*(u-t)/1024 for u,t in zip(reference,metrics['hits'])]
                    check(header['live_minus_arm_points'][tag][k]==difference,'signed difference')
                    if diag:
                        check(diagnostics[k]==diag,'agreement')
                    size.update(arm_laws=1,contrasts=3)
    check(header['clocks']==clocks,'clocks')
    check(header['sources']=={f:v.sha((folder/f).read_bytes()) for f in hashes},'sources')
    check(set(keys)==set(header['summary'])==set(header['metrology'])==set(header['live_minus_arm_points']),
          'model coverage')
    return size,max_err


def run(folder):
    header=json.loads((folder/'second_results.json').read_bytes())
    digest=json.loads((folder/'review'/'check_allocation_bounds.json').read_bytes())
    check(v.canonical(ab.run(folder))==v.canonical(digest),'prior review')
    last=digest['unions'][-1]
    check(header['methods']==last['methods']==179 and header['M']==last['comparisons'] and
          header['radius']==last['radius'] and header['radius']>=2 and
          header['clipped_fraction']==[-1,1],'uncertainty')
    size,err=match(folder,header)
    return dict(prior=digest['endpoint_sha'],joined=v.sha(header),bounds=last,
                checks=size,absolute_sum_error=err)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    print(v.canonical(run(folder)).decode())
