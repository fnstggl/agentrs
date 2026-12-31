"""Validate four reported panels and all blocked contrasts against raw records."""
from collections import defaultdict
import gzip,json,math
if __package__:
    from .check_extra import W,read,sha,total
else:
    from check_extra import W,read,sha,total


def report(name):
    with gzip.open(W.HERE/(name+'.json.gz')) as stream:
        return json.load(stream)


def costs(actual,expected):
    assert set(actual)==set(expected)
    for k,v in actual.items():
        assert abs(expected[k]-v)<1.e-10


def blocked(xs,ys):
    d=[x-y for x,y in zip(xs,ys,strict=True)]
    assert len(d)==8
    m=math.fsum(d)/8
    eps=math.sqrt(math.log(2*50000/.05)/4)
    return dict(pairs=d,wins=sum(q>0 for q in d),losses=sum(q<0 for q in d),
                difference_pp=m*100,lower=100*max(-1,m-eps),upper=100*min(1,m+eps))


def entry(arm,stage):
    if stage=='service':
        return {n:b['score'] for n,b in arm.items()},arm['32']['cumulative']
    if stage=='cuts':
        return arm['scores'],total(arm['charge'],*(s['fee'] for s in arm['scores'].values()))
    return {'end':arm['score']},total(arm['charge'],arm['score']['fee'])


def audit():
    nominal=report('supplement')
    contrast={}
    output={}
    for stage,base in dict(cuts='original',late='true',reuse='absent',service='warm').items():
        block=nominal[stage]
        data=read(stage)
        estimates={}
        charges=defaultdict(list)
        for r in data:
            for m,arm in r['arms'].items():
                scores,cost=entry(arm,stage)
                charges[m].append(cost)
                for n,s in scores.items():
                    estimates.setdefault((r['k'],m,n),[]).append(s)
        assert set(charges)==set(block['work'])
        for m,money in charges.items():
            costs(total(*money),block['work'][m])
        num=0
        failures=0
        for (k,m,n),receipts in estimates.items():
            actual=block['cases'][k][m][n]
            q=[z['q'] for z in receipts]
            ok=sum(not z['ok'] for z in receipts)
            assert len(q)==8 and q==actual['scores'] and math.fsum(q)/8==actual['q']
            assert sum(v>=.9 for v in q)==actual['solved'] and ok==actual['failed']
            num+=8
            failures+=ok
            if m!=base:
                other=[z['q'] for z in estimates[k,base,n]]
                contrast[f'{stage}/{k}/{m}/{n}']=blocked(other,q)
            if stage=='reuse' and m not in ('intact','absent'):
                other=[z['q'] for z in estimates[k,'intact',n]]
                contrast[f'{stage}/{k}/{m}/intact']=blocked(other,q)
        if stage=='late':
            num+=len(data)
            failures+=sum(not r['opening']['score']['ok'] for r in data)
            for label,bill in block['buyer'].items():
                costs(total(*(r['tapes'][label]['cost'] for r in data)),bill)
            for k in W.KINDS:
                assert block['onset'][k]==[[r['twin'],r['first']] for r in data if r['k']==k]
            output['shared_opening']=total(*(r['opening']['cumulative'] for r in data))
        if stage=='service':
            buy=total(*(r['buy'] for r in data))
            costs(buy,block['buyer'])
            rates=block['work']
            def duration(m):
                return buy['cpu']+rates[m]['cpu']
            for m in charges:
                work=[u['work'] for r in data for u in r['arms'][m].values()]
                assert block['storage'][m]==max(w['bytes'] for w in work)
                assert block['reuse'][m]==sum(w['reason']=='reuse' for w in work)
                assert abs(block['saving'][m]-(1-duration('warm')/duration(m)))<1.e-11
        if stage=='reuse':
            costs(total(*(r['tape']['cost'] for r in data)),block['buyer'])
            assert sum(r['source']['bytes'] for r in data)==block['bytes']
            for kind,c in block['donor'].items():
                costs(total(*(r['source'][kind] for r in data)),c)
            output['false_donor_strip']=total(*(r['false']['stripping'] for r in data))
        assert (num,failures)==(block['grades'],block['failed'])
        output[stage]=dict(grades=num,failed=failures,cells=len(estimates),work=sha(block['work']))
    assert contrast==report('paired')
    assert all(e['lower']==-100 and e['upper']==100 for e in contrast.values())
    return dict(output,contrasts=len(contrast),digest=sha(contrast))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,indent=1))
