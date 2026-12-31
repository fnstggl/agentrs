"""Meter panel contrasts, spent work and additional diagnostics. No confirmation use."""
from math import fsum,log,sqrt
from .records import read,FIRST,path,digest,pack,canonical,require,commit_once,LAWS
from .service import METHODS,CAPS

BUYERS = ('stars','rival','uniform','fixed')
RADIUS = sqrt(2*log(200000/.05)/8)


def paired(samples,block=1):
    require(len(samples)==8,'groups')
    blocks = [fsum(samples[j:j+block])/block for j in range(0,8,block)]
    delta = fsum(blocks)/len(blocks)
    r = RADIUS*sqrt(block)
    return dict(paired=samples,blocks=blocks,mean=delta,interval=[max(-1,delta-r),min(1,delta+r)])


def summarize(a,reference,block=1):
    require(len(a)==len(reference)==8,'units')
    for v in a:
        require(v['first']+v['later']==v['hits']==v['independent']+v['walk']
                and v['q']==v['hits']/1536,'grade arithmetic')
    return dict(q=fsum(v['q'] for v in a)/8,
                reference_minus_arm=paired([x['q']-y['q'] for x,y in zip(reference,a)],block),
                perfect=sum(v['q']==1 for v in a),failed=sum(not v['ok'] for v in a),
                reaches=sum(v['q']>=.95 for v in a),**{k:sum(v[k] for v in a)
                for k in ('hits','first','later','independent','walk','head_floor','inverse','paid_wrong')})


def report():
    locks = {}
    def get(label,first=FIRST):
        locks[label] = digest(path(label).read_bytes())
        return read(label,first)
    panel,ledger,fix = {},{},[]
    for b in BUYERS:
        src = get('tapes-'+b)
        audit = get('audit-'+b)
        second = get('again-simple-'+b)
        records = [get(s+'-'+b) for s in ('base','simple','deeper')]
        results = get('grade-'+b)
        fees = {}
        for key,t in src.items():
            require(t['sha']==audit[key]['sha']==second[key]['sha']==results[key]['sha']
                    and audit[key]['actions']==second[key]['actions']==0,'audit')
            require(second[key]['ref']=={m:v['sha'] for m,v in records[1][key]['arms'].items()},'replay')
            for stage in records:
                for m,a in stage[key]['arms'].items():
                    fees.setdefault(m,[]).append(a['cost'])
                    require(all(v['artifact']==a['sha'] for v in results[key]['arms'][m].values()),'graph')
                    if b=='rival' and m in ('rival','rival-cold') and a['spec']['kind']=='flat':
                        # The frozen inverse returns immediately on the first impossible batch.
                        w = a['work']
                        old = [w[i] for i in ('coarse_batches','coarse_tests','or_tests')]
                        final = t['x'][3+old[0]]
                        require(old==[2,8,4] and all(v.count(6)==2 and v.count(0)==1
                                    and v.count(3)==24 for v in final),'unfinished count')
                        fix.append(dict(g=key[0],k=key[1],arm=m,old=old,actual=[3,12,8],
                                        batch=digest(canonical(final))))
        select = b if b in ('stars','rival') else 'wide'
        paired_table = {}
        for k in LAWS:
            rows = [r['arms'] for (g,label),r in results.items() if label==k]
            paired_table[k] = {}
            for n in ('16','32'):
                table = {}
                reference = [z[select][n] for z in rows]
                for m,y in rows[0].items():
                    if n in y:
                        table[m] = summarize([z[m][n] for z in rows],reference)
                    if not m.endswith('-cold'):
                        require(all(z[m]['16']['artifact']==z[m]['32']['artifact'] for z in rows),'frozen')
                require(table['oracle']['hits']==12288 and not table['oracle']['inverse'],'sentinels')
                paired_table[k][n] = table
        panel[b] = dict(reference=select,table=paired_table)
        ledger[b] = dict(actions=sum(t['prices']['32']['actions'] for t in src.values()),
                 buyer=fsum(t['cost']['cpu'] for t in src.values()),
                 replay=fsum(t['cost']['cpu'] for d in (audit,second) for t in d.values()),
                 apply=fsum(v['cpu'] for t in results.values() for v in t['execution'].values()),
                 judge=fsum(v['cost']['cpu'] for t in results.values() for a in t['arms'].values() for v in a.values()),
                 costs={m:dict(cpu=fsum(v['cpu'] for v in d),peak=max(v['cpu'] for v in d),
                            kib=max(v['kib'] for v in d)) for m,d in fees.items()})
    require(len(fix)==32,'coarse fee corrections')
    first = FIRST+1000
    r = get('receiver-results',first)
    poses,orders,packets = [get('receiver-'+u,first) for u in ('fit','orders')]+[get('messages',first)]
    transfer = {}
    for k in LAWS:
        rows = [v['arms'] for (g,l),v in r.items() if l==k]
        transfer[k] = {}
        for n in ('16','32'):
            stats = {}
            for m in rows[0]:
                if m[:2].isnumeric() and not m.startswith(n):
                    continue
                stats[m] = summarize([d[m] for d in rows],[d[n+'-intact'] for d in rows],
                                     2 if 'unrelated' in m else 1)
                stats[m]['harm'] = paired([d['none']['q']-d[m]['q'] for d in rows],
                                          2 if 'unrelated' in m else 1)
            transfer[k][n] = stats
    ledger['receiver'] = dict(actions=sum(t['prices']['actions'] for t in orders.values()),
             buyer=fsum(v['cost']['cpu'] for v in orders.values()),cold=fsum(v['fee']['cpu'] for v in poses.values()),
             bind=fsum(t['cost']['cpu'] for v in poses.values() for t in v['checks'].values()),
             sender={n:dict(bytes=sum(v['packets'][n]['size'] for v in packets.values()),
                       fresh=fsum(v['packets'][n]['cost']['cpu'] for v in packets.values()),
                       discovery=fsum(v['packets'][n]['discovery']['cpu'] for v in packets.values()))
                     for n in ('16','32')},
             apply=fsum(v['cpu'] for t in r.values() for v in t['execution'].values()),
             judge=fsum(v['cost']['cpu'] for t in r.values() for v in t['arms'].values()))
    service = {}
    g = get('service-results')
    for c in ('stream','once'):
        fees = {}
        service[c] = {}
        for m in METHODS:
            data = get('service-'+m+'-'+c)
            items = [v for t in data.values() for v in t['records'].values()]
            fees[m] = dict(cpu=fsum(v['cost']['cpu'] for v in items),
                    total=fsum(v['cost']['cpu'] for v in items)+ledger['stars']['buyer'],
                    skipped=sum(v['hit'] for v in items),failed=sum(not v['ok'] for v in items),
                    stored=max(v['stored'] for v in items),sent=sum(v['sent'] for v in items),
                    kib=max(v['cost']['kib'] for v in items))
        ledger[c] = fees
        for k in LAWS:
            rows = [v['arms'][c] for (i,l),v in g.items() if l==k]
            service[c][k] = {n:{m:summarize([d[m][n] for d in rows],[d['fresh'][n] for d in rows])
                                for m in METHODS} for n in rows[0]['fresh']}
    return dict(panel=panel,corrections=fix,ledger=ledger,service=service,transfer=transfer,
                locks=locks,radius=RADIUS)


if __name__=='__main__':
    d = report()
    commit_once(path('results'),pack(d))
    for b in BUYERS:
        r = d['panel'][b]
        print(b,r['reference'],*[r['table'][k][n][r['reference']+tag]['hits'] for k in LAWS[-2:]
            for n,tag in [('16',''),('32',''),('32','-cold')]])
    print(d['ledger']['receiver'],d['ledger']['stream'])
