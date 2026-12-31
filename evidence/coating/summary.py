"""Separate the exposed and constant-tape diagnostics. No rows pooled across editions."""
from collections import Counter
import math,sys
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from . import isolated,archive
from .host import KINDS,source,charges
from .pilot import POLICIES
from .preflight import shape,mirror

CAPS = [('16','16'),('16','32'),('32','32')]


def width():
    from spacing import report
    previous = report.pairs
    try:
        report.pairs = lambda: isolated.pairs('spacing')
        return report.summarize()
    finally:
        report.pairs = previous


def stamps(exposed=False):
    data = archive.pairs() if exposed else isolated.pairs('coating')
    panel = {p:{k:[] for k in KINDS} for p in POLICIES}
    bills = Counter()
    for a,b in data:
        g,k,p = a['ix']
        info = a['record']
        check([g,k,p]==[info['key'],info['kind'],info['policy']])
        score = b['record']['scores']
        check(info['bill']==charges(info['x']) and len(info['y'])==32)
        for name,r in [('search',a),('judge',b)]:
            bills[name+'_cpu'] += r['time'][0]
            bills[name+'_wall'] += r['time'][1]
            bills[name+'_maxrss_kib'] = max(bills[name+'_maxrss_kib'],r['peak'])
        bills.update(info['bill'])
        bills['forecasts'] += sum(128*len(z['short']) for z in info['buy'])
        for log in list(info['checks'].values())+info['buy']:
            for _law,_a,_b,method,n,accept in log['logs']:
                bills[method] += n
                bills['accepted'] += accept
            bills['calls'] += 1
        table = {}
        truth = source(g,k)[:2]
        for arm in score['16']:
            r = [score[t][arm]['fit'][n] for t,n in CAPS]
            selected = [truth if arm=='oracle' else info['plans'][t][arm] for t,n in CAPS]
            def equivalent(model):
                law,tile = model
                if k in ('Keep','Flip'):
                    return law in ('Keep','Flip')
                if k=='Offset':
                    return law==k
                return law==k and shape(tile)==shape(truth[1])
            def reversed_only(model):
                return (k in KINDS[3:] and k==model[0] and not equivalent(model)
                        and shape(mirror(model[1]))==shape(truth[1]))
            table[arm] = dict(q=[v['q'] for v in r],full=[int(v['rank']==2) for v in r],
                    solved=[int(v['q'][0]*10>=9*128) for v in r],
                    changed=int(r[0]['pred']!=r[1]['pred']),
                    equal=[int(equivalent(m)) for m in selected],
                    reflected=[int(reversed_only(m)) for m in selected],
                    perfect=[int(v['bill'][1]==int(n)) for v,(_,n) in zip(r,CAPS)])
            bills['fits'] += len(r)
        panel[p][k].append(table)
    scores,comparisons = {},0
    for p,groups in panel.items():
        scores[p] = {}
        for k,rows in groups.items():
            check(len(rows)==8)
            data = {}
            for arm in rows[0]:
                data[arm] = {field:np.sum([r[arm][field] for r in rows],axis=0).tolist() for field in rows[0][arm]}
                if arm!='pooled':
                    d = np.array([r['pooled']['q'] for r in rows])[:,:,0]-np.array([r[arm]['q'] for r in rows])[:,:,0]
                    data[arm]['pooled_difference_pp'] = (100*d.mean(0)/128).tolist()
                    comparisons += 3
            scores[p][k] = data
    return dict(exposed=exposed,bill=dict(bills),scores=scores,contrasts=comparisons,
                half_pp=100*math.sqrt(2*math.log(2*comparisons/.05)/8))


if __name__=='__main__':
    check(sys.argv[1] in ('exposed','stamps','width'))
    r = width() if sys.argv[1]=='width' else stamps(sys.argv[1]=='exposed')
    print(canonical(r).decode())
