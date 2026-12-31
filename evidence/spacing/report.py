"""Recompute screening results from the full paired measurements."""
from collections import Counter
import math
import numpy as np
from lab.graph import check
from work.route import canonical
from .archive import pairs
from .host import KINDS,charges,font
from .pilot import POLICIES

CAPS = [('16','16'),('16','32'),('32','32')]


def relation(m):
    kind,a = m
    if kind in ('Keep','Flip'):
        return ('Keep',)
    if kind=='Repeat':
        return (kind,)
    return (kind,tuple(i%3==j//3 for i in a for j in a))


def summarize():
    bills = Counter()
    panel = {p:{k:[] for k in KINDS} for p in POLICIES}
    for main,cold in pairs():
        g,k,p = main['ix']
        info = main['record']
        score = cold['record']['scores']
        check(info['bill']==charges(info['x']) and len(info['y'])==32)
        ref = relation(font(g,k)[:2])
        for t in ('16','32'):
            check(score[t]['oracle']['sha']==score['16']['oracle']['sha'])
        for name,r in [('search',main),('judge',cold)]:
            bills[name+'_cpu'] += r['time'][0]
            bills[name+'_wall'] += r['time'][1]
            bills[name+'_maxrss_kib'] = max(bills[name+'_maxrss_kib'],r['peak'])
        bills.update({k:v for k,v in info['bill'].items() if k!='lengths'})
        bills['forecasts'] += sum(128*len(b['models']) for b in info['buy'])
        for log in list(info['checks'].values())+info['buy']:
            bills['states'] += log['states']
            bills['extra_draws'] += log['draws']
            bills['accepted_swaps'] += log['accepted']
            bills['calls'] += 1
        b = {}
        for arm in score['16']:
            r = [score[t][arm]['fit'][n] for t,n in CAPS]
            b[arm] = dict(q=[a['q'] for a in r],full=[int(a['rank']==3) for a in r],
                solved=[int(10*a['q'][0]>=9*128) for a in r],
                changed=int(r[0]['pred']!=r[1]['pred']),
                equal=[int(arm=='oracle' or relation(info['plans'][t][arm])==ref) for t,n in CAPS],
                perfect=[int(a['bill'][1]==int(n)) for a,(_,n) in zip(r,CAPS)])
            bills['fits'] += len(r)
        b['numeric'] = [[info['checks'][t][key] for key in ('scales','codes','min')] for t in ('16','32')]
        panel[p][k].append(b)
    scores,comparisons = {},0
    for p,groups in panel.items():
        scores[p] = {}
        for k,rows in groups.items():
            check(len(rows)==8)
            data = {}
            for arm in rows[0]:
                if arm=='numeric':
                    data[arm] = [r[arm] for r in rows]
                    continue
                data[arm] = {field:np.sum([r[arm][field] for r in rows],axis=0).tolist()
                             for field in rows[0][arm]}
                if arm!='pooled':
                    a = np.array([r['pooled']['q'] for r in rows])[:,:,0]
                    d = a-np.array([r[arm]['q'] for r in rows])[:,:,0]
                    data[arm]['pooled_difference_pp'] = (100*d.mean(0)/128).tolist()
                    comparisons += 3
            scores[p][k] = data
    half = math.sqrt(2*math.log(2*comparisons/.05)/8)
    histories = math.ceil(2*math.log(2*comparisons/.05)/(4/128)**2)
    return dict(bill=dict(bills),scores=scores,contrasts=comparisons,half_pp=100*half,
                planning_at_four_lines=histories)


if __name__=='__main__':
    print(canonical(summarize()).decode())
