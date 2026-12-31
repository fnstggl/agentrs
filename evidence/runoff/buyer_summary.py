"""Cross buyer quality and collector work with all 16 groups preserved."""
from collections import Counter,defaultdict
from math import log,sqrt
from pathlib import Path
import sys,json
from lab.graph import check
from work.route import canonical,commit_once,digest
from .host import source
from .buyer_data import units
from .writer_data import groups
from .summary import STAGES
from .inquire import BUYERS

HERE = Path(__file__).parent


def summary():
    turns = defaultdict(Counter)
    totals = defaultdict(Counter)
    scores = defaultdict(list)
    billing = defaultdict(Counter)
    old = [r['paid']['data'] for i,_,r in groups() if i<80]
    words = old[0]['x']
    activations = {}
    for i,(g,k,b),parts in units():
        _,true,links,slope = source(g,k)
        for phase,r in parts.items():
            c = billing[b+'/'+phase]
            c.update(cpu=r['cpu'],wall=r['wall'],cases=1)
            c['peak'] = max(c['peak'],r['peak'])
            c['maximum'] = max(c['maximum'],r['cpu'])
        tape = parts['paid']['data']
        x,y = tape['x'],tape['y']
        check(x[:10]==words[:10] and y[:10]==old[i%80]['y'][:10] and sorted(x)==sorted(words))
        billing[b+'/paid'].update(tape['bill'])
        u = turns[b+'/'+k]
        history = []
        for at,step in enumerate(tape['events'],10):
            j = step['index']
            check(at==step['at'] and step['prefix']==digest(canonical([x[:at],y[:at]])))
            check(x[at]==words[10+j] and step['limit']==32-at and j not in history)
            check(j==max((z for z in range(22) if z not in history),key=step['values'].__getitem__))
            history.append(j)
            a,c = x[at][0]//18,x[at][1]//18
            u.update(choices=1,contacts=int([a,c] in links or [c,a] in links) if k in ('Direct','Transit') else 0,
                     squared=(step['expected'][j]-y[at])**2,selected=step['values'][j])
        check(len(history)==6)
        u.update(noncoverage=int(history!=list(range(6))),different_set=int(sorted(history)!=list(range(6))))
        if b=='delayed':
            activations[i%80] = history
        else:
            u.update(different_first=int(history[0]!=activations[i%80][0]),
                     different_sequence=int(history!=activations[i%80]))
        if b=='blind':
            check(i==160 or fixed==history)
            fixed = history
        learned = parts['learn']['data']
        for h,n in STAGES:
            a = learned[h]
            check(a['prefix']==digest(canonical([x[:int(h)],y[:int(h)]])))
            result = parts['score']['data']
            rows = result['steps'][h].copy()
            models = a['models'].copy()
            for tag in ('live_first','live_tuned'):
                check(rows[tag]==rows[tag+'_restored'] and rows[tag]['fits']==rows[tag+'_sham']['fits'])
            if b=='delayed':
                c = parts['compare']['data']
                check(c['truth']==result['truth'] and c['steps'][h]['oracle']==rows['oracle'])
                rows.update(c['steps'][h])
                models.update(parts['local']['data'][h]['models'])
                models.update(parts[h]['data']['chosen']['models'])
            for tag,row in rows.items():
                key = '/'.join([b,k,tag,h,n])
                fitted = row['fits'][n]
                hits,error = fitted['score']
                scores[key].append(hits)
                target = totals[key]
                target.update(hits=hits,solved=int(hits>=116),absolute=error,
                              gain_error=abs(fitted['gain']-slope),cases=1)
                if tag!='oracle' and k in ('Direct','Transit'):
                    law,cap,pairs = models[tag]
                    ok = sum(e in links for e in pairs)*int(k==law)
                    target.update(links=ok,all_links=int(ok==4),exact=int(ok==4 and cap==true),
                                  capacities=sum(a==q for a,q in zip(cap,true)))
    old = json.loads((HERE/'writer_results.json').read_bytes())
    for key,row in old['scores'].items():
        if key.startswith('fresh/'):
            s = key.replace('fresh/','coverage/')
            scores[s] = row
            totals[s] = old['totals'][key]
    counts = Counter()
    for key,v in scores.items():
        b,k,t,h,n = key.split('/')
        check(len(v)==16)
        counts[k,n] += 1
        if n=='16' and b!='coverage':
            late = scores['/'.join((b,k,t,'16','32'))]
            first = [16 if a>=116 else 32 if c>=116 else 33 for a,c in zip(v,late,strict=True)]
            totals[key]['frozen_curve'] = dict(first=first.count(16),later=first.count(32),
                                              capped=sum(min(z,32) for z in first),censored=first.count(33))
    m = sum(n*(n-1)//2 for n in counts.values())
    return dict(scores=scores,totals=totals,turns=turns,bills=billing,
                bounds=dict(tests=m,groups=16,radius=sqrt(2*log(2*m/.05)/16)))


if __name__=='__main__':
    s = summary()
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(s)+b'\n')
    print(s['bounds'])
    for k in ('Direct','Transit'):
        for b in ('coverage',)+BUYERS:
            for tag in (('live_first','live_tuned','live_tuned_cut','profile','posterior','pooled','solo_tuned','within_tuned')
                        if b=='delayed' else ('live_first','live_tuned')):
                u = [s['totals']['/'.join([b,k,tag,h,n])] for h,n in STAGES]
                print(k,b,tag,[a['hits'] for a in u],[a['links'] for a in u[::2]],
                      [a['solved'] for a in u])
        for b in BUYERS:
            print(k,b,dict(s['turns'][b+'/'+k]))
