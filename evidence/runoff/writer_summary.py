"""Whole-group comparisons of proposed, selected and independently deployed graphs."""
from collections import Counter,defaultdict
from math import log,sqrt
from pathlib import Path
import sys
from lab.graph import check
from work.route import canonical,commit_once
from .host import source
from .local import decode
from .writer_data import groups
from .summary import STAGES


def summarize():
    totals = defaultdict(Counter)
    rows = defaultdict(list)
    survival = defaultdict(Counter)
    cost = defaultdict(Counter)
    for i,(g,k,p),parts in groups():
        cohort = 'fresh' if i<80 else 'earlier'
        _,cap,links,gain = source(g,k)
        paid = parts['paid']['data']
        x,y = paid['x'],paid['y']
        for part,trial in parts.items():
            if i>=80 and part not in ('score','export','replay'):
                continue
            c = cost[cohort+'/'+part]
            c.update(count=1,cpu=trial['cpu'],wall=trial['wall'])
            c['peak'] = max(c['peak'],trial['peak'])
            c['longest'] = max(c['longest'],trial['cpu'])
            if part in ('16','32'):
                c['over'] += trial['cpu']>3
            if part=='paid':
                c.update(paid['bill'])
        out = parts['export']['data']['choices']
        locks = {'score':out,'cold':parts['local']['data'],
                 'full':{h:parts[h]['data']['chosen'] for h in ('16','32')}}
        for h,choices in out.items():
            for tag,t in choices['records'].items():
                q = t['proposal']
                a = t['selection']
                options = [decode(u) for u in q['codes']]
                key = '/'.join((cohort,k,tag,h))
                c = survival[key]
                c.update(cases=1,proposed=len(options),unique=len(set(map(tuple,q['codes']))),
                         expansions=sum(step['tested'] for step in q['binding'])+q['timings'],
                         evaluated=a['tested'],disabled=int(a['selections']['tuned']<2))
                if k in ('Direct','Transit'):
                    def match(m):
                        return int(m[0]==k)*sum(pair in links for pair in m[2])
                    best = max(map(match,options))
                    first = match(options[0])
                    chosen = match(choices['models'][tag+'_tuned'])
                    c.update(first=first,available=best,chosen=chosen,first_exact=int(first==4),
                             covered=int(best==4),selected=int(chosen==4),
                             lost=int(best==4 and chosen<4),absent=int(best<4),
                             actual=int(any(v[1]==cap and match(v)==4 for v in options)),
                             polished=int(any(m[1]==cap and match(m)==4 for m in map(decode,a['after']))))
                if h=='16' and 'estimate' in q:
                    c.update(unseen=16,error=sum((u-v)**2 for u,v in zip(q['estimate'][16:],y[16:],strict=True)))
                if h=='32' and tag in ('drop8','repeat','solo'):
                    live = choices['records']['live']['proposal']
                    c.update(logit_changes=int(q['state']!=live['state']),
                             first_changes=int(q['codes'][0]!=live['codes'][0]),
                             deployed_changes=int(choices['sha']['live_tuned']!=choices['sha'][tag+'_tuned']))
            for which in ('first','tuned'):
                name = 'live_'+which
                row = parts['score']['data']['steps'][h]
                check(row[name]==row[name+'_restored'])
                check(row[name]['counts']==row[name+'_sham']['counts'] and
                      row[name]['fits']==row[name+'_sham']['fits'])
                if choices['models'][name][2]:
                    for op in ('cut','sham'):
                        check(row[name]['sha']!=row[name+'_'+op]['sha'])
        for part,chosen in locks.items():
            grade = parts[part]['data']
            for h,n in STAGES:
                for tag,r in grade['steps'][h].items():
                    if tag=='oracle' and part!='cold':
                        check(r==parts['cold']['data']['steps'][h][tag])
                        continue
                    key = '/'.join((cohort,k,tag,h,n))
                    fit = r['fits'][n]
                    hits,err = fit['score']
                    c = totals[key]
                    c.update(hits=hits,absolute=err,solved=int(hits>=116),cases=1,bytes=r['size'],
                             gain_error=abs(fit['gain']-gain))
                    rows[key].append(hits)
                    if k in ('Direct','Transit') and tag!='oracle':
                        law,capacity,pairs = chosen[h]['models'][tag]
                        correct = sum(t in links for t in pairs)
                        c.update(timing=int(law==k),links=correct,correct_link=correct*int(law==k),
                                 complete=int(law==k and correct==4),
                                 perfect=int(law==k and correct==4 and capacity==cap),
                                 same_capacity=sum(a==b for a,b in zip(cap,capacity)))
    tests = Counter()
    for key,a in rows.items():
        cohort,k,tag,h,n = key.split('/')
        check(len(a)==(16 if cohort=='fresh' else 8))
        tests[cohort,k,n] += 1
        if n=='16':
            b = rows['/'.join((cohort,k,tag,'16','32'))]
            reached = [16 if v>=116 else 32 if w>=116 else 33 for v,w in zip(a,b)]
            totals[key]['frozen_curve'] = dict(first=reached.count(16),later=reached.count(32),
                                              censored=reached.count(33),capped=sum(min(32,z) for z in reached))
    m = sum(z*(z-1)//2 for z in tests.values())
    # Includes all within-cohort pointwise hit contrasts, plus timing and link fractions.
    return dict(scores=rows,totals=totals,survival=survival,cost=cost,
                bounds=dict(tests=3*m,radii={k:sqrt(2*log(6*m/.05)/size) for k,size in [('fresh',16),('earlier',8)]}))


def display(s,cohort):
    tags = ['mass','library','single','joint','pooled','profile','posterior','oracle']
    for tag in ['normal','start','hundred','thousand','live','within','cross','solo','repeat','drop8']:
        tags.extend(tag+'_'+t for t in ('first','guard','best','tuned'))
    tags.extend('live_'+t+'_cut' for t in ('first','tuned'))
    for k in ('Direct','Transit'):
        print(cohort,k,'hits   timing    links    complete    all')
        for tag in tags:
            v = [s['totals'].get('/'.join((cohort,k,tag,h,n)),{}) for h,n in STAGES]
            print(tag,[a.get('hits') for a in v],*([a.get(q) for a in v[::2]] for q in
                                                  ['timing','links','complete','perfect']))


if __name__=='__main__':
    output = summarize()
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(output)+b'\n')
    print(output['bounds'])
    display(output,'fresh')
