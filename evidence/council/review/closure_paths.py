"""Check purchase locks, counts, controls and proposal identity against paid prefixes."""
from collections import Counter
import gzip
import json
import math
import random

import numpy as np

from council.review import pilot_source as s, pilot_orders as o, pilot_forecast as p
from council.review import synth_choice as c,smooth_choice as z,synth_ballots as b

check = s.check
METHODS = dict(two=('two',10000),one=('one',10000),few=('two',100),
               medium=('two',1000),scramble=('shuffled',10000),exposure=('blind',10000),
               zero=(None,0),variance=(None,0))
COLD = ('projected','map','point')


def read_weights(root):
    values = json.loads(gzip.decompress((root/'value_theta.json.gz').read_bytes()))
    check([row['h'] for row in values]==list(range(8)),'regressor order')
    return {g:{(v['kind'],v['n']):s.digest(np.array(v['coef'],dtype='float64').tobytes())
                 for v in row['models']} for g,row in zip(s.GROUPS,values,strict=True)}


def commitments(name,tape,seen,prior,weight):
    x,y = tape['x'],tape['y']
    rng = random.Random(382613)
    check(len(tape['log'])==30,'action count')
    for n,d in enumerate(tape['log'],2):
        w = d['work']
        check(d['before']==s.digest([x[:n],y[:n],x[n],w]),'action digest')
        words,u = w['words'],w['utility']
        check(len(words)==len(u)==6 and all(math.isfinite(v) for v in u),'menu')
        s.word_format(words,9)
        if name=='zero':
            check(u==[0]*6,'untrained value')
            i = rng.randrange(6)
        else:
            i = max(range(6),key=u.__getitem__)
        check(i==w['chosen'] and words[i]==x[n],'order selection')
        check(w['weights']==weight,'regression digest')
        if name=='exposure':
            check(w['prior'] is None and w['forecast'] is None and w['mode'] is None,'blind')
        else:
            probs = w['forecast']
            check(w['prior']==prior and 0<=w['mode']<=1 and len(probs)==6 and
                  all(len(r)==8 and all(0<=v<=1 for v in r) for r in probs),'forecast')
            if name=='variance':
                for q,r in zip(u,probs):
                    check(abs(q-math.fsum(v*(1-v) for v in r))<1e-12,'uncertainty')
        previous = s.digest([tape['g'],x[:n],None if name=='exposure' else y[:n]])
        check(seen.setdefault(previous,s.digest(w))==s.digest(w),'same observed prefix')


def reset_action(tape,other,receipt,times):
    item = {k:tape[k] for k in ('log','prices','sha','x','y')}
    check(receipt['sha']==tape['sha'] and receipt['source']==other['sha'] and
          receipt['replay']==s.digest(item),'purchase replay')
    times['action_replay'].append(receipt['fee'])
    times['sensitivity'].append(receipt['cost'])
    counts = Counter()
    for i,row in enumerate(receipt['controls'],2):
        check(set(row)=={'withheld','repeat','exchange'},'sensitivity coverage')
        for name,r in row.items():
            check(len(r['utility'])==6 and r['chosen']==max(range(6),key=r['utility'].__getitem__),
                  'perturbed choice')
            counts[name] += int(r['word']!=tape['x'][i])
    check(len(receipt['controls'])==30,'prefix count')
    return counts


def projections(t,fit,counts,errors):
    arms = fit['arms']
    check(set(arms)=={k+j for k in COLD for j in ('','-cold')},'control labels')
    for n,suffix in ((16,''),(32,'-cold')):
        work = arms['projected'+suffix]['work']
        check(work['queries']==n,'cold budget')
        p.chooser(t['x'][:n],s.flatten(t['y'][:n]),work,errors)
        p.totals(work,False)
        counts.update(queries_checked=n,cold_evaluations=sum(work['scores']),
                      cold_proxy=work['goal_frames'])


def chosen(name,block,scores,counts):
    # Direct uses the literal first maximum. Exact ties can include a single
    # ballot with the same tournament as three ballots with an appeal.
    if name=='direct':
        pool = block['banks']['live']
        u = pool['utility']
        idx = u.index(max(u))
        flag,v = b.graph(pool['proposals'][idx])
        wanted = pool['trace'][-1]['route']>0
        counts['utility_tie'] += int(u.count(u[idx])>1)
        if flag!=wanted:
            for value,code in zip(u,pool['proposals']):
                alt,w = b.graph(code)
                if value==u[idx] and alt==wanted and s.tournament(w)==s.tournament(v):
                    counts['same_duels_other_clock'] += 1
                    break
        return 'live',pool['proposals'][idx]
    return z.choose(name,block,scores,counts)


def selections(t,fit,control,identity,models,revision,times,counts,errors):
    labels = z.TAGS if revision else c.LABELS
    generator = z.generation if revision else b.verify
    names = z.BANKS if revision else b.NAMES
    check(set(fit['arms'])==set(labels) and set(fit['blocks'])=={'16','32'},'bank census')
    for n,suffix in ((16,''),(32,'-cold')):
        x,y = t['x'][:n],t['y'][:n]
        block = fit['blocks'][str(n)]
        check(s.digest([x,y])==block['prefix'],'model evidence')
        banks = block['banks']
        check(set(banks)==set(names if n==16 else ['fresh']),'proposals')
        for name,bank in banks.items():
            generator(name,bank if revision else models,models if revision else bank,x,y,counts,errors)
            times['generation'].append(bank['cost'])
        baseline = control['arms']['projected'+suffix]
        likelihood = c.objective(block,baseline,x,y,counts,errors)
        times['projection'].append(block['charge'])
        for name in labels[:-1] if n==16 else ('fresh',):
            m = fit['arms'][name+suffix]
            source,key = chosen(name,block,likelihood,counts)
            s.same(m['work'],dict(key=key,bank=source),'proposal lineage')
            s.same([m['appeal'],m['ranks']],b.graph(key),'selected graph')
            terms = [banks[source]['cost'],block['charge'],m['emission']]
            if name=='union':
                terms.append(baseline['cost'])
            c.accounting(m['cost'],terms)
            times['emission'].append(m['emission'])
        if n==16 and identity is not None:
            c.reset(identity['replay'],block,baseline,fit['arms'])
            times['reset'].append(identity['cost'])
            counts['resets'] += 1
