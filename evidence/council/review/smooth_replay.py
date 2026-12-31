"""Check first revision deployments, cuts, all Live slots and paired differences."""
from collections import Counter
import math
from pathlib import Path
import sys

from council.review import pilot_source as s, pilot_orders as o, pilot_forecast as p
from council.review import synth_local as slots, synth_grade as grader

check = s.check


def estimate(allow,v,tape,x,p):
    a = s.signals(tape['x'],allow,v)
    z = s.signals(x,allow,v)
    y = s.flatten(tape['y'])
    q = []
    for n in (128,256):
        h = s.calibration(a[:n],y[:n])
        q.append(s.quality(h,z,p)['q'])
    return z,q


def local(tape,fit,report,held,truth,skeletons,errors,counters):
    sec = fit['blocks']['16']
    proposals = sec['banks']['live']['proposals']
    index = proposals.index(fit['arms']['live']['work']['key'])
    check(index==report['selected'],'slot selection')
    check(report['truth_cycles']==slots.cycles(truth[1]),'source cycles')
    x = held['x']
    true = s.signals(x,*truth)
    prices = s.flatten(held['p'])
    quality = []
    for encoded,expected in zip(proposals,report['slots'],strict=True):
        allow = encoded.startswith('+')
        v = s.ranks([[0]+[ord(t)-97 for t in encoded[i:i+24]] for i in range(1,len(encoded),24)])
        raw = slots.specialize(skeletons,allow,v)
        check(expected['raw']==s.digest(raw.encode()),'slot digest')
        check(s.differences(truth,(allow,v))[0]==expected['wrong'] and
            expected['mode'] is (allow==truth[0]) and slots.cycles(v)==expected['cycles'],'slot relation')
        z,q = estimate(allow,v,tape,x,prices)
        check(sum(u!=w for u,w in zip(z,true))==expected['miss'],'held discrepancies')
        for actual,target in zip(q,expected['q'],strict=True):
            p.small(errors,'slot_q',target,float(actual))
        p.small(errors,'likelihood',sec['objective']['values'][encoded][1],
            p.likelihood(p.counts(tape['x'][:16],s.flatten(tape['y'][:16]),(allow,v))))
        quality.append(q)
        counters['slots'] += 1
    check(report['slots'][index]['raw']==s.digest(fit['arms']['live']['raw'].encode()),'deployed bytes')
    return {name:dict(q=float(max(t[i] for t in quality)),
         ties=sum(t[i]==max(v[i] for v in quality) for t in quality),
         selected=float(quality[index][i])) for i,name in enumerate(('16','32'))}


def deployment(tape,fit,judged,held,truth,stats,errors,maximum,charges,seen):
    check(set(fit['arms'])==set(judged['arms']) and len(fit['arms'])==14,'intervention set')
    deployed,actual = {},{}
    for name,m in fit['arms'].items():
        data = judged['arms'][name]
        q,d,b,g = grader.unit(tape,truth,held,m,data,name)
        errors |= Counter(d)
        maximum |= Counter(b)
        deployed[name],actual[name] = q,g
        seen.add(m['raw'])
        charges.extend(a['cost'] for a in data.values())
        stats.update(programs=1,grades=len(data),paid_bits=sum(int(k)*8 for k in data),
                     fresh_bits=3072*len(data))
    for k in ('cut','clock','restore','sham'):
        different = s.differences(actual['live'],actual[k])[1]
        stats[k+'_different'] += int(different)
        if k in ('restore','sham'):
            check(not different and deployed['live']==deployed[k],'equivalent treatment')
    check(fit['arms']['live']['raw']==fit['arms']['restore']['raw'],'byte restoration')
    return deployed


def mean(xs):
    x = list(xs)
    return math.fsum(x)/len(x)


def summary(rows):
    levels = {}
    for k in s.CASES:
        block = [rows[g,k] for g in s.GROUPS]
        levels[k] = {}
        for cap in ('16','32'):
            lines = [r[cap] for r in block]
            d = {key:mean(r[key] for r in lines) for key in lines[0]}
            for rival in ('earlier','exceptions','smooth','fresh','conventional','earlier_fresh'):
                d['wins_'+rival] = sum(t['live']>t[rival]+1e-12 for t in lines)
                d['losses_'+rival] = sum(t['live']+1e-12<t[rival] for t in lines)
                d['harm_'+rival] = sum(t['live']+.02<t[rival] for t in lines)
            for rival in ('fresh','conventional','earlier_fresh'):
                d['best_loses_'+rival] = sum(t['best']+1e-12<t[rival] for t in lines)
            levels[k][cap] = d
    return levels


def audit(root,buyer,goals):
    stem = ('tapes','smoothfit','smoothgrade','smoothaudit','ballots','evaluated','grade')
    rows = [s.read(root,t+'-'+buyer) for t in stem]
    counters,errors,maximum = Counter(),Counter(),Counter()
    programs,groups,charges,seen = {},{},[],set()
    skeletons = slots.templates(root,buyer)
    for key in s.KEYS:
        tape,fit,judged,examiner,prior,old,cold = [r[key] for r in rows]
        check(all(r[key]['sha']==tape['sha'] for r in rows),'shared history')
        o.verify(tape)
        truth = s.world(*key)[:2]
        forecasts = local(tape,fit,examiner,goals[key],truth,skeletons,errors,counters)
        scores = deployment(tape,fit,judged,goals[key],truth,counters,errors,maximum,charges,seen)
        programs[key] = scores
        original = prior['arms']['live']
        old_wrong = s.differences((original['appeal'],s.ranks(original['ranks'])),truth)[0]
        check(s.digest(original['raw'].encode())==old['arms']['live']['16']['artifact'],'original graph')
        groups[key] = {}
        for n in ('16','32'):
            suffix = '' if n=='16' else '-cold'
            live = scores['live'][n]
            check(live['q']==forecasts[n]['selected'],'same release score')
            slots_now = examiner['slots']
            groups[key][n] = dict(live=live['q'],best=forecasts[n]['q'],
                earlier=old['arms']['live'][n]['q'],earlier_duels=old_wrong,
                exceptions=scores['exceptions'][n]['q'],smooth=scores['smooth'][n]['q'],
                fresh=scores['fresh'+suffix][n]['q'],earlier_fresh=old['arms']['fresh'+suffix][n]['q'],
                conventional=cold['arms']['projected'+suffix][n]['q'],duels=live['wrong'],
                exceptions_duels=scores['exceptions'][n]['wrong'],smooth_duels=scores['smooth'][n]['wrong'],
                best_duels=min(t['wrong'] for t in slots_now),max_cycles=max(t['cycles'] for t in slots_now),
                actual_cycles=examiner['truth_cycles'])
    counters['distinct'] = len(seen)
    return dict(sha=[s.digest(list(t.values())) for t in rows],checked=s.digest(list(programs.values())),
                costs=o.timing(charges),localization=o.timing(t['cost'] for t in rows[3].values()),
                units=s.digest(list(groups.values())),errors=errors,maximum=maximum,counts=counters,
                contrasts=summary(groups),arms=grader.grouped(programs))


if __name__=='__main__':
    base = Path('council')
    held,_ = o.held(base)
    print(s.canonical({b:audit(base,b,held) for b in (sys.argv[1:] or o.BUYERS)}).decode())
