"""Audit exact proposal construction, paid likelihoods and selected ballots."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys
from council.review import pilot_source as s, pilot_orders as purchase, pilot_forecast as p
if __package__:
    from . import synth_ballots as b
else:
    import synth_ballots as b

check = s.check
LABELS = (*b.NAMES,'union','direct','evidence','cut','clock','sham','restore','fresh-cold')


def check_bill(bill,base,keys,n):
    check(len(bill)==19 and all(type(v) is int and v>=0 for v in bill),'objective work')
    modes = Counter(1 if len(k)==25 else 2+int(k.startswith('+')) for k in keys)
    paid = [sum(base[part][j] for part in ('initial','draws','proposals','local'))+
            int(j==0)+2*modes[j] for j in range(4)]
    check(bill[0]==n*sum(paid) and bill[1]==(384+len(keys))*320*24,'objective exposures')
    check(bill[3:]==paid+base['proposals']+base['accepted']+base['local'],'objective conventions')
    check(1<=bill[2]<=min(sum(paid),(4*n+1)**2),'cache upper bound')


def objective(section,ref,x,y,counts,errors):
    first = b.code((ref['appeal'],ref['ranks']))
    base = ref['work']
    check(first==section['baseline'],'prior solver binding')
    keys = {v for row in section['banks'].values() for v in row['proposals']}|{first}
    scoring = section['objective']
    values = scoring['values']
    check(set(values)==keys,'score union')
    check(abs(values[first][0]-base['distance'])<1e-12,'prior loss')
    scores = {}
    cells = set()
    for key,(risk,logmass) in values.items():
        check(0<=risk<=1,'projected distance')
        stats = p.counts(x,s.flatten(y),b.graph(key))
        cells.add(stats)
        scores[key] = sum(p.masses(stats))
        p.small(errors,'log_likelihood',logmass,p.likelihood(stats))
    report = scoring['bill']
    check_bill(report,base,keys,len(x))
    check(len(cells)<=report[2],'minimum cells')
    counts.update(scored=len(keys),trace_replays=report[0],proxy_decisions=report[1],cache_cells=report[2])
    return scores


def choice(name,section,scores,counts):
    source = name if name in b.NAMES else 'live'
    pool = section['banks'][source]
    keys = pool['proposals']
    values = section['objective']['values']
    if name=='direct':
        highest = max(pool['utility'])
        tied = [t for t,v in zip(keys,pool['utility'],strict=True) if v==highest]
        candidate = tied[0]
        counts['direct_ties'] += int(len(tied)>1)
        wanted = pool['trace'][-1]['route']>0
        appeal,v = b.graph(candidate)
        if appeal!=wanted:
            for other in tied[1:]:
                alt,w = b.graph(other)
                check(alt!=wanted or s.tournament(w)!=s.tournament(v),'temporal tie')
    elif name=='evidence':
        top = max(scores[k] for k in keys)
        tied = [k for k in keys if scores[k]==top]
        counts['likelihood_ties'] += int(len(tied)>1)
        candidate = tied[0]
    else:
        candidate = min(keys,key=lambda k:values[k][0])
        if name=='union':
            rival = section['baseline']
            correction = values[rival][0]-values[candidate][0]
            counts['union_numerical_ties'] += int(0<correction<=1e-12)
            if correction<=1e-12:
                candidate = rival
                counts['union_rival'] += 1
            else:
                counts['union_live'] += 1
    return source,candidate


def accounting(path,components):
    for k in ('cpu','wall'):
        check(abs(path[k]-math.fsum(row[k] for row in components))<1e-12,'path charges')
    check(path['kib']==max(t['kib'] for t in components),'path memory')


def reset(row,m,ref,proofs):
    live = m['banks']['live']
    bank = {k:v for k,v in live.items() if k!='cost'}
    subset = {k:m['objective']['values'][k] for k in bank['proposals']}
    check(row['bank']==s.digest(bank) and row['values']==s.digest(subset)
          and row['raw']==s.digest(proofs['live']['raw'].encode()),'reset receipt')
    check_bill(row['bill'],ref['work'],list(subset),16)
    check(row['bill'][2]<=m['objective']['bill'][2],'replay cache')


def staged(models,tape,fit,match,identity,counts,errors,times):
    check(tape['sha']==fit['sha']==match['sha']==identity['sha'],'frozen data')
    purchase.verify(tape)
    arms = fit['arms']
    check(set(arms)==set(LABELS) and set(fit['blocks'])=={'16','32'},'method set')
    for cap in (16,32):
        section = fit['blocks'][str(cap)]
        early = cap==16
        names = b.NAMES if early else ('fresh',)
        x,y = tape['x'][:cap],tape['y'][:cap]
        check(section['prefix']==s.digest([x,y]),'ordered prefix')
        check(set(section['banks'])==set(names),'generator set')
        for name in names:
            item = section['banks'][name]
            b.verify(name,models,item,x,y,counts,errors)
            times['generation'].append(item['cost'])
        ref = match['arms']['projected' if early else 'projected-cold']
        scores = objective(section,ref,x,y,counts,errors)
        times['objective'].append(section['charge'])
        for name in LABELS[:-1] if early else ('fresh',):
            tag = name if early else 'fresh-cold'
            arm = arms[tag]
            source,key = choice(name,section,scores,counts)
            s.same([arm['appeal'],arm['ranks']],b.graph(key),'declared choice '+tag)
            s.same(arm['work'],dict(bank=source,key=key),'choice provenance')
            terms = [section['banks'][source]['cost'],section['charge'],arm['emission']]
            if name=='union':
                terms.append(ref['cost'])
            accounting(arm['cost'],terms)
            times['emission'].append(arm['emission'])
            times[tag].append(arm['cost'])
        if early:
            reset(identity['replay'],section,ref,arms)
            times['replay'].append(identity['cost'])
    check(arms['restore']['raw']==arms['live']['raw'],'restore bytes')


def run(root,tags):
    b.torch.set_num_threads(1)
    models = b.learned(root)
    results = {}
    for tag in tags:
        tapes,fit,match,identity = (s.read(root,name+'-'+tag)
                             for name in ('tapes','ballots','fit','identity'))
        times = defaultdict(list)
        counts,errors = Counter(),Counter()
        for g,k in s.KEYS:
            staged(models[g],tapes[g,k],fit[g,k],match[g,k],identity[g,k],counts,errors,times)
        costs = {k:purchase.timing(v) for k,v in times.items()}
        for stem in ('ballots','identity'):
            records = json.loads((root/(stem+'-'+tag+'-setup.json')).read_bytes())
            costs[stem+'_setup'] = purchase.timing(records)
        actual = ('generation','emission','objective','replay','ballots_setup','identity_setup')
        results[tag] = dict(counts=counts,errors=errors,costs=costs,
                    measured_cpu=math.fsum(costs[t]['cpu'] for t in actual),
                    fit=s.digest(list(fit.values())),restart=s.digest(list(identity.values())))
    return results


if __name__=='__main__':
    print(s.canonical(run(Path('council'),sys.argv[1:] or purchase.BUYERS)).decode())
