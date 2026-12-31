"""D01 replay of new paid schedules, ballot controls and candidate localization."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys

from council.review import challenge_check as ch, pilot_check as controls
from council.review import smooth_replay as revision,synth_grade as grader,synth_local as slots
if __package__:
    from . import closure_paths as source
else:
    import closure_paths as source

s,o,check = source.s,source.o,source.check
BASIC = ('tapes','fit','grade','smoothfit','smoothgrade')
EXTRA = ('base','checks','strong','competition','ballots','evaluated','identity',
         'smoothrepeat','audit','smoothaudit')


def deployed(tape,truth,held,pair,meters,counts,errors,peak,programs,parameters):
    fit,grades = pair
    check(set(fit['arms'])==set(grades['arms']),'missing grade')
    outcomes,keyed = {},{}
    for name,m in fit['arms'].items():
        evaluated = grades['arms'][name]
        q,err,c,g = grader.unit(tape,truth,held,m,evaluated,name)
        errors |= Counter(err)
        peak |= Counter(c)
        outcomes[name],keyed[name] = q,g
        programs.add(m['raw'])
        meters['grade'].extend(info['cost'] for info in evaluated.values())
        meters['fits'].append(m['cost'])
        counts.update(graphs=1,scores=len(q),paid_bits=sum(8*int(cap) for cap in q),
                      held_bits=len(q)*3072,invalid=sum(row['ineligible'] for row in q.values()))
        n = 32 if name.endswith('-cold') else 16
        if name!='oracle':
            prefix = s.digest([tape['x'][:n],tape['y'][:n]])
            check(parameters.setdefault((name,prefix),m['raw'])==m['raw'],'identical calls')
    if 'live' in outcomes:
        for edit in ('clock','cut','sham','restore'):
            changed = s.differences(keyed['live'],keyed[edit])[1]
            counts[edit+'_changes'] += int(changed)
            if edit in ('restore','sham'):
                check(not changed and outcomes['live']==outcomes[edit],'semantic control')
        check(fit['arms']['live']['raw']==fit['arms']['restore']['raw'],'restore bytes')
    return outcomes


def alternate(t,anchor,match,meters,counts,errors):
    check(set(match['arms'])==set(ch.NAMES),'challengers')
    for n,end in ((16,''),(32,'-cold')):
        item = match['arms']['challenge'+end]
        base = anchor['arms']['projected'+end]
        charges = ch.validate_meter(item['work'],base,n)
        counts['challenge_scores'] += charges['scored']
        errors |= Counter(ch.fitted(t['x'][:n],t['y'][:n],item))
        if item['work']['winner']==0:
            check(item['raw']==base['raw'],'enhanced projection fallback')
        meters['enhanced'].append(item['cost'])


def group(rows):
    output = {}
    for k in s.CASES:
        units = [rows[g,k] for g in s.GROUPS]
        arm = {}
        for name,values in units[0].items():
            arm[name] = {}
            for n in values:
                observed = [m[name][n] for m in units]
                margin = [m['live'][n]['q']-m[name][n]['q'] for m in units]
                arm[name][n] = [math.fsum(v['q'] for v in observed)/8,
                    sum(v['wrong'] for v in observed),sum(v['mode'] for v in observed),
                    sum(v['equivalent'] for v in observed),sum(v['q']>=.97 for v in observed),
                    sum(z>0 for z in margin),sum(z<0 for z in margin),sum(z<-.02 for z in margin)]
        output[k] = arm
    return output


def localize(q,rows,k,truth,frame,held,counts,errors,times):
    for stem,tag,prefix,arm in [('smoothfit','smoothaudit','','live'),('ballots','audit','old-','old-live')]:
        slot = rows[tag]
        decision = revision.local(rows['tapes'],rows[stem],slot,held,truth,frame,errors,counts)
        times['localization'].append(slot['cost'])
        for n,v in decision.items():
            check(q[arm][n]['q']==v['selected'],'deployed slot')
            check(v['q']>=v['selected'],'finite bank maximum')
        k[prefix+'best'] = decision


def localization_summary(units):
    return {k:{name:{n:math.fsum(units[g,k][name][n]['q'] for g in s.GROUPS)/8
            for n in ('16','32')} for name in ('old-best','best')} for k in s.CASES}


def schedule(root,name,held,new,old,weights):
    primary = name=='two'
    tables = {stem:s.read(root,stem+'-'+name) for stem in BASIC+(EXTRA if primary else ())}
    if primary:
        tables['actioncheck'] = s.read(root,'actioncheck')
    skeletons = slots.templates(root,name) if primary else {}
    counters,issues,maximum = Counter(),Counter(),Counter()
    times = defaultdict(list)
    programs,policy,identities = set(),{},defaultdict(dict)
    scores,local = {},{}
    effects = Counter()
    setups = ['tapes','smoothfit']+(['identity','smoothrepeat','ballots','actioncheck'] if primary else [])
    for stem in setups:
        fn = 'actioncheck' if stem=='actioncheck' else stem+'-'+name
        times[stem+'_setup'] = json.loads((root/(fn+'-setup.json')).read_bytes())
    for key in s.KEYS:
        g,k = key
        row = {stage:items[key] for stage,items in tables.items()}
        tape,fit = row['tapes'],row['fit']
        check(all(item['sha']==tape['sha'] for item in row.values()),'shared paid history')
        o.verify(tape)
        source.commitments(name,tape,policy,new[g]['exceptions'][0],weights[g].get(source.METHODS[name]))
        times['purchase'].append(tape['cost'])
        source.projections(tape,fit,counters,issues)
        truth = s.world(*key)[:2]
        kits = [('fit','grade',''),('smoothfit','smoothgrade','')]
        source.selections(tape,row['smoothfit'],fit,row.get('smoothrepeat'),new[g],True,
                          times,counters,issues)
        if primary:
            o.baseline(tape,row['base']['arms'])
            times['ordinary'].extend(m['cost'] for m in row['base']['arms'].values())
            alternate(tape,fit,row['strong'],times,counters,issues)
            companion = tables['tapes'][s.GROUPS[(s.GROUPS.index(g)+1)%8],k]
            effects.update(source.reset_action(tape,companion,row['actioncheck'],times))
            source.selections(tape,row['ballots'],fit,row['identity'],old[g],False,
                              times,counters,issues)
            kits.extend([('base','checks','base-'),('strong','competition',''),
                         ('ballots','evaluated','old-')])
        q = {}
        for stage,grading,prefix in kits:
            outcome = deployed(tape,truth,held[key],(row[stage],row[grading]),
                          times,counters,issues,maximum,programs,identities[stage])
            check(not set(q).intersection(prefix+label for label in outcome),'unique deployed labels')
            q.update({prefix+label:summary for label,summary in outcome.items()})
        scores[key] = q
        if primary:
            local[key] = {}
            localize(q,row,local[key],truth,skeletons,held[key],counters,issues,times)
    pooled = controls.pooled({k:v['arms'] for k,v in tables['fit'].items()})
    counters.update(actions=40*32*11,words=40*32,observed_bits=40*32*8,
                    distinct_decisions=len(policy),distinct_graphs=len(programs))
    return dict(archives={k:s.digest(list(v.values())) for k,v in tables.items()},
                work=counters,errors=issues,limits=maximum,pooled=pooled,
                meters={k:o.timing(v) for k,v in times.items()},
                details=s.digest(list(scores.values())),outcomes=group(scores),
                localization=localization_summary(local) if primary else {},
                perturbed=dict(effects))


def report(root,names):
    source.b.torch.set_num_threads(1)
    held,ledger = o.held(root)
    new,old,weight = source.z.models(root),source.b.learned(root),source.read_weights(root)
    return dict(goals=ledger['archive'],schedules={
        t:schedule(root,t,held,new,old,weight) for t in names})


if __name__=='__main__':
    print(s.canonical(report(Path('council'),sys.argv[1:] or source.METHODS)).decode())
