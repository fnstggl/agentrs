"""Locked refine_plan.md analysis. Require a complete graded and replayed panel.
Usage: python -B -m lab.refine_report /tmp/refine90 > refine_result.json
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

KINDS = ('nest', 'escape', 'keep', 'relabel', 'terminal')
BUYERS = ('old', 'blind', 'random', 'fixed', 'split_only')
BUDGETS = ('16', '32')
COLD = ('wide', 'timed', 'merge', 'rebuild')
LATE = ('batch32', 'refine32')
FIELDS = ('aliases', 'invalid', 'fallback_aliases', 'raw_refuted', 'refuted',
          'alternate_hits', 'split_next', 'split_final', 'split_both')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(r, e, p):
    g, s = r['graphs'], e['scores']
    require(len(r['data']) == 32 and len(r['events']) == 8, 'evidence budget')
    require([len(w) for w, _ in r['data']] == [6]*8 + [10]*8 + [12]*16 and
            all(len(y) == len(w)+1 for w, y in r['data']), 'commands/displays')
    require(g['live'] == g['rebuild'] == g['restored'] and
            s['live'] == s['rebuild'] == s['restored'], 'rebuild/restoration')
    require(set(s) == {'prefix','source','live','cut','restored','library',
                       *COLD,*LATE,*BUYERS,*(x+'_new' for x in BUYERS)}, 'arms')
    for a, by_budget in s.items():
        points = ('8',) if a == 'prefix' else ('32',) if a in LATE else BUDGETS
        require(set(by_budget) == set(points), 'missing score')
        for n, (quality, exact, misses) in by_budget.items():
            require(0 <= quality <= 1 and isinstance(exact, bool) and misses >= 0 and
                    (not exact or (quality == 1 and misses == 0)), 'score invariant')
    for a in ('random','split_only'):
        require(r['buyers'][a]['g'] == r['buyers'][a]['reconstructed'] and
                s[a] == s[a+'_new'], 'crossed reader')
    require(len(p['states']) == len(p['failed']) == len(p['consistent']) == 9 and
            p['states'][-1] == e['size'] == len(g['live']) and
            sum(p['failed']) == r['work']['active'].get('failed', 0), 'replay state')
    events = p['events']
    aliases = [i+1 for i,a in enumerate(r['events']) if a['aliases'] is not None]
    require(aliases == [a['step'] for a in events] and len(events) == p['aliases'],
            'missing alias')
    require(p['raw_refuted'] == sum(a.get('refuted',False) for a in r['events']) and
            p['invalid'] == sum(not a['valid'] for a in events) and
            p['fallback_aliases'] == sum(p['failed'][a['step']-1] for a in events),
            'fallback accounting')
    for field in ('refuted','split_next','split_final','split_both'):
        require(sum(a[field] for a in events) == p[field], 'witness totals')
    require(bool(p['refuted']) == bool(p['witness']) and
            (not p['witness'] or p['witness'] in events), 'witness identity')
    for a in events:
        i = a['step']
        require(not a['valid'] or p['consistent'][i-1], 'invalid prior')
        require(a['refuted'] == (a['valid'] and a['fresh'] and a['observed'] != a['control']),
                'refutation')
        for key, j in [('next',i),('final',8)]:
            require(a['split_'+key] == (a['refuted'] and p['consistent'][j] and
                    len(set(a[key+'_states'])) == 2), 'split')
        require(a['split_both'] == (a['split_next'] and a['split_final']), 'persistence')
    for n in BUDGETS:
        c = e['certificates'][n]
        require(1 <= c['lower'] <= e['needed'] and
                bool(c['witnesses']) == bool(s['live'][n][2]), 'contradiction')
    timed = r['work']['timed']
    require(timed['cpu_ns'] >= r['work']['active']['cpu_ns'], 'restart budget')
    a = timed['attempts'][timed['selected']]
    identity = hashlib.sha256(json.dumps(g['timed'],separators=(',',':')).encode()).hexdigest()
    require(identity == a['identity'] and a['loss'] == s['timed']['16'][2] ==
            min(b['loss'] for b in timed['attempts']), 'timed choice')


def load(folder):
    costs = defaultdict(Counter)
    rows, histories = [], []
    for h in range(8):
        def read(name, n):
            raw = (folder/f'{name}{h}.jsonl').read_text().splitlines()
            require(len(raw) == n, f'incomplete or extra rows in {name}{h}')
            return list(map(json.loads, raw))
        raw, grades, proofs = read('panel',42), read('grade',40), read('proof',40)
        require(raw[0]['history'] == raw[-1]['history'] == h, 'history')
        histories.append(raw[-1])
        for arm in ('live','blind'):
            bill = raw[0][arm]['bill']
            require(bill['practice_prefix'] == 128 and bill['practice_validation'] == 768,
                    'practice budget')
            costs[arm+'_practice'].update(bill)
        for j,(r,e,p) in enumerate(zip(raw[1:-1], grades, proofs, strict=True)):
            seed, kind = 22000000+100*h+j//5, KINDS[j%5]
            require(all((x['seed'],x['kind']) == (seed,kind) for x in (r,e,p)),
                    f'case alignment {h}:{j}')
            check(r,e,p)
            first = (r['data'][:8], r['data'][8][0], r['events'][0]['forecasts'])
            if kind == 'nest':
                twin = first
            if kind in ('escape','keep'):
                require(first == twin, 'different information before first response')
            for arm,bill in r['work'].items():
                if arm == 'timed':
                    tries = bill['attempts']
                    costs[arm].update(cpu_ns=bill['cpu_ns'],starts=len(tries),
                                      rejected=len(tries)-1)
                    for a in tries:
                        costs['timed_attempts'].update(a['stats'])
                elif arm == 'library':
                    costs[arm].update({k:v for k,v in bill.items() if k!='recipe'})
                else:
                    costs[arm].update(bill)
            for name, buyer in r['buyers'].items():
                costs['buyer_'+name].update(buyer['bill'])
            costs['audit'].update(grading_parent_ns=e['cpu_ns'], replay_ns=p['cpu_ns'])
            e.update(history=h, proof=p, row=r)
            rows.append(e)
    return rows, dict(bill=costs,histories=histories,
                      study_cpu_ns=sum(x['cpu_ns'] for x in histories),
                      peak_process_KiB=max(x['peak_kib'] for x in histories))


def sampler(keys):
    # Pair within recipient, sum within cluster, normalize by the number of
    # recipients sampled. Depth strata can have unequal counts per history.
    ids = {}
    index = np.array([ids.setdefault(k,len(ids)) for k in keys])
    k = len(ids)
    choice = np.random.default_rng(152).integers(k,size=(20000,k))
    weights = np.bincount(index)[choice].sum(1)
    def interval(d):
        totals = np.bincount(index,weights=d)
        return np.quantile(totals[choice].sum(1)/weights,[.025,.975]).tolist()
    return interval


def mechanism(rows):
    totals = Counter()
    for e in rows:
        p = e['proof']
        totals.update({k:p[k] for k in FIELDS})
        for k in FIELDS:
            totals[k+'_cases'] += int(p[k]>0)
        totals.update(search_failures=sum(p['failed']), any_failure=int(any(p['failed'])),
                      final_failure=int(p['failed'][-1]),
                      invalid_raw_refutations=p['raw_refuted']-p['refuted'],
                      split_both_exact16=int(p['split_both']>0 and e['scores']['live']['16'][1]),
                      split_both_exact32=int(p['split_both']>0 and e['scores']['live']['32'][1]),
                      forecast_disagreement=sum(len(set(map(tuple,a['forecasts'])))>1
                                                for a in e['row']['events']),
                      edited=int(bool(e['row']['edge'])), tokens=len(e['row']['tokens']),
                      active_cpu_ns=e['row']['work']['active']['cpu_ns'],
                      timed_cpu_ns=e['row']['work']['timed']['cpu_ns'])
    return totals


def summarize(rows):
    history = [e['history'] for e in rows]
    shapes = [e['shape'] for e in rows]
    require(set(history)==set(range(8)), 'empty history in stratum')
    hist, geo = sampler(history), sampler(shapes)
    scores, values, contrasts = {}, {}, {}
    for a, points in rows[0]['scores'].items():
        scores[a] = {}
        for n in points:
            triples = [e['scores'][a][n] for e in rows]
            q, x, m = np.asarray(triples,dtype=float).T
            values[a,n] = q,x
            scores[a][n] = dict(quality=float(q.mean()), exact=int(x.sum()),
                                fit=int((m==0).sum()),fit_wrong=int(((m==0)&(x==0)).sum()),
                                contradicted=int((m>0).sum()),misses=int(m.sum()))
    def effect(d):
        return dict(mean=float(d.mean()),history95=hist(d),shape95=geo(d),
                    better_tied_worse=[int(t.sum()) for t in (d>0,d==0,d<0)])
    def compare(a,n,b,k):
        return {name:effect(x-y) for name,x,y in
                zip(('quality','exact'),values[a,n],values[b,k],strict=True)}
    for a,n in values:
        if n!='8' and a not in ('live','restored'):
            contrasts[a+'@'+n] = compare('live',n,a,n)
    crossed, certificates = {}, {}
    for n in BUDGETS:
        for a,b in [('old_new','old'),('wide','old'),('cut','library'),
                    ('blind_new','blind'),('fixed_new','fixed')]:
            crossed[a+'_minus_'+b+'@'+n] = compare(a,n,b,n)
        certs = [e['certificates'][n] for e in rows]
        certificates[n] = dict(lower=Counter(c['lower'] for c in certs),
                proved_minimum=sum(c['lower']==e['needed'] for c,e in zip(certs,rows)),
                proved_too_small=sum(c['lower']>e['size'] for c,e in zip(certs,rows)),
                witnessed_states=sum(len(c['witnesses']) for c in certs),
                distinct_prefixes=sum(c['prefixes'] for c in certs),
                incompatible_pairs=sum(c['pairs'] for c in certs))
    crossed['gain8to16'] = compare('live','16','prefix','8')
    crossed['gain16to32'] = compare('live','32','live','16')
    return dict(n=len(rows),shapes=len(set(shapes)),by_history=Counter(history),
                needed=Counter(e['needed'] for e in rows),size=Counter(e['size'] for e in rows),
                certificates=certificates,audit=mechanism(rows),scores=scores,
                live_minus=contrasts,crossed=crossed)


def verdict(groups):
    def lower(k,a,n,metric='quality'):
        return groups[k]['live_minus'][a+'@'+n][metric]['history95'][0]
    harm = {k:[-lower(k,'source',n) for n in BUDGETS] for k in ('keep','relabel')}
    safe = max(harm['keep']+harm['relabel']) < .02
    recovery = {a:[lower('depth2',a,n,'exact') for n in BUDGETS]
                for a in ('old','old_new','split_only')}
    result = {}
    for k in ('escape','nest','terminal'):
        lows = {a:[lower(k,a,n) for n in BUDGETS] for a in (*COLD,'library','cut')}
        late = {a:lower(k,a,'32') for a in LATE}
        remainder = [groups[k]['crossed']['cut_minus_library@'+n]['quality']['mean']
                     for n in BUDGETS]
        edge = min(lows['cut'])>0 and max(remainder)<=0
        ok = safe and edge and min(late.values())>0 and min(map(min,lows.values()))>0
        result[k] = dict(lower=lows,full32_lower=late,cut_minus_library=remainder,
                         cut_and_restore=edge,passes=ok)
    return dict(depth2_exact_lower=recovery, beats_old=min(recovery['old'])>0,
                beats_split_only=min(recovery['split_only'])>0,
                harm_upper=harm,harm_ok=safe,restored=True,structural=result,
                passes=all(x['passes'] for x in result.values()))


def report(folder):
    rows, work = load(folder)
    nest = [e for e in rows if e['kind']=='nest']
    groups = {k:summarize([e for e in rows if e['kind']==k]) for k in KINDS}
    for d in (1,2):
        groups['depth'+str(d)] = summarize([e for e in nest if (e['needed']>=7)==(d==2)])
    cases = [[e['seed'],e['kind'],*(e['proof'][f] for f in FIELDS),
              sum(e['proof']['failed']),int(e['proof']['failed'][-1])] for e in rows]
    return dict(gate=verdict(groups),groups=groups,work=work,
                mechanisms=dict(total=mechanism(rows),
                      columns=['seed','kind',*FIELDS,'search_failures','final_failure'],cases=cases),
                budgets=dict(words=[8,16,32],commands=[48,128,320],displays=[56,144,352],
                             cost_per_slot=.001,active_additional_slots=8),
                note=('Budget order 16,32. Exact is all-word agreement, quality is terminal accuracy '
                      'at length 14. Contrasts are paired proportions. History95 primary, shape95 '
                      'sensitivity. CPU excludes child processes. Component bills overlap study total. '
                      'Full witness traces are in the proof files.'))


if __name__ == '__main__':
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True,separators=(',',':'),allow_nan=False))
