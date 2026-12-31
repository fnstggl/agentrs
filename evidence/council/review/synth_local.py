"""Independent retrospective replay of every distinct Live candidate per tape."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from council.review import pilot_source as s, pilot_orders as o, pilot_forecast as p
if __package__:
    from . import synth_grade as g
else:
    import synth_grade as g

check = s.check


def cycles(v):
    # Every acyclic triple has exactly one top element beating the other two.
    return math.comb(24,3)-sum(math.comb(row.bit_count()-1,2) for row in s.tournament(v)[1:])


def templates(root,buyer):
    source = s.read(root,'base-'+buyer)
    table = {}
    for k in ('Keep','Leader','Appeal'):
        row = source[s.GROUPS[0],k]['arms']['oracle']
        flag,ranks = s.world(s.GROUPS[0],k)[:2]
        g.topology(row['raw'],flag,ranks,'intact')
        table[flag,len(ranks)] = row['raw']
    return table


def specialize(table,flag,ranks):
    # The intact dataflow depends only on ballot count and appeal. Bind the
    # numerical priorities directly into previously decoded pilot skeletons.
    template = json.loads(table[flag,len(ranks)])
    nodes = template['nodes']
    for item in nodes:
        if item[0]=='gather' and len(item[2])==26:
            slot = item[2][-1]
            if nodes[item[1]][0]=='input':
                item[2][:-1] = ranks[slot]
            else:
                item[2][:-1] = [24-u for u in ranks[(slot-8)%3]]
    raw = s.canonical(template).decode()
    g.topology(raw,flag,ranks,'intact')
    return raw


def local(root,buyer,held):
    templates_by_form = templates(root,buyer)
    tapes,slots,frozen,graded,baseline = [s.read(root,a+'-'+buyer) for a in
                              ('tapes','audit','ballots','evaluated','grade')]
    counts,errors = Counter(),Counter()
    by_case = {k:{n:[] for n in ('16','32')} for k in s.CASES}
    for key,t in tapes.items():
        k = key[1]
        o.verify(t)
        parts = slots[key],frozen[key],graded[key],baseline[key]
        check(all(v['sha']==t['sha'] for v in parts),'history binding')
        audit,decisions,current,prior = parts
        primary = decisions['blocks']['16']
        proposals = primary['banks']['live']['proposals']
        site = s.world(*key)[:2]
        check(cycles(site[1])==audit['truth_cycles'],'cyclic triples in source')
        idx = proposals.index(decisions['arms']['live']['work']['key'])
        check(idx==audit['selected'],'selection')
        check(audit['slots'][idx]['raw']==current['arms']['live']['16']['artifact'],'deployed hash')
        goals = held[key]['x']
        signals = s.signals(goals,*site)
        prices = s.flatten(held[key]['p'])
        all_values = []
        answers = s.flatten(t['y'])
        for encoded,slot in zip(proposals,audit['slots'],strict=True):
            flag = encoded.startswith('+')
            ranks = s.ranks([[0]+[ord(a)-97 for a in encoded[i:i+24]] for i in range(1,len(encoded),24)])
            raw = specialize(templates_by_form,flag,ranks)
            check(slot['raw']==s.digest(raw.encode()),'slot bytes')
            check(slot['wrong']==s.differences(site,(flag,ranks))[0] and
                slot['mode'] is (site[0]==flag) and cycles(ranks)==slot['cycles'],'slot relation')
            paid = s.signals(t['x'],flag,ranks)
            unseen = s.signals(goals,flag,ranks)
            check(slot['miss']==sum(a!=b for a,b in zip(unseen,signals)),'goal responses')
            qs = []
            for stop,observed in zip((128,256),slot['q'],strict=True):
                head = s.calibration(paid[:stop],answers[:stop])
                truth = s.quality(head,unseen,prices)['q']
                p.small(errors,'q',observed,float(truth))
                qs.append(truth)
            all_values.append(qs)
            p.small(errors,'log_likelihood',primary['objective']['values'][encoded][1],
                    p.likelihood(p.counts(t['x'][:16],answers[:128],(flag,ranks))))
            counts['programs'] += 1
            counts['cyclic'] += int(slot['cycles']>0)
            counts['clock_match'] += int(slot['mode'])
        for i,n in enumerate(('16','32')):
            z = [q[i] for q in all_values]
            chosen,best = z[idx],max(z)
            p.small(errors,'old_q',current['arms']['live'][n]['q'],float(chosen))
            cold = '-cold' if i else ''
            fresh = current['arms']['fresh'+cold][n]['q']
            rival = prior['arms']['projected'+cold][n]['q']
            by_case[k][n].append(dict(q=float(chosen),best=float(best),fresh=fresh,rival=rival,
                ties=z.count(best),improved=int(chosen<best),lost_fresh=int(float(best)+1e-12<fresh),
                lost_rival=int(float(best)+1e-12<rival)))
    stats = {}
    for k,a in by_case.items():
        stats[k] = {}
        for n,records in a.items():
            stats[k][n] = {j:math.fsum(r[j] for r in records)/len(records)
                           for j in ('q','best','fresh','rival')}
            stats[k][n].update({j:sum(r[j] for r in records)
                      for j in ('ties','improved','lost_fresh','lost_rival')})
    return dict(sha=s.digest(list(slots.values())),units=s.digest(by_case),counts=counts,
                costs=o.timing(r['cost'] for r in slots.values()),errors=errors,summary=stats)


if __name__=='__main__':
    root = Path('council')
    held,_ = o.held(root)
    print(s.canonical({name:local(root,name,held) for name in sys.argv[1:] or o.BUYERS}).decode())
