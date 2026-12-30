"""Post hoc cross of acquisition and reconstruction. No new measurements."""
import json
from pathlib import Path
from collections import Counter
from certify import certify
from audit import subsets,read
from order import Resolve
from paths import Belief,paths
from acquire import Session
from project import project,inputs
from screen import fresh
from emit import emit
import numpy as np

def grades(gs,q,truth):
    output=fresh([emit(g) for g in gs],q)
    assert np.array_equal(output,[[read(g,x) for x in q] for g in gs])
    return (output==truth).sum(1).tolist()

def recount():
    raw=[r for r in map(json.loads,open('results.jsonl')) if r['kind'] in ('relay','fork')]
    now=list(map(json.loads,open('effects.jsonl')))
    assert len(raw)==len(now)==16
    w=np.array(json.loads(Path('prior.json').read_text())['w'])
    stats=Counter()
    timing=Counter()
    for old,r in zip(raw,now):
        i,k=r['seed'],r['kind']
        assert (i,k)==(old['seed'],old['kind'])
        source=project(i,k)
        q=inputs(i)[2]
        target=np.array([source(x) for x in q])
        orig=old['first']+[[x,y] for x,y,_ in old['control']['learn']['actions']]
        paid=old['first'].copy()
        for e in r['events']:
            assert len(paid)==e['n']
            for g in e['bank']:
                terms=subsets(g)
                assert all(read(terms,x)==y for x,y in paid)
            stats.update(e['work'])
            if e['n']==16:break
            x=e['x']
            assert source(x)==e['actual']
            assert e['predicted']==[read(subsets(g),x) for g in e['bank']]
            stats['unpredicted']+=e['actual'] not in e['predicted']
            stats['probes']+=int(e['tried']>0)
            stats['tried']+=e['tried']
            paid.append([x,e['actual']])
        a,h=certify(paid)
        best=r['events'][-1]['bank'][0]
        assert best in h and r['true_graph'] in h
        assert not r['proved'] or len(h)==1
        if len(h)==1 and not r['proved']:assert r['events'][-1]['censored']
        assert r['terms']==subsets(best)
        old_reader=Session(paid,w,i,88)
        b=Belief(orig)
        legal,_=Resolve(b).sample(b.weights(w),np.random.default_rng([i,921]))
        cross=[old['control']['learn']['terms'],subsets(legal[0]),old_reader.terms,r['terms']]
        z=grades(cross,q,target)
        assert z[0]==old['grades']['learn'][0] and z[3]==r['score']['live'][0]
        for name,hits in zip(('original','new_read','new_buy','both'),z):stats[name]+=hits
        for name,score in r['score'].items():
            assert score[0]==score[1]
            stats[name]+=score[0]
        stats['identical']+=best==r['cold']['cold16']['bank'][0]
        stats['unique']+=len(h)==1
        stats['exact']+=best==r['true_graph']
        stats['disagreement']+=old['grades']['disagree'][0]
        timing['live']+=r['cpu']
        timing['cold16']+=r['cold']['cold16']['cpu']
        # Each distinct admissible pair relation defines a distinct behavior.
        # A unit-pair query exposes any disagreement with the truth.
        delta=best^r['true_graph']
        if delta:
            from itertools import combinations
            pair=list(combinations(range(10),2))[(delta&-delta).bit_length()-1]
            witness=[int(u in pair) for u in range(10)]
            assert read(r['terms'],witness)!=read(subsets(r['true_graph']),witness)
        else:pair=None
        print(i,k,'legal',len(h),'cross',z,'proof',r['first_proof'],'error pair',pair,flush=True)
    print(json.dumps(stats,sort_keys=True))
    print(json.dumps(timing,sort_keys=True))

if __name__=='__main__':recount()
