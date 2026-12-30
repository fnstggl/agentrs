"""Prospective, fail-closed statistical screen after raw reconstruction.
No trust, deployment or promotion authority. Synthetic fixtures exercise logic only.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from work.route import canonical, digest, require

COMPETITORS = ('start','library','pooled','restart','conventional','random','reorder',
               'enumerate','untrained','disabled','scrambled','best')
STRUCTURE = ('latch','reset')
ARMS = {**dict.fromkeys(COMPETITORS+('rebuild',),'competition'),
        'identity':'integrity','live':'challenger','cut':'causal','sham':'causal','restore':'causal'}


def interval(data, multiplicity):
    a = np.asarray(data,dtype=float)
    require(len(a) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1,'invalid contrast')
    mu = a.mean()
    alpha = .05/(4*multiplicity)
    rad = math.sqrt(2*math.log(1/alpha)/len(a))
    if not np.any(a):
        rad = min(rad, -math.expm1(math.log(alpha)/len(a)))
    return float(mu),max(-1.,float(mu-rad)),min(1.,float(mu+rad))


def contrasts(block, manifest):
    require(set(block['work'])==set(ARMS) and
            all(0 < cost <= manifest['cap'] for cost in block['work'].values()),'work')
    for kind in STRUCTURE+('keep','relabel'):
        for cap in ('16','32'):
            row = block[kind][cap]
            require(set(row)==set(ARMS)-({'rebuild'} if cap=='16' else set()), 'arm set')
            require(all(type(x) in (int,float) and 0<=x<=1 for x in row.values()), 'score')
            q = row['live']
            require(q==row['identity']==row['restore'],'integrity')
            for name in COMPETITORS+(('rebuild',) if cap=='32' else ()):
                if kind in STRUCTURE:
                    yield (kind,cap,name), q-row[name], .05 if name=='start' else 0.
                else:
                    yield (kind,cap,name), q-row[name], -.02
            if kind in STRUCTURE:
                yield (kind,cap,'cut'), q-row['cut'],0.
                yield (kind,cap,'sham-cut'),row['sham']-row['cut'],0.
                yield (kind,cap,'loss'),row['library']-row['cut'],0.
                yield (kind,cap,'equivalence'), q-row['sham'],-.01
    for kind in STRUCTURE:
        r = block['reuse'][kind]
        require(set(r)=={'intact','restore','deleted','empty','wrong','misleading','donor_rows'}
                and all(0<=x<=1 for x in r.values())
                and r['intact']==r['restore'] and r['donor_rows']==0,'transfer boundary')
        for key in ('deleted','empty','wrong'):
            yield (kind,'reuse',key),r['intact']-r[key],0.
        yield (kind,'reuse','safety'),r['misleading']-r['empty'],-.02


def evaluate(m, panels):
    require((m['protocol'],m['claim'],m['margin'])==('G2-v2','representation',.05)
            and m['arms']==ARMS and m['cap']>0,'wrong rule')
    require(len(panels)==2 and len(set(m['panels']))==2,'replication')
    seen = set()
    all_tests = []
    for pid,panel in zip(m['panels'],panels,strict=True):
        require(panel['manifest']==digest(canonical(m)) and panel['id']==pid,'stale panel')
        require(len(panel['blocks'])==m['n']>0,'missing block')
        values = {}
        for i,b in enumerate(panel['blocks']):
            require(b['id']==[pid,i] and b['history'] not in seen,'duplicate or dependent block')
            seen.add(b['history'])
            for key,value,bound in contrasts(b,m):
                values.setdefault((key,bound),[]).append(value)
        all_tests.extend(values.items())
    for (key,bound),a in all_tests:
        mu,lo,hi = interval(a,len(all_tests))
        if key[-1]=='equivalence':
            require(hi<.01,'sham equivalence')
        require(lo>=bound if key[-1]=='loss' else lo>bound,f'{key} held: {mu}, {lo}, {hi}')
    return 'independent review required'


def fixture():
    # One shared object per panel is intentional for in-memory mutation tests.
    # No fixtures are trusted as actual evidence.
    m = dict(protocol='G2-v2',claim='representation',margin=.05,arms=ARMS.copy(),
             cap=100,n=2048,panels=['synthetic-a','synthetic-b'])
    panels=[]
    for p in m['panels']:
        base = dict(work=dict.fromkeys(ARMS,1),reuse={})
        for k in STRUCTURE+('keep','relabel'):
            base[k]={}
            for cap in ('16','32'):
                d = dict.fromkeys(ARMS, .5 if k in STRUCTURE else 1.)
                d.update(live=1.,identity=1.,restore=1.,sham=1.,cut=0.)
                if cap=='16':
                    del d['rebuild']
                base[k][cap]=d
            if k in STRUCTURE:
                base['reuse'][k]=dict(intact=1.,restore=1.,deleted=.25,empty=.25,
                                     wrong=.25,misleading=.25,donor_rows=0)
        blocks = [dict(base,id=[p,i],history=f'{p}/{i}') for i in range(m['n'])]
        panels.append(dict(manifest=digest(canonical(m)),id=p,blocks=blocks))
    return m,panels


if __name__=='__main__':
    lock, a, b = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    print(evaluate(lock,[a,b]))
