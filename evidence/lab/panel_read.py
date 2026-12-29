"""Replay compact action strings against independently calculated console transitions.
Reconstruct the shared exam and final accuracy without importing the training pipeline.
"""
import json
from pathlib import Path
from itertools import product
import numpy as np
from .worlds.pairs import twins

CHECK=(0,100,1000,10000)
CAPS=(0,1,2,4,8,16)
BLIND=('random','fixed','fitted','nearest','correlation','spread')
NAMES=BLIND+('entropy','marginal','replan','original','recurrent','value')


def check_record(row):
    assert row['structural']=='untested'
    assert row['practice']==min(512,row['k'])
    n=row['practice']
    archive=row['bills']['archive']
    assert [archive[k] for k in ('fits','readings','steps','fees')]==[12*n,6*n,18*n,210*n]
    seed=720000000+row['seed']*1000
    rng=np.random.default_rng(seed)
    keys=[(r['i'],r['cap']) for r in row['cases']]
    assert keys==list(product(range(16),CAPS))
    bills={a:[0,0,0,0] for a in NAMES}
    for i in range(16):
        pair=twins(seed+i,hidden=bool(i%2))
        w=pair[int(rng.integers(2))]
        rules=[p.laws[w.goal] for p in pair]
        fresh={x for x in range(64) if ((rules[0]^rules[1])>>x)&1}
        subset=[r for r in row['cases'] if r['i']==i]
        for r in subset:
            assert r['hidden']==bool(i%2) and set(r['scores'])==set(NAMES)
            for key,(hit,cost,seq,state) in r['scores'].items():
                assert len(seq)<=r['cap'] and (len(seq)==r['cap'] or seq.endswith('8'))
                assert '8' not in seq[:-1] and len(state)==16
                fees=latched=0
                data=list(w.rows)
                for j in map(int,seq):
                    if j<6:
                        latched^=1<<j
                        fees+=5
                    elif j==6:
                        x=w.base^w.movement[latched]
                        fresh.discard(x)
                        data.append(x)
                        fees+=30
                    elif j==7:
                        fees+=20
                        latched=0
                    else:
                        assert j==8
                assert fees==cost
                for t,q in enumerate((len(seq),fees,seq.count('6'),seq.count('7'))):
                    bills[key][t]+=q
                fit=min((j,b) for j in range(6) for b in (0,1) if all(
                    ((x>>j)&1)^b==((w.laws[w.goal]>>x)&1) for x in data))
                # On disagreement inputs exactly one of the two laws is correct.
                j,b=fit
                assert hit in (0,1) and all(((((x>>j)&1)^b)==((w.laws[w.goal]>>x)&1))==bool(hit)
                    for x in range(64) if ((rules[0]^rules[1])>>x)&1)
        assert len(fresh)>0 and all(len(fresh)==r['common'] for r in subset)
    for a,bill in bills.items():
        assert [row['work'][a][key] for key in ('steps','fees','readings','resets')]==bill
        assert row['work'][a]['fits']==96


def supplement(rows,interval):
    controls=json.loads(Path('panel_controls.json').read_text())['rows']
    paired={(s,i,c):(b,a) for s,i,c,b,a in controls}
    assert len(paired)==len(controls)==768
    out={}
    for k in CHECK:
        runs=[r for r in rows if r['k']==k]
        out[k]={}
        for c in CAPS:
            block=[]
            diagnostics=[]
            for r in runs:
                v=[]
                for q in r['cases']:
                    if q['cap']!=c:
                        continue
                    seed,i=r['seed'],q['i']
                    agent=q['scores']['value']
                    blind,adaptive=paired[seed,i,c]
                    net=lambda z:z[0]-z[1]/1000
                    v.append([net(agent),net(blind),net(adaptive),agent[0],
                              r['cases'][i*len(CAPS)]['scores']['value'][0]])
                    pair=twins(720000000+seed*1000+i,hidden=q['hidden'])
                    w=pair[0]
                    useful=lambda pos:pair[0].correct(pos)!=pair[1].correct(pos)
                    def informative(seq):
                        latch=0
                        opportunity=sample=False
                        for t,j in enumerate(map(int,seq)):
                            if j<6:
                                latch^=1<<j
                                opportunity|=t+1<c and useful(w.base^w.movement[latch])
                            elif j==6:
                                sample|=useful(w.base^w.movement[latch])
                            elif j==7:
                                latch=0
                        return opportunity,sample
                    trial=informative(agent[2])
                    diagnostics.append([q['hidden'],*trial,'6' in agent[2]])
                block.append(np.mean(v,axis=0))
            x,b,a,y,base=np.array(block).T
            z=np.asarray(diagnostics,dtype=int)
            out[k][c]=dict(n=len(z),blind=float(b.mean()),adaptive=float(a.mean()),
                     net_over_blind=interval(x-b),net_over_adaptive=interval(x-a),
                     quality_over_start=interval(y-base),
                     opportunity_sample_any={name:z[z[:,0]==i,1:].sum(0).tolist() for i,name in enumerate(('direct','hidden'))})
    return out


def measure(rows):
    assert [(r['seed'],r['k']) for r in rows]==list(product(range(101,109),CHECK))
    for row in rows:
        check_record(row)
    boot=np.random.default_rng(778).integers(8,size=(20000,8))
    def interval(d):
        return [float(d.mean()),*np.quantile(d[boot].mean(1),(.025,.975)).tolist()]
    out={}
    for k in CHECK:
        runs=[r for r in rows if r['k']==k]
        curve={}
        for group in ('combined','direct','hidden'):
            cols={}
            for cap in CAPS:
                block=[]
                for r in runs:
                    obs=[]
                    for q in r['cases']:
                        if q['cap']!=cap or (group!='combined' and q['hidden']!=(group=='hidden')):
                            continue
                        obs.append([[y,y-c/1000,len(s),s.count('6')] for y,c,s,_ in
                                   (q['scores'][a] for a in NAMES)])
                    block.append(np.mean(obs,axis=0))
                vals=np.array(block)
                best=int(np.argmax(vals[:,:len(BLIND),1].mean(0)))
                ref=vals[:,best,1]
                cols[cap]=dict(best=BLIND[best],arms={a:v.tolist() for a,v in zip(NAMES,vals.mean(0))},
                     net_over_blind=interval(vals[:,-1,1]-ref),
                     net_over_strongest_each_history=interval(vals[:,-1,1]-vals[:,:len(BLIND),1].max(1)))
            at80={a:next((c for c in CAPS if cols[c]['arms'][a][0]>=.80),'>16') for a in NAMES}
            curve[group]=dict(points=cols,at80=at80)
        out[k]=curve
    return dict(extra=supplement(rows,interval),names=NAMES,units=['quality','net','commands','samples'],curves=out,
                costs={phase:{a:{m:sum(r[phase][a][m] for r in rows) for m in
                    ('cpu_ns','steps','fees','readings','simulations','fits','calls','updates','stored')}
                     for a in rows[0][phase]} for phase in ('work','bills')})


def records():
    return [json.loads(Path(f'panel_{s}_{k}.json').read_text()) for s,k in product(range(101,109),CHECK)]


if __name__=='__main__':
    print(json.dumps(measure(records()),separators=(',',':')))
