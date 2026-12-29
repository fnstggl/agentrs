"""Independently replay paid histories. No policy, framework scorer or optimizer."""
import json
import sys
import numpy as np
from dataclasses import replace
from .worlds.pairs import twins,details
from .worlds.exceptions import alternatives
from .worlds.coupled import actuators


def replay(pair,side,row,limit,mode='live',override=None):
    w=pair[side]
    if isinstance(row,dict):
        q,fee,seq=row['quality'],row['fee'],row['seq']
    else:
        q,fee,seq=row[:3]
    assert len(seq)==limit or (len(seq)<limit and seq.endswith('8'))
    assert '8' not in seq[:-1]
    a,b=(v.laws[w.goal] for v in pair)
    rule=w.laws[w.goal]
    other=pair[1-side].laws[w.goal]
    hits=[(x,rule>>x&1) for x in w.rows]
    cost=mask=0
    for t,j in enumerate(map(int,seq)):
        assert 0<=j<=8
        if t==0 and override is not None:
            j=override
        cost+=(*([w.fees[0]]*6),*w.fees[1:],0)[j]
        if mode=='replay':
            continue
        if j<6:
            mask^=1<<j
        elif j==7:
            mask=0
        elif j==6:
            x=w.base^w.movement[mask]
            hits.append((x,(other if mode=='reader' else rule)>>x&1))
    # Each of these tasks admits a consistent signed bit even in the
    # crossed-reader arm. Tie break matches lexicographic fit on observed rows.
    candidates=[(i,c) for i in range(6) for c in (0,1)
                if all((x>>i&1)^c==y for x,y in hits)]
    i,c=candidates[0]
    fresh=[x for x in range(64) if ((a^b)>>x)&1 and x not in {h for h,y in hits}]
    assert fresh and fee==cost
    assert all(int(((x>>i&1)^c)==(rule>>x&1))==q for x in fresh)
    if isinstance(row,dict) and 'novel' in row:
        assert row['novel']==len({h for h,y in hits}-set(w.rows))


def verify(data,origin=810000000):
    n=0
    assert [h['seed'] for h in data]==list(range(101,109))
    for h in data:
        assert len(h['rows'])==(48 if origin in (840000000,850000000) else 16)
        for i,r in enumerate(h['rows']):
            base=origin+h['seed']*1000+i
            assert base==r['base']
            side=lambda offset:int(np.random.default_rng([base,offset,715]).integers(2))
            for key,k in [('copies',0),('duplicate',100)]:
                # Extra non-goal lamps do not enter any refit.
                pair=twins(base+k)
                if k:
                    pair=tuple(replace(w,rows=w.rows[:6]+w.rows[1::-1] if origin in (830000000,850000000) else w.rows[:-1]+w.rows[:1]) for w in pair)
                for name,cell in r[key].items():
                    replay(pair,side(k),cell,4,name)
                    n+=1
            for name,k in [('joint',400),('solved',500),('high',600),('free',700)]:
                if k==400:
                    pair=actuators(base+k,2,False)
                elif k==500:
                    pair=alternatives(base+k)[3]
                else:
                    pair=tuple(replace(w,fees=(5,520,20) if k==600 else (0,0,0))
                               for w in twins(base+k,hidden=False))
                for s in range(2):
                    replay(pair,s,r[name][s],3 if k==400 else 4)
                    n+=1
            w,groups,_=details(base+300,False)
            goal=r['goal']
            opts=[sorted(groups[j%3]) for j in (w.goal,w.goal+1)]
            assert opts==goal['options'] and len(goal['first'])==2
            assert goal['both']==all(j in opt for j,opt in zip(goal['first'],opts))
            pair=twins(base+200,hidden=False)
            w,groups,_=details(base+200,False)
            u,v=sorted(groups[w.goal])
            others=sorted(set(range(6))-{u,v})
            for case in ('cut','planner_cut'):
                z=r[case]
                j=z['proposed']
                if not z['matched']:
                    assert j>=6 and z['excess']==0
                    continue
                assert j<6 and z['substitute']==(j+1)%6
                for key in ('target','sham'):
                    p={j:u,(j+1)%6:others[1],(j+2)%6:others[0]}
                    if key=='sham':
                        p[j],p[(j+2)%6]=p[(j+2)%6],p[j]
                    for b in range(6):
                        if b not in p:
                            p[b]=min(set(range(6))-set(p.values()))
                    movement=tuple(sum(1<<p[h] for h in range(6) if mask>>h&1) for mask in range(64))
                    env=tuple(replace(w,movement=movement) for w in pair)
                    for stage in ('before','after','restored'):
                        row=z[key][stage]
                        assert int(row[2][0])==j
                        replay(env,side(200),row,4,override=z['substitute'] if stage=='after' else j)
                        n+=1
    return n


if __name__=='__main__':
    with open(sys.argv[1]) as f:
        print(verify(list(map(json.loads,f)),*map(int,sys.argv[2:])), 'scores and fees reconstructed')
