"""Localized follow-up on history 2. Cross which prior chooses rows and which chooses a program."""
import time,json,sys
from pathlib import Path
from dataclasses import replace
from protect import solve,F,learned_bank,history,generator,problem,foreign,np

def study():
    i=2
    record=json.loads(Path('evidence/which_panel.jsonl').read_text().splitlines()[i])
    t=time.process_time()
    seed=record['seed']
    f,g=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    u=np.array([-v[1],v[0]])
    mem=dict(saved=history(seed,g,v,bank[1]),swapped=history(seed,g,u,bank[1]),replay=history(seed,g,v,bank[1],True))
    policies={k:F.Explore(a[-1].direction(),carry=True) for k,a in mem.items()}
    out=[]
    for j in range(2):
        amount=rng.choice([-1,1])*rng.uniform(.12,.48)
        for m,axis in enumerate([v,u]):
            q=record['rows'][2*j+m]
            x,y=(foreign if (i+j)%2 else problem)(seed+2200+j,f,g(axis*amount),j)
            scores={}
            for buyer,z in q['arms'].items():
                ids=tuple(step[0] for step in z['path'])
                scores[buyer]={}
                for k,p in policies.items():
                    r=solve(bank,x,y,replace(p,force=ids))
                    assert tuple(a[0] for a in r['path'])==ids
                    if k==buyer:
                        assert abs(r['loss']-z['loss'])<1e-8
                    scores[buyer][k]=r['loss']
            out.append(dict(j=j,mode=q['mode'],buyer_by_decider=scores))
    return dict(i=i,cpu=time.process_time()-t,scores=out)

if __name__=='__main__':
    print(json.dumps(study(),indent=2))
