"""Check the pre-screen ceilings, visible collisions and pairwise separators."""
from collections import defaultdict
import argparse
import math
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import D01,HERE,KINDS,archive,eligible,goals,require,scalar,sha,signal,world
    from .read_machine import lower,Machine
    from .read_alias import invisible,witness,ceiling
else:
    from read_world import D01,HERE,KINDS,archive,eligible,goals,require,scalar,sha,signal,world
    from read_machine import lower,Machine
    from read_alias import invisible,witness,ceiling


def run(root):
    records=[]
    groups={}
    means=defaultdict(list)
    collisions=0
    largest=0.
    term=math.log(2*50000/.05)
    for t in archive(root,'exposure'):
        g,k=t['g'],t['k']
        s,a,b=world(g,k)
        require(eligible(t['cost']))
        require(abs(t['radius']-math.sqrt(2*term/8))<1.e-12 and t['sentinel']==0.)
        require(t['n']==[math.ceil(2*term/(gap*gap))for gap in (.03125,.02,.01)])
        f=world(g,'Frame')[0]
        c=world(g,'Clutch')[0]
        models=dict(old=D01,oracle=s)
        if k in KINDS[3:]:
            models['bind']=world(g,'Bind')[0]
            old=t['collision']
            pair=old['pair']
            require(len(pair)==2 and pair[0][-1]==pair[1][-1])
            prior=[scalar(D01,w)for w in pair]
            changed=[scalar(s,w)for w in pair]
            require(prior==old['old'] and prior[0]==prior[1])
            require(changed==old['new'] and changed[0][-1]!=changed[1][-1])
            collisions+=1
        else:
            require(t['collision'] is None)
        if k=='Clutch':
            models['fixed']=f
        require(set(models)==t['graphs'].keys())
        x=goals(g)
        true=np.hstack([signal(s,q)[0].ravel()for q in x])
        for name,m in models.items():
            program=Machine(lower(m))
            program.proof(m)
            metadata={('artifact' if k=='sha' else k):v for k,v in program.metadata.items()}
            saved=t['graphs'][name]
            require(metadata=={k:v for k,v in saved.items()if k!='ceiling'})
            field=np.hstack([signal(m,q)[0].ravel()for q in x])
            cap=ceiling(field,true,a)
            diff=abs(saved['ceiling']-cap)
            require(diff<1.e-12)
            largest=max(largest,diff)
            means[k+' '+name].append(cap)
            records.append([g,k,name,metadata['artifact'],round(cap,12)])
        case=t['probe']
        w=case['word']
        require(len(w)==8 and case['a']==scalar(f,w)and case['b']==scalar(c,w))
        first=1+next(j for j,(a,b)in enumerate(zip(case['a'],case['b']))if a!=b)
        require(case['length']==first==len(witness(f,c,True)))
        require(groups.setdefault(g,case)==case)
    return dict(sha=sha(records),graphs=len(records),collisions=collisions,max_diff=largest,
        flags={g:invisible(world(g,'Clutch')[0])for g in groups},
        ceiling={k:round(math.fsum(v)/len(v),10)for k,v in means.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),indent=2,sort_keys=True))
