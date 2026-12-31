"""Read collision evidence. The reference emitter is needed only to reconstruct unseen bytes."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
if __package__:
    from . import setting_proof as proof, joint_policy as policy, integer_read as vm
else:
    import setting_proof as proof, joint_policy as policy, integer_read as vm
s=policy.s
require=s.require


def check(folder):
    from lab.joints import build
    payload=gzip.decompress((folder/'witness.json.gz').read_bytes())
    rows=json.loads(payload)
    require(payload==s.canonical(rows) and len(rows['witness'])==rows['reference_count']==1056,'count')
    control=build(False,[15]*5).dump()
    proof.prove(control,False,(15,)*5)
    meters=Counter()
    collision=Counter()
    total=0
    for i,((shift,masks),record) in enumerate(zip(policy.CATALOG[2:],rows['witness'],strict=True)):
        require(not shift and list(masks)==record['masks'],'law')
        graph=build(shift,list(masks)).dump()
        require(s.sha(graph.encode())==record['graph'],'digest')
        proof.prove(graph,shift,masks)
        words=record['words']
        for w in words:
            s.validate(w)
        wrong=min(k for k in range(4) if not masks[0]&(1<<k))
        a=[wrong//2,2+wrong%2]
        require(words==[[],a,[9],a+[9]],'witness')
        u,cost=vm.evaluate(graph,tuple(map(tuple,words)))
        plain,_=vm.evaluate(control,tuple(map(tuple,words)))
        require(u==record['measured']==[1,1,1,0] and plain==[1]*4,'conflict')
        require(cost['nodes']==record['ops'] and record['actions']==8+sum(map(len,words)),'work')
        meters|=Counter(cost)
        total+=record['actions']
        collision['mesh' if i<32 else 'stop']+=1
    w=rows['universal']
    s.validate(w)
    ok=policy.designs([w])[0].astype(int)
    groups=[int(sum(a)) for a in (ok[:2],ok[2:34],ok[34:])]
    require(w==[0,5,9,17] and groups==rows['law_counts']==[2,0,1024],'law conflict')
    require(rows['known_stop']==dict(quality=1,maximum_improvement=0,extra_action_cost=.001),
            'zero-loss comparator')
    return dict(receipt=s.sha(payload),witness_counts=collision,reference_actions=total,
                unique_terminals=len(proof.VERIFIED),largest=meters,separator=w,allowed=groups)


if __name__=='__main__':
    print(s.canonical(check(Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints'))).decode())
