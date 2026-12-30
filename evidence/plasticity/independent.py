"""Check transaction.txt independently using only integer arithmetic and live D01."""
import json, subprocess, sys
from itertools import product
from pathlib import Path

def target(xs):
    r = 0
    out = []
    for x in xs:
        r = max(0, (x-r+1)//2)
        out.append(r)
    return out

def apply(op, x, y):
    return (min(x,y),max(x,y),min(8,x+y),max(0,x-y),(x+y)//2)[op]

def step(program,state,x):
    old,h,r=state
    env=[x,0,1,4,8,None,*([x]*6),None,old,None,None,None,None,h,*([old]*6),r]
    for where,(op,i,j) in zip((5,12),program):
        env[where]=apply(op,env[i],env[j])
    return x,env[5],env[12]

def fits(p,w):
    s=(0,0,0)
    for x,t in zip(w,target(w)):
        s=step(p,s,x)
        if s[2]!=t:return False
    return True

def all_states(p):
    pending=[(0,0,0)]
    seen=set()
    for s in pending:
        if s in seen:continue
        seen.add(s)
        for x in range(9):
            v=step(p,s,x)
            assert v[2]==max(0,(x-s[2]+1)//2)
            pending.append(v)
    return len(seen)

def verify():
    obs=[[4,4],[6,2],[1,7],[8,5]]
    wires=[0,1,2,3,4,13,*range(18,26)]
    inner=[(k,a,b) for k,a,b in product(range(5),wires,wires) if k==3 or a<=b]
    outer=[(k,5,x) for k in range(5) for x in wires[:6]+[25]]+[(3,x,5) for x in wires[:6]+[25]]
    accepted=[p for p in product(inner,outer) if all(fits(p,w) for w in obs)]
    assert len(inner)*len(outer)==25872 and len(accepted)==2
    z,result=map(json.loads,Path('transaction.txt').read_text().splitlines())
    assert (tuple(z['genome'][:3]),tuple(z['genome'][-3:])) in accepted
    for e in z['events']:
        assert target(e['word'])==e['observed'] and e['observed'] in e['predicted']
    cases=list(product(range(9),repeat=4))
    outputs,=json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
        input=json.dumps([[z['artifact']],cases]),text=True))
    assert outputs==list(map(target,cases)) and result['exact'][0]==len(cases)
    print(json.dumps(dict(tested=len(inner)*len(outer),accepted=accepted,states=list(map(all_states,accepted)),exact=len(cases))))
if __name__=='__main__':verify()
