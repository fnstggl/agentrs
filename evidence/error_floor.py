"""Post-result diagnosis. Queries select optimistic bounds only after deployment.

The true wiring with unknown global sign and argument conventions is a
privileged comparator. No such input reaches any investigator.
"""
import json,sys,time
from pathlib import Path
from protect import F,history,problem,foreign,generator,learned_bank,solve,np,torch,A


def labels(seed):
    rng=np.random.default_rng(seed)
    rng.uniform(-1,1,(152,5))
    return tuple(map(int,rng.choice(5,4,replace=False)))


def truth(indices,bank,j,other):
    a,b,c,d=indices
    ops=[]
    for k in range(16):
        def make(op,i,l):
            return (op,l,i) if (k & (1<<op)) else (op,i,l)
        t=make(j,make(1-j,a,b),make(j if other else 1-j,c,d))
        ops.append(F.C.Program(t,F.CV.signs(bank,k//4),.03))
    return ops


def score(bank,ps,context,y,delta):
    Z=F.render(ps,context,F.E.move(bank[1],delta))
    L,a,b=A.fit(Z[:,:12],y[:12],.03)
    pred=a*Z[:,12:]+b
    risk=(pred-y[12:]).square().mean(1)
    return dict(fits=len(L),support=float(risk[L.argmin()]),oracle=float(risk.min()),
                best_support=float(L.min()))


def case(i,src):
    tic=time.process_time()
    seed=src['seed']
    f,g=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    direction=history(seed,g,v,bank[1])[-1].direction()
    policy=F.Explore(direction,carry=True)
    delta=F.edits(policy)[0]
    t=torch.arange(1024)
    angle=2*torch.pi*t*.61803398875
    dense=torch.cat([delta,torch.stack([angle.cos(),angle.sin()],1)*(.55*((t+.5)/1024).sqrt())[:,None]])
    rows=[]
    for j in range(2):
        a=rng.choice([-1,1])*rng.uniform(.12,.48)
        for k,u in enumerate((v,np.array([-v[1],v[0]]))):
            q=src['rows'][2*j+k]
            if src['rows'][2*j+1]['arms']['saved']['loss']<=.1:
                continue
            prev=q['arms']['saved']
            key=seed+2200+j
            x,y=(foreign if q['novel'] else problem)(key,f,g(a*u),j)
            assert prev['path']==solve(bank,x,y,policy)['path']
            taken=[*range(8),*[8+s[0] for s in prev['path']]]
            # Reconstruct the actual final beam from its coarse scores
            # and the signed survivor recorded before the fourth reply.
            coarse,emit=F.compile_coarse(bank,x[:56])
            indices=A.fit(coarse[:,:,taken],y[taken],.03)[0].amin(0).topk(32,largest=False).indices.tolist()
            if prev['before'] not in indices:
                indices[-1]=prev['before']
            finalist=[emit(t) for t in indices]
            ideal=truth(labels(key),bank,j,q['novel'])
            assert tuplify(prev['after'][0]) in {s.tree for s in finalist}
            inputs=taken+list(range(56,152))
            def audit(ps,d):
                return score(bank,ps,x[inputs],y[inputs],d)
            beam=audit(finalist,delta)
            assert beam['oracle']<=prev['loss']+1e-5
            rows.append(dict(j=j,mode=q['mode'],live=prev['loss'],beam=beam,correct=audit(ideal,delta),
                dense=audit(ideal,dense),contains=any(p.tree==z.tree and [op.sign for op in p.ops]==[op.sign for op in z.ops]
                                                     for p in finalist for z in ideal)))
    return dict(i=i,cpu=time.process_time()-tic,rows=rows)


def tuplify(t):
    return tuple(map(tuplify,t)) if isinstance(t,list) else t


if __name__=='__main__':
    src=[json.loads(l) for f in sorted(Path('evidence').glob('protected_?.jsonl')) for l in f.read_text().splitlines()]
    ids=[i for i,b in enumerate(src) if any(r['arms']['saved']['loss']>.1 for r in b['rows'][1::2])]
    assert ids==[1,2,4,8,9]
    for i in ids:
        print(json.dumps(case(i,src[i])),flush=True)
