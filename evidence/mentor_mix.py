"""Post hoc causal fork. Hold the editor fixed and change which practice
states enter each of four steps. Both schedules evaluate 64 rows of states.
"""
import sys,json,time
from mentor_trial import M,S,archive,torch,digest


def study(directory):
    start=time.process_time()
    A=[archive(directory,i) for i in range(12)]
    groups=A[9:]
    packed=tuple(torch.cat(z) for z in zip(*groups))
    checks=json.load(open('evidence/mentor_lock.json'))['checks']
    out=[]
    for i in range(4):
        seed=7187+130*i
        pool=M.lineage(A[:6],seed)
        for name in ['adam','root','self3','frozen3','ordinary3']:
            editor=pool[name]
            fresh=S.initial(torch.Generator().manual_seed(seed+7))
            child=M.train(editor,fresh,A[6:9],seed+8,12)
            lock=next(p for p in checks if p[0]==i and p[1]==name)
            assert digest(child)==lock[3]
            def train(mixed):
                rng=torch.Generator().manual_seed(seed+9)
                w=(torch.randn(19,generator=rng)*.1).requires_grad_()
                state=None
                values=[float(M.loss(w,packed).detach())]
                ids=[]
                for j in range(4):
                    b=int(torch.randint(3,(1,),generator=rng))
                    ids.append(b)
                    rows=torch.arange(16)+16*b
                    if mixed:
                        # Three steps together cover all 48 records once.
                        # Every batch has all four acquisition stages.
                        rows=torch.arange(16)+16*((torch.arange(16)+j+b0)%3)
                    g=torch.autograd.grad(M.loss(w,tuple(z[rows] for z in packed)),w,create_graph=True)[0]
                    w,state=M.step(child,w,g,state,.15)
                    values.append(float(M.loss(w,packed).detach()))
                return w.detach(),values,ids
            b0=i%3
            old,old_curve,batches=train(False)
            assert digest(old)==lock[5]
            new,new_curve,_=train(True)
            out.append(dict(teacher=name,start=i,draws=batches,single=old_curve,mixed=new_curve))
    return dict(records=out,cpu=time.process_time()-start)

if __name__=='__main__':
    print(json.dumps(study(sys.argv[1]),indent=1))
