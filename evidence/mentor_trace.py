"""Post hoc. Locate changes to how a fresh policy is taught.
Only reruns the training histories. No test data enter this trace.
"""
from mentor_trial import M,S,torch,archive,digest,time,json,sys


def trace(path):
    start=time.process_time()
    data=[archive(path,i) for i in range(12)]
    checks=json.load(open('evidence/mentor_lock.json'))['checks']
    rows=[]
    for i in range(4):
        seed=7187+130*i
        pool=M.lineage(data[:6],seed)
        for name in ['adam','root','self2','self3','frozen3','ordinary3']:
            mentor=pool[name]
            student=S.initial(torch.Generator().manual_seed(seed+7))
            pupil=M.train(mentor,student,data[6:9],seed+8,12)
            target=next(a for a in checks if a[:2]==[i,name])
            assert digest(pupil)==target[3]
            rng=torch.Generator().manual_seed(seed+9)
            w=(torch.randn(19,generator=rng)*.1).requires_grad_()
            path_loss=lambda p:sum(float(M.loss(p.detach(),x)) for x in data[9:])/3
            curve=[path_loss(w)]
            signs=[]
            state=None
            for _ in range(4):
                ep=data[9+int(torch.randint(3,(1,),generator=rng))]
                g=torch.autograd.grad(M.loss(w,ep),w,create_graph=True)[0]
                new,state=M.step(pupil,w,g,state,.15)
                direction=(w-new).detach()
                signs.append(float(torch.cosine_similarity(direction,g.detach(),0)))
                w=new
                curve.append(path_loss(w))
            assert digest(w)==target[5]
            rows.append(dict(start=i,teacher=name,training_loss=curve,cosine=signs))
    return dict(rows=rows,cpu=time.process_time()-start)


if __name__=='__main__':
    print(json.dumps(trace(sys.argv[1]),indent=1))
