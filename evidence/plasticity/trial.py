from lessons import *
import time,json

def screen(w,i):
    seed=178491+i
    x,y,target,c=problem(seed)
    r=dict(id=i,draws=c,target=target.tolist(),arms={})
    for label in ('online','reverse','early','scratch16','scratch32','wide16','wide32','uniform','scramble'):
        n=32 if label.endswith('32') else 16
        typ=label if label in ('online','early','reverse') else 'wide' if label.startswith('wide') else 'online' if label in ('uniform','scramble') else 'scratch'
        weights=uniform if label=='uniform' else w[:,::-1] if label=='scramble' else w
        a=time.process_time()
        g,log,bill=schedule(x,y,seed+31000,weights,n=n,policy=typ,budget=512)
        signed=[]
        for fit in (n,32):
            s=sign_fit(y[:fit],run(g,x[:fit]))
            signed.append(compile_vm(g,s))
        secs=time.process_time()-a
        scores=[]
        for raw in signed:
            vm=Program.load(raw)
            out=np.asarray([vm.run(z) for z in x[32:].tolist()])
            ok=out==y[32:]
            scores.append([int(ok.sum()),int(ok.all(1).sum())])
        r['arms'][label]=dict(scores=scores,log=log,bill=bill,cpu=secs)
    return r

if __name__=='__main__':
    w=np.array(json.load(open('prior.json'))['weights'])
    with open(sys.argv[1],'x') as f:
        for i in range(64):
            print(json.dumps(screen(w,i),separators=(',',':')),file=f,flush=True)
