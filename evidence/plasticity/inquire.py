"""Price a two-word intervention by the accuracy of the eventual deployed circuit."""
from racing import race
from lessons import *
import time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deliberation'))
from induction import train,predict

def weights():
    with open('prior.json') as f:return np.array(json.load(f)['weights'])

def menu(seed,phase):
    r=np.random.default_rng(997*seed+phase)
    x=r.integers(0,9,size=(12,2,14),dtype=np.int32)
    x[2:4]=8*(x[2:4]>4)
    x[4:6,:,1::2]=x[4:6,:,::2]
    x[6:8,:,2:]=0
    x[8:10,1,4:]=x[8:10,0,4:]
    x[10:,:,0:7]=x[10:,:,0:1]
    x[10:,:,7:]=x[10:,:,7:8]
    return x

def describe(offers,beam,meta,phase):
    # All rival readouts are produced before the choice or purchase.
    flat=offers.reshape(-1,14)
    a=np.stack([run(g,flat) for g in beam]).reshape(len(beam),-1,2,14)
    a=np.where(meta[:,4,None,None,None]==1,a,8-a)
    def summary(x):
        return x.mean((1,2))
    def spread(x):
        return x.std((1,2))
    def distance(x):
        return np.abs(x[:,0]-x[:,1]).mean(1)
    group=np.full(len(offers),phase)
    pre=np.column_stack([group,summary(offers),spread(offers),
       summary(np.abs(np.diff(offers,axis=2))),summary(offers==0),
       summary(offers==8),distance(offers),distance(offers[:,:,7:])])
    delta=a.std(0)
    z=a[0]
    details=np.column_stack([summary(delta),summary(delta[:,:,7:]),summary(a.max(0)!=a.min(0)),
       spread(z),summary(z),summary(np.abs(np.diff(z,axis=2))),
       distance(z),distance(z[:,:,7:]),summary(z!=offers),summary(delta*(z==offers))])
    return np.column_stack((pre,details)),a

def advance(parent,x,y,seed,phase,w,trials):
    return race(parent,x,y,trials,seed+31*phase,w)

def teach(seed,count,trials):
    w=weights()
    inputs=[]
    targets=[]
    data=[]
    full=0
    work=0
    for i in range(count):
        key=seed+i
        phase=i%4
        x,y,g,draws=problem(key)
        u=8+2*phase
        b=None
        for j in range(phase+1):
            k=8+2*j
            b,m,c=advance(b,x[:k],y[:k],key,j,w,trials)
            full+=c[:6].sum()
            work+=c[14]
        offers=menu(key,phase)
        f,a=describe(offers,b,m,phase)
        # Control, randomized counterfactual and a high-disagreement experiment.
        opts=[-1,int((i*7+i//12)%len(offers)),int(f[:,8].argmax())]
        scores=[]
        for opt in opts:
            xx,yy=x[:16].copy(),y[:16].copy()
            if opt!=-1:
                xx[u:u+2]=offers[opt]
                yy[u:u+2]=run(g,offers[opt])
            child=b
            for j in range(phase+1,5):
                k=8+2*j
                child,cm,c=advance(child,xx[:k],yy[:k],key,j,w,trials)
                full+=c[:6].sum()
                work+=c[14]
            scores.append(int((evaluate(child[0],xx,yy,x[32:])==y[32:]).sum()))
        for opt,score in zip(opts[1:],scores[1:]):
            inputs.append(f[opt]);targets.append((score-scores[0])/896)
        data.append([key,draws,phase,opts,scores])
    features=np.asarray(inputs)
    # Fit the blind head on the same counterfactual outcomes with proposal
    # predictions withheld. Its deployment never inspects responses.
    live=train(features,targets,1601)
    blind=train(features[:,:8],targets,1602)
    return [[t.tolist() for t in a] for a in (live,blind)],data,[int(full),int(work)]

def heads():
    with open('buyers.json') as f:
        return [[np.array(m) for m in h] for h in json.load(f)]

def agent(start,receive,base,seed,w,model,mode,trials):
    x,y=start
    log=[]
    stop=mode=='passive'
    b=None
    for phase in range(5):
        b,m,c=advance(b,x,y,seed,phase,w,trials)
        item=dict(beam=b.tolist(),fit=m.tolist(),bill=c.tolist())
        log.append(item)
        if phase==4:break
        word=base[phase*2:phase*2+2]
        if not stop:
            offers=menu(seed,phase)
            f,a=describe(offers,b,m,phase)
            if mode=='blind':gain=predict(model[1],f[:,:8])
            elif mode=='disagree':gain=f[:,8]
            elif mode=='coverage':
                unseen=np.ones(81)
                unseen[(x[:,:-1]*9+x[:,1:]).ravel()]=0
                gain=np.array([unseen[np.unique(z[:,:-1]*9+z[:,1:])].sum() for z in offers])
            else:
                if mode=='sever':f[:,8:]=0
                gain=predict(model[0],f)
            j=int(np.argmax(gain))
            stop=bool(gain[j]<=.002 and mode in ('live','blind','sever'))
            if not stop:word=offers[j]
            item.update(pred=a[:,j].tolist(),choice=j,value=gain.tolist(),stop=stop,
                        charged=int(a.size))
        reply=receive(word.copy())
        item.update(word=word.tolist(),reply=reply.tolist())
        x=np.vstack((x,word))
        y=np.vstack((y,reply))
    return b[0],x,y,log

if __name__=='__main__':
    t=time.process_time()
    h,recs,bill=teach(730100,896,192)
    with open('buyers.json','x') as f:print(json.dumps(h,separators=(',',':')),file=f)
    with open('practice.jsonl','x') as f:
        for r in recs:print(json.dumps(r,separators=(',',':')),file=f)
    print(bill,time.process_time()-t)
