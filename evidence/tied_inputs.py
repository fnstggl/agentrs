"""Which actuator matters? An out-of-training correlation challenge."""
import json,sys,time
import torch
import numpy as np
from learn_stop import read,fit,paired,decisions,PRICE
from stop_traces import Recorder,learned_bank,host,A,C,CV,r


def twins(seed,f,g):
    rng=np.random.default_rng(seed)
    X=rng.uniform(-1,1,(152,5))
    a,b,c,d,e=map(int,rng.permutation(5))
    eligible=set(map(int,rng.choice(48,8,replace=False)))
    tied=list(range(8))+[8+i for i in range(48) if i not in eligible]
    X[tied,e]=X[tied,a]
    scale=rng.choice([-1,1])*rng.uniform(.7,1.4)
    shift=rng.uniform(-.5,.5)
    noise=rng.normal(0,.03,len(X))
    if rng.random()<.5:
        f,g=g,f
    Y=torch.tensor(np.stack([scale*f(g(X[:,i],X[:,b]),g(X[:,c],X[:,d]))+shift+noise
                             for i in (a,e)]),dtype=torch.float32)
    assert torch.equal(Y[0,:8],Y[1,:8])
    return torch.tensor(X,dtype=torch.float32),Y,(a,e),eligible


def leverage(x):
    # Generic linear D-optimal row design, no mechanism or reply information.
    V=torch.cat((torch.ones(56,1),x[:56]),1).double()
    K=V[:8].T@V[:8]+.01*torch.eye(6)
    ids=[]
    for _ in range(8):
        score=(V[8:]@torch.linalg.inv(K)*V[8:]).sum(1)
        score[ids]=-1
        j=int(score.argmax())
        ids.append(j)
        K+=torch.outer(V[j+8],V[j+8])
    return tuple(ids)


def leaves(t):
    return {t} if isinstance(t,int) else leaves(t[1])|leaves(t[2])


def play(x,y,truth,bank,rule=None,forced=(),audit=False):
    h=host(x,y)
    ctrl=Recorder(rule)
    pol=CV.conventions(bank,C.Search(forced=forced,controller=ctrl))
    p,tr,st=r.E.research_episode(bank,h,8,None,policy=pol)
    ids=tuple(q['row'] for q in tr)
    programs=[q['before'] for q in tr]+[p]
    # Independent fresh readout on true responses, including for the crossed policy.
    true_y=truth[torch.tensor([*range(8),*(i+8 for i in ids)])]
    results=[]
    for j,z in enumerate(programs):
        b=A.Host(h.X[:8+j],true_y[:8+j],h.offers,None)
        pred=r.E.deploy(z,b,None,None,x[56:])
        loss=(pred-truth[56:]).square().mean()
        # 12 groups of eight actions. Select the maximum predicted response.
        val=truth[56:].view(-1,8)
        scores=pred.view(-1,8)
        regret=(val.amax(1)-val.gather(1,scores.argmax(1,keepdim=True))[:,0]).mean()
        results.append([round(float(loss),7),round(float(regret),7)])
    def signature(z):
        return [z.tree,[op.sign for op in z.ops]]
    report=dict(ids=ids,out=results,tree=p.tree,first=programs[0].tree,features=ctrl.rows,
                trees=[z.tree for z in programs],signatures=[signature(z) for z in programs])
    if audit:
        restored,_,_=r.E.research_episode(bank,h,0,None,policy=CV.conventions(bank))
        assert signature(restored)==signature(p)
        for name,prog in [('held',programs[0]),('restart',restored)]:
            pred=r.E.deploy(prog,h,None,None,x[56:])
            t=truth[56:].view(-1,8)
            w=pred.view(-1,8).argmax(1,keepdim=True)
            report[name]=[round(float((pred-truth[56:]).square().mean()),7),
                          round(float((t.amax(1)-t.gather(1,w)[:,0]).mean()),7)]
        assert report['restart']==results[-1]
        report['trace']=[[q['row'],q['forecast'],q['alternative'],q['variance'],q['error']] for q in tr]
    return report


def block(i,linear,nonlinear,threshold):
    t=time.process_time()
    seed=1690000+i*2000
    f,g,bank=learned_bank(seed,i)
    train=time.process_time()-t
    rows=[]
    for j in range(4):
        x,Y,cols,eligible=twins(seed+700+j,f,g)
        prior=None
        for k,y in enumerate(Y):
            start=time.process_time()
            live=play(x,y,y,bank,rule=linear,audit=True)
            duration=time.process_time()-start
            m=len(live['ids'])
            full=play(x,y,y,bank)
            assert live['ids']==full['ids'][:m] and live['out']==full['out'][:m+1]
            if prior is None:
                prior=(m>0,full['ids'][0],full['first'],full['features'][0])
            else:
                assert prior==(m>0,full['ids'][0],full['first'],full['features'][0])
            schedule=full['ids']
            blind=play(x,y,y,bank,forced=tuple(range(8)))
            design=play(x,y,y,bank,forced=leverage(x))
            crossed=play(x,Y[1-k],y,bank,forced=schedule)
            restore=play(x,y,y,bank,forced=schedule)
            assert full['signatures']==restore['signatures'] and full['out']==restore['out']
            active=leaves(live['tree'])
            rows.append(dict(pair=j,side=k,live=m,variance=decisions(full,lambda row:row[1]<threshold),
                nonlinear=decisions(full,nonlinear),seconds=duration,ids=schedule,informative=[q in eligible for q in schedule],
                choices=full['out'],design=design['out'],passive=blind['out'],cross=crossed['out'],
                selected=cols[k] in active and cols[1-k] not in active,
                inverted=cols[k] not in leaves(crossed['trees'][m]) and cols[1-k] in leaves(crossed['trees'][m]),
                held=live['held'],restart=live['restart'],trace=live['trace'],cross_tree=crossed['trees'][m],
                initial=live['first'],final=live['tree'],truth=cols[k],var=full['features'][0][1]))
    return dict(seed=seed,idx=i,train=train,cpu=time.process_time()-t,rows=rows)


def analyze(blocks):
    assert [b['idx'] for b in blocks]==list(range(12))
    rows=[r for b in blocks for r in b['rows']]
    assert len(rows)==96
    a=lambda key:np.array([r[key] for r in rows])
    m=a('live')
    take=lambda k,j:a(k)[np.arange(len(m)),j]
    variants=dict(live=take('choices',m),d_opt=take('design',m),passive=take('passive',m),
                  held=a('held'),restart=a('restart'),cross=take('cross',m),initial=take('choices',0),always_two=take('choices',2),
                  variance=take('choices',a('variance')),nonlinear=take('choices',a('nonlinear')),
                  full=take('choices',8),d_opt_two=take('design',2),passive_two=take('passive',2))
    trace=dict(opposite_participation=int(sum(a('inverted'))),cpu=sum(b['cpu'] for b in blocks),train=sum(b['train'] for b in blocks),live_cpu=float(sum(a('seconds'))),
               correct=int(sum(a('selected'))),changed=sum(q['initial']!=q['final'] for q in rows),
               first_informative=int(a('informative')[::2,0].sum()),total_bought=int(m.sum()),
               no_contrast=int(sum(not any(q['informative'][:q['live']]) for q in rows)),hist=np.bincount(m,minlength=9).tolist())
    for key,v in variants.items():
        cnt={'variance':a('variance'),'nonlinear':a('nonlinear'),'initial':0,'always_two':2,
             'd_opt_two':2,'passive_two':2,'full':8}.get(key,m)
        diff=v-variants['live']
        trace[key]=dict(n=float(np.mean(cnt)),mse=float(v[:,0].mean()),regret=float(v[:,1].mean()),
                        mse_delta=paired(diff[:,0].reshape(12,-1).mean(1)),
                        price_delta=paired((diff[:,0]+PRICE*(cnt-m)).reshape(12,-1).mean(1)),
                        regret_delta=paired(diff[:,1].reshape(12,-1).mean(1)))
    for control in ('passive_two','d_opt_two'):
        trace[control]['over_active_two']=paired((variants[control][:,0]-variants['always_two'][:,0]).reshape(12,-1).mean(1))
    return trace


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(analyze(read(*sys.argv[2:])),indent=2))
    else:
        t=time.process_time()
        nonlinear,linear,base,threshold=fit(read(sys.argv[1]))
        print('fit',time.process_time()-t,file=sys.stderr)
        for i in map(int,sys.argv[2:]):
            print(json.dumps(block(i,linear,nonlinear,threshold),separators=(',',':')),flush=True)
