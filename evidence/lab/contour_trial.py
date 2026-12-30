import sys,time,json,subprocess,resource
from pathlib import Path
from random import Random
from .contour import *
from .contour_host import history,KINDS,questions
from .contour_batch import batch
from .graph import Program

def deploy(programs,words):
    src=Path(__file__).with_name('graph.py').read_text().split('if __name__')[0]
    cmd=src+"""
graphs,words=json.load(sys.stdin)
def score(raw):
    p=Program.load(raw)
    return [p.run(x+[0])[-1] for x in words]
print(json.dumps([score(raw) for raw in graphs]))
"""
    return json.loads(subprocess.run([sys.executable,'-I','-S','-c',cmd],
            input=json.dumps([programs,words]),text=True,capture_output=True,check=True).stdout)

def cut(raw,donor,t):
    # Break exactly one delayed store for a newly introduced signal.
    channels=sorted(set(leaves(t)))
    new=sorted(set(channels)-set(leaves(donor)))
    i=channels.index(new[0] if new else channels[0])+1
    ob=json.loads(raw)
    loc=next(j for j,n in enumerate(ob['nodes']) if n[:2]==['write',i])
    old=ob['nodes'][loc][2]
    ob['nodes'][loc][2]=next(j for j,n in enumerate(ob['nodes']) if n==['read',i])
    damaged=Program(ob).dump()
    ob=json.loads(damaged)
    ob['nodes'][loc][2]=old
    check(Program(ob).dump()==raw and raw!=damaged)
    return damaged,loc,old

def restart(T,terms,donor,X,Y):
    # Pooled reconstruction, no online state. Recover successively finer
    # column partitions from the observations alone. Ties are intentional.
    m=[0,0]
    B=begin(X[:8],Y[:8],T,terms,m)
    old=classes(X[:8])
    for j in range(8,len(X)):
        new=classes(X[:j+1])
        # A class can split >2 ways if earlier readings happened to collide.
        # Refine by the bits of the next observed input, no label checks yet.
        for bit in range(4):
            q=classes(X[:j]+[[a%2**(bit+1) for a in X[j]]])
            if q!=old:B=split(B,old,q)
            old=q
        check(old==new)
        B=[filter_rows(t,w,X[j:j+1],Y[j:j+1],T,m) for t,w in zip(terms,B)]
    return pick(B,terms,donor),m

def train_blind(T,terms,job,seed):
    # Select an open-loop schedule by actual practice accuracy.
    rng=Random(seed)
    candidates=[[0]*8]+[[rng.randrange(21) for _ in range(8)] for _ in range(3)]
    scores=[]
    for sched in candidates:
        n=0
        for j,k in enumerate(('keep','second','keep','second'),2):
            data,fn,(a,b,_)=job(j,k)
            t,X,Y,*_=acquire(T,terms,(0,a,b),data,fn,sched)
            flip=fit(t,T,X[:16],Y[:16])
            n+=sum((10-u if flip else u)==y for x,y in zip(X[16:],Y[16:]) for u in [eval1(t,x,T)])
        scores.append(n)
    return candidates[np.argmax(scores)],scores

def run(s):
    begin_cpu=time.process_time()
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    cal,job=history(s)
    T,practice=teach(cal,[job(i,k)[:2] for i,k in enumerate(('keep','second'))])
    # Donor has the first table. A failed memory goes to the donor on every arm.
    failed=len(T)!=2 or factors(T) is None
    if failed:
        T=np.array([np.zeros((11,11),int)])
        terms,attempts,cuts=[],0,[]
    else:terms,attempts,cuts=catalog(T)
    record=dict(seed=s,practice=practice,failed=failed,terms=terms,cuts=cuts,attempts=attempts,
        training=time.process_time()-begin_cpu,jobs={})
    sched,scores=train_blind(T,terms,job,s) if not failed else ([0]*8,[])
    record.update(schedule=sched,rewards=scores,prior_cpu=time.process_time()-begin_cpu)
    for k in KINDS:
        data,ask,(a,b,c)=job(9,k)
        donor=(0,a,b)
        z=time.process_time()
        t,X,Y,h,m,N=acquire(T,terms,donor,data,ask)
        online=time.process_time()-z
        check(len(set(map(tuple,X)))==len(X)==32)
        tape=dict(zip(map(tuple,X),Y))
        rep=acquire(T,terms,donor,data,lambda x:tape[tuple(x)])
        check(rep==(t,X,Y,h,m,N))
        blind,Xb,Yb,_,mb,_=acquire(T,terms,donor,data,ask,sched)
        check(Xb[:8]==X[:8] and Yb[:8]==Y[:8])
        short,_=restart(T,[u for u in terms if len(leaves(u))<=4],donor,X[:16],Y[:16])
        trees={'own':t,'blind':blind,'shallow':short,'old':donor}
        cost={}
        for n in (16,32):
            z=time.process_time()
            q,eff=restart(T,terms,donor,X[:n],Y[:n])
            mid=time.process_time()
            r,tests,hits=batch(T,X[:n],Y[:n],donor) if not failed else (donor,0,0)
            cost[n]=[eff,tests,hits,mid-z,time.process_time()-mid]
            trees['restart'+str(n)]=q
            trees['library'+str(n)]=r
        raws={name:compile_graph(w,T) for name,w in trees.items()}
        raws['cut'],loc,old=cut(raws['own'],donor,t)
        inputs=questions(s,9)
        expected=list(map(ask,inputs))
        programs=list(dict.fromkeys(raws.values()))
        answers=dict(zip(programs,deploy(programs,X+Xb+inputs)))
        arms={}
        crossing={}
        for name,raw in raws.items():
            vals=answers[raw]
            if name!='cut':
                check(vals==[eval1(trees[name],x,T) for x in X+Xb+inputs])
            scores=[]
            for n in (16,32):
                if name.endswith(str(48-n)):
                    scores.append(None)
                    continue
                l=32 if name=='blind' else 0
                y=Yb if l else Y
                # True fresh output fits on both arms, including after the lesion.
                best=max((False,True),key=lambda flip:sum((10-u if flip else u)==v for u,v in zip(vals[l:l+n],y[:n])))
                correct=sum((10-u if best else u)==v for u,v in zip(vals[64:],expected))
                scores.append([int(best),correct])
            arms[name]=scores
            if name in ('own','blind'):
                # Cross reader and buyer, diagnostic only.
                i,labels=(32,Yb) if name=='own' else (0,Y)
                best=max((False,True),key=lambda flip:sum((10-u if flip else u)==v for u,v in zip(vals[i:i+16],labels)))
                crossing[name]=[int(best),sum((10-u if best else u)==v for u,v in zip(vals[64:],expected))]
        crossing['union']=len(set(map(tuple,X[:16]+Xb[:16])))
        record['jobs'][k]=dict(trees=trees,arms=arms,cross=crossing,cut=[loc,old],labels=Y,trace=h,count=N,
             online=online,work=m,blind_work=mb,cost=cost,VMs=len(programs))
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(parent=time.process_time()-begin_cpu,child=r.ru_utime+r.ru_stime-before.ru_utime-before.ru_stime)
    return record

if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir()
    for s in range(*map(int,sys.argv[2:])):
        row=run(s)
        with (folder/f'{s}.json').open('x') as out:print(json.dumps(row,separators=(',',':')),file=out)
        print(s,row['failed'],[v['arms']['own'][0][1] for v in row['jobs'].values()],flush=True)
