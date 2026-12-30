"""Practice, acquisition, fresh refit and clean VM execution. No operator metadata to learner."""
from .quotient import *
from .optics_host import make
import sys,time,resource
from pathlib import Path
import subprocess

def run(raws,inputs):
    src=Path(__file__).with_name('graph.py').read_text().split('if __name__')[0]
    code=src+"""
raws,inputs=json.load(sys.stdin)
def grade(raw):
    p=Program.load(raw)
    return [p.run(w)[0] for w in inputs]
print(json.dumps([grade(raw) for raw in raws]))
"""
    return json.loads(subprocess.run([sys.executable,'-I','-S','-c',code],input=json.dumps([raws,inputs]),
                                     text=True,capture_output=True,check=True).stdout)

def buy(new,old,first,read,mode):
    tape=[]
    rows=[(j,read(j)) for j in first]
    if mode=='blind':schedule=new.blind(rows)
    units=0
    for t in range(24):
        if mode=='blind':
            j=schedule[t]
        else:
            j,fore,bill=(new if mode=='live' else old).next(rows)
            units+=bill
            if mode=='live':
                i,y=zip(*rows)
                support=old.p[(old.p[:,i]==(np.array(y)^y[0])).all(1)]
                # Counts are in coordinates with the blank response subtracted.
                tape.append([j,*fore,len(support),int(support[:,j].sum())])
        check(j not in dict(rows))
        rows.append((j,read(j)))
    return rows,tape,units

def predict(raw,h):
    g=tuple(json.loads(raw))
    w,flip,_=h
    C=counts(g)
    return (((2*C-C[511])@w>=0)^flip).astype(int)

def lower(g,y,mask):
    keys=np.unique(counts(g),axis=0,return_inverse=True)[1].ravel()[mask]
    a=np.bincount(keys,weights=y[mask])
    return int(np.minimum(a,np.bincount(keys)-a).sum())

def ridge(rows):
    ix,y=zip(*rows)
    a=2.*X-1.
    solved=np.linalg.solve(a[list(ix)].T@a[list(ix)]+np.eye(9),a[list(ix)].T@(2*np.array(y)-1))
    return (a@solved>=0).astype(int)

def job(new,old,wrong,first,read,truth,memory):
    t0=time.process_time()
    live,tape,u=buy(new,old,first,read,'live')
    t1=time.process_time()
    blind,_,_=buy(new,old,first,read,'blind')
    t2=time.process_time()
    closed,_,u2=buy(new,old,first,read,'old')
    t3=time.process_time()
    check(blind[:8]==closed[:8]==live[:8])
    graph,rank=new.choose(live[:16])
    static=geometry(meet(*memory))
    swapped=wrong.choose(live[:16])[0]
    fixed_blind=new.choose(blind[:16])[0]
    oldbuy=new.choose(closed[:16])[0]
    # Restart has same learned prior. All costs here are diagnostic.
    scratch=Bank(algebra(memory)[1])
    tapes=[]
    for i in range(8,32):
        a,f,_=scratch.next(live[:i])
        check([a,*f]==tape[i-8][:4])
    t4=time.process_time()
    mask=np.ones(512,dtype=bool)
    for rows in [live,blind,closed]:
        check(len(dict(rows))==32)
        mask[list(dict(rows))]=False
    programs={}
    arm={}
    heads={}
    for n in [16,32]:
        data=live[:n]
        cold=scratch.choose(data)[0]
        if n==16:check(graph==cold)
        choices=dict(live=(graph,data),restart=(cold,data),fixed=(static,data),
                     displaced=(swapped,data),old=(old.choose(data)[0],data),
                     blind=(fixed_blind,blind[:n]),closed=(oldbuy,closed[:n]),
                     replay=(graph,live[:16]*(n//16)))
        arm['ridge',n]=ridge(data)
        for name,(raw,rows) in choices.items():
            h=refit(raw,rows)
            p=emit(raw,h)
            programs[name,n]=p.dump()
            heads[name+str(n)]=[raw,h]
            arm[name,n]=predict(raw,h)
            if name=='live':
                programs['cut',n]=emit(raw,h,True).dump()
                programs['restored',n]=emit(raw,refit(raw,rows)).dump()
                check(programs['restored',n]==p.dump())
    check(Program.load(programs['live',16]).ops[:-1]==Program.load(programs['live',32]).ops[:-1])
    check(programs['live',16]==programs['restart',16])
    check(programs['live',16]==programs['replay',32])
    t5=time.process_time()
    # One independent interpreter per job, no access to source or training.
    unique=list(dict.fromkeys(programs.values()))
    out=dict(zip(unique,run(unique,[[k] for k in range(512)])))
    for key,program in programs.items():
        pred=np.array(out[program])
        if key in arm:check(np.array_equal(pred,arm[key]))
        arm[key]=pred
    check(np.array_equal(arm['live',16],arm['restored',16]))
    check(np.array_equal(arm['live',32],arm['restored',32]))
    # Only here is the full truth used for grading.
    def grade(a):return [int(sum(a[mask]!=truth[mask])),int(sum(a!=truth))]
    scores={k+str(n):grade(a) for (k,n),a in arm.items()}
    exposed=[]
    for i,(_,m,v,e,r,b) in enumerate(tape):
        ans=live[i+8][1]^live[0][1]
        exposed.append(int(r>0 and (b==r if ans==0 else b==0) and (v<m if ans==0 else v>0)))
    g=tuple(json.loads(graph))
    return dict(live=live,blind=blind,closed=closed,tape=tape,exposed=exposed,units=[u,u2],
                cpu=np.diff([t0,t1,t2,t3,t4,t5,time.process_time()]).tolist(),
                denominator=int(mask.sum()),scores=scores,heads=heads,chosen=graph,rank=rank,
                compatible=int((new.p==(truth^truth[0])).all(1).any()),
                bound=[lower(q,truth,mask) for q in [g,tuple(json.loads(static))]],
                vm=len(unique),program_bytes=len(programs['live',32]))

def history(seed):
    start=time.process_time()
    practice,first,cases,perm=make(seed)
    memory,errs,work=learn(practice)
    old,new=map(Bank,algebra(memory))
    def shift(g):return partition(((j<<1)&511)|(j>>8) for j in g)
    wrong=Bank(algebra(tuple(map(shift,memory)))[1])
    prepare=time.process_time()-start
    result={}
    for name,y in cases.items():
        result[name]=job(new,old,wrong,first,lambda j:int(y[j]),y,memory)
    return dict(seed=seed,practice=practice,perm=perm,memory=memory,errors=errs,
                prepare=prepare,work=work,bank_labels=old.size+new.size+wrong.size,jobs=result)

if __name__=='__main__':
    root=Path(sys.argv[1])
    t=time.time()
    for i in range(int(sys.argv[2]),int(sys.argv[3])):
        data=history(i)
        with (root/f'{i}.json').open('x') as f:
            print(json.dumps(data,separators=(',',':')),file=f)
        print(i,round(time.time()-t,3),flush=True)
    print('CPU RSS parent and children',[(r.ru_utime+r.ru_stime,r.ru_maxrss) for r in
          map(resource.getrusage,[resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN])])
