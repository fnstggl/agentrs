"""G2: development only. Run with python -m lab.pressure_run FOLDER START END."""
import json,resource,sys,time,subprocess,hashlib
from random import Random
from pathlib import Path
import numpy as np
from .pressure_live import batch,library,rollout,proposals
from .pressure_host import instrument,setup,test
from .pressure_proof import counter,minimal
from .chamber import check,PLAIN,say,vm,responses
from .graph import Program

KINDS=('confirm','retry','basic','keep','reverse')

def deploy(programs,words):
    # Clean interpreter has graph VM and numerical inputs only.
    src=Path(__file__).with_name('graph.py').read_text().split('if __name__')[0]
    code=src+"""
programs,words=json.load(sys.stdin)
def forward(s):
    p=Program.load(s)
    return [p.run([j for v in w for j in (v%256,v//256)])[1::2] for w in words]
print(json.dumps([forward(s) for s in programs]))
"""
    check(all(0<=a<65536 for w in words for a in w))
    return json.loads(subprocess.run([sys.executable,'-I','-S','-c',code],text=True,capture_output=True,
                                     check=True,input=json.dumps([programs,words])).stdout)

def choose_script(seed):
    # A trained fixed strategy without feedback on the recipient.
    # Earlier practice is confined to ordinary pairs of pressures.
    b,f,_,_=instrument(seed+900000,'train')
    r=Random(seed+200000)
    U=test(seed+800000,8)
    ref=np.array(list(map(f,U)))
    choices=[[0]*8]+[[r.randrange(32) for _ in range(8)] for _ in range(3)]
    results=[]
    for sc in choices:
        a,x,y,ev,w=rollout(seed+900000,b,f,setup(seed+900000),script=sc,challenge=False)
        results.append(int((say(a,U)+responses([b],U)[0]==ref).sum()))
    return choices[int(np.argmax(results))],results

def cut(m):
    G,j,(g,b)=m
    if j<0 or len(g)<3:return m,None
    # Earliest edge entering a newly created state. Redirect to the oldest same-output state;
    # restoration uses just the emitted token.
    a,u=next((i,e) for i in range(2) for e,v in enumerate(g[i]) if v>=2)
    def replace(table,v):
        return tuple(tuple(v if (r,c)==(a,u) else q for c,q in enumerate(row)) for r,row in enumerate(table))
    # Keep the next emitted bit unchanged, breaking only future memory.
    target=next((t for t in range(g[a][u]) if b[t]==b[g[a][u]]),None)
    if target is None:return m,None
    gg=replace(g,target)
    check(replace(gg,g[a][u])==g)
    return (G,j,(gg,b)),[a,u,g[a][u],target]

def fit(p,y):
    return [int(np.bincount(y[p==j],minlength=5).argmax()) if (p==j).any() else j for j in range(5)]

def block(seed,kind,script):
    b,fn,G,j=instrument(seed,kind)
    first=setup(seed)
    started=time.process_time()
    a,X,Y,ev,work=rollout(seed,b,fn,first)
    online=time.process_time()-started
    U=test(seed+100000,16)
    XT=X+U
    YT=Y+list(map(fn,U))
    check(len(set(map(tuple,XT)))==32)
    # Chronological regeneration from the transcript as a reproducibility control.
    labels=dict(zip(map(tuple,X),Y))
    rep=rollout(seed,b,lambda w:labels[tuple(w)],first)
    check(rep==(a,X,Y,ev,work))
    ab,Xb,Yb,bev,bw=rollout(seed,b,fn,first,script=script,challenge=False)
    na,Xn,Yn,nev,nw=rollout(seed,b,fn,first,construct=False)
    check(X[:8]==Xb[:8]==Xn[:8] and Y[:8]==Yb[:8]==Yn[:8])
    # Control sequences with several full cycles exercise the memory
    # distinction more often than free motion. Secondary score only.
    from .chamber import wordbank
    stress=wordbank(seed+700000,17)[:12]
    models={'live':a,'blind':ab,'pool':na,'donor':((),-1,PLAIN)}
    models['cut'],edge=cut(a)
    cost={}
    allowance=max(50000,sum(t[3]+t[7][2] for t in ev))
    for n in (16,32):
        z=time.process_time()
        r,c,k=batch(b,XT[:n],YT[:n],allowance,5)
        y=time.process_time()
        short,sc,sk=batch(b,XT[:n],YT[:n],allowance,3)
        w=time.process_time()
        f,g=library(b,XT[:n],YT[:n])
        cost[n]=[c,k,sc,sk,g,y-z,w-y,time.process_time()-w]
        models['restart'+str(n)]=r
        models['short'+str(n)]=short if sk else f
        models['fixed'+str(n)]=f
    # Fit from scratch at each cap, including independent cut and crossed fits.
    V=test(seed+300000,12)
    check(not set(map(tuple,V))&set(map(tuple,XT+Xb+Xn)))
    check(not set(map(tuple,stress))&set(map(tuple,XT+Xb+Xn+V)))
    key=lambda model:vm(b,model)
    raw={name:key(m) for name,m in models.items()}
    prog=list(dict.fromkeys(raw.values()))
    # Batch the VM check over distinct programs, fitted and grading rows.
    unique=list(dict.fromkeys(map(tuple,XT+Xb+Xn+V+stress)))
    values=dict(zip(prog,deploy(prog,unique)))
    W=np.array(unique)
    ref={tuple(x):fn(x) for x in unique}
    F=np.array([ref[tuple(x)] for x in V])
    score={}
    bills={}
    table={}
    def readings(p,words):
        return np.asarray([p[tuple(w)] for w in words])
    for name,model in models.items():
        expected=say(model,W)+responses([b],W)[0]
        check(np.array_equal(values[raw[name]],expected))
        out=dict(zip(unique,values[raw[name]]))
        table[name]=out
        score[name]={}
        for n in (16,32):
            if name.endswith(str(48-n)):continue
            words=(Xb+U if name=='blind' else Xn+U if name=='pool' else XT)[:n]
            check(len(set(map(tuple,words)))==n)
            head=fit(readings(out,words),readings(ref,words))
            p=np.array(head)[readings(out,V)]
            score[name][n]=[int((p==F).sum()),head,int((np.array(head)[readings(out,stress)]==readings(ref,stress)).sum())]
        bills[name]=[len(raw[name]),hashlib.sha256(raw[name].encode()).hexdigest()]
    # Causal test on actual stored transition token, no alternate head tuning.
    left,right=map(lambda n:json.loads(raw[n]),('live','cut'))
    if edge:
        i,e,v,t=edge
        loc=[u for u,(l,r) in enumerate(zip(left['nodes'],right['nodes'])) if l!=r]
        check(len(loc)==1)
        node=right['nodes'][loc[0]]
        check(node[0]=='gather' and node[2][3*i+e]==t)
        node[2][3*i+e]=v
        check(Program(right).dump()==raw['live'])
    swap={}
    for arm,words in [('live',Xb),('blind',X)]:
        out=table[arm]
        h=fit(readings(out,words),readings(ref,words))
        swap[arm]=int((np.array(h)[readings(out,V)]==F).sum())
    swap['union']=len(set(map(tuple,X+Xb)))
    proofs={}
    for name,results in score.items():
        cache={}
        for n,(_,head,_) in results.items():
            if tuple(head) not in cache:
                witness=counter(G[1:],j-1,kind,models[name],head,b)
                if witness:
                    guess=deploy([raw[name]],[witness])[0][0]
                    check([head[v] for v in guess]!=fn(witness))
                cache[tuple(head)]=witness
            proofs[name if len(results)==1 or n==16 else name+'32']=cache[tuple(head)]
    dtype=lambda x: ''.join(str(i) for row in x for i in row)
    return dict(programs=models,edge=edge,files=bills,deployments=len(prog),models=score,proofs=proofs,
                complexity=minimal(G[1:],j-1,kind),swap=swap,events=ev,work=work,commands=X[8:],
                calibration=dtype(Y[:8]),labels=dtype(YT[8:]),blind_work=bw,pool_work=nw,blind_choices=[q[0] for q in bev],
                pool_choices=[q[0] for q in nev],cpu=online,budget=allowance,cost=cost)

def run(seed):
    t=time.process_time()
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    sc,reward=choose_script(seed)
    prior=time.process_time()-t
    jobs={k:block(seed,k,sc) for k in KINDS}
    check(len({jobs[k]['calibration'] for k in KINDS[:3]})==1)
    check(len({str(jobs[k]['commands'][:4]) for k in KINDS[:3]})==1)
    ended=resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(seed=seed,script=sc,reward=reward,prior=prior,jobs=jobs,parent=time.process_time()-t,
                child=ended.ru_stime+ended.ru_utime-child.ru_stime-child.ru_utime)

if __name__=='__main__':
    root=Path(sys.argv[1])
    root.mkdir()
    for seed in range(*map(int,sys.argv[2:])):
        record=run(seed)
        with (root/f'{seed}.json').open('x') as f:print(json.dumps(record,separators=(',',':')),file=f)
        print(seed,record['parent'],record['child'],[record['jobs'][k]['proofs']['live'] for k in KINDS],flush=True)
