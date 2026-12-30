"""Reserve some of the 16 full trajectories for active challenges.
All environments are development simulations. All controls get the same alphabet.
"""
import random,sys,json,time,hashlib
from pathlib import Path
from .check import samples,answer
from .proof import compare,oracle_control
from lab.delayed_challenge import unobserved
from lab.delayed_residual import infer,emit
from lab.graph import check,Program
from subprocess import run

ROOT=Path(__file__).resolve().parent
KINDS=[(1,2,1),(1,1,-1),(1,3,0),(1,1,1),(1,0,0)]
ZERO=([tuple(i%2 for i in range(8))],None)

def fresh(raw,rows):
    child="""import json,sys,runpy
P=runpy.run_path(sys.argv[1])['Program']
raw,data=json.load(sys.stdin)
vm=P.load(raw)
scores=[sum(int((h>>z&1)!=y) for a,b in data for z,y in zip(vm.run(a),b)) for h in (2,1,0,3)]
print(json.dumps([(2,1,0,3)[scores.index(min(scores))],min(scores)]))
"""
    r=run([sys.executable,'-I','-S','-c',child,str(ROOT.parent/'lab'/'graph.py')],
          input=json.dumps([raw,rows]),text=True,capture_output=True,check=True)
    return json.loads(r.stdout)

def learner(ops,data,future,request):
    costs=[]
    def search():
        m,w=infer(data,ops,8,cap=2)
        costs.append(dict(w))
        return m
    log=[]
    m=search()
    for x in future:
        probe=unobserved(m,data) if m else None
        if probe:
            p,pre,i,alternative=probe
            check(len(p)<=len(x))
            x=p+x[len(p):]
            log.append([p,pre,i])
        else:
            log.append(None)
        y=request(x)
        if probe and y[:len(p)]==pre[1]:m=alternative
        data.append((x,y))
        if not m or Program.load(emit(m)).run(x)!=y:m=search()
    return m or ZERO,log,costs

def one(s,w,ops):
    start=time.process_time()
    passive=list(samples(s,w,32,24))
    data=passive[:12]
    m,log,bill=learner(ops,data,[x for x,y in passive[12:16]],lambda x:answer(x,w))
    live=time.process_time()-start
    a=time.process_time()
    cold,cost=infer(data,ops,8,cap=2)
    tc=time.process_time()-a
    manual,_=infer(data,[6],8,cap=2)
    check(manual==cold)
    fixed=oracle_control(data)
    blind,_=infer(passive[:16],ops,8,cap=2)
    extended=data+passive[16:]
    full,_=infer(extended,ops,8,cap=2)
    out={}
    for arm,model in dict(live=m,cold=cold or ZERO,passive=blind or ZERO,full=full or ZERO).items():
        raw=emit(model)
        result,_=compare(raw,w)
        out[arm]=dict(exact=result is None,witness=result,sha=hashlib.sha256(raw.encode()).hexdigest())
    raw=emit(m)
    cuts=[compare(emit(m,j),w)[0] for j in range(len(m[0])-1)]
    fits=[fresh(raw,rows) for rows in (data,extended)]
    check(emit(m)==raw)
    return dict(seed=s,weights=w,model=m,probes=log,cost=bill,coldcost=cost,cpu=[live,tc],fixed=fixed,arms=out,cut=cuts,refit=fits)

if __name__=='__main__':
    ops=json.loads(Path('counts2/fresh/192860_parity.json').read_text())['acquired']
    for seed in range(572080,572096):
        for w in KINDS:print(json.dumps(one(seed,w,ops),separators=(',',':')),flush=True)
