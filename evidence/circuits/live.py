import numpy as np
from .bench import X,D,initial,source
from .laws import learn
from lab.circuit_induce import catalogue,value
from lab.circuit_active import options,cause,inverse,compile_vm,Program
from lab.circuit_search import fit
import json,sys,subprocess,time

def choose(v,y):
    a,b=fit(v,y)
    return float(a),float(b)

def deploy(programs):
    script="""import json,sys
from lab.graph import Program
print(json.dumps([Program.load(q).run(list(range(1024))) for q in json.load(sys.stdin)]))"""
    p=subprocess.run([sys.executable,'-B','-c',script],input=json.dumps(programs),text=True,capture_output=True,check=True)
    return np.asarray(json.loads(p.stdout))/1e7

def trial(h,side,common):
    lib,trees,table,forms=common
    target,Y=source(h)[side]
    ids=initial(h)
    receipts=[]
    def buy(i,pre):
        assert i not in ids
        receipts.append(dict(i=i,**pre))
        return float(Y[i])
    y=Y[ids].tolist()
    t0=time.process_time()
    H,w=cause(*common,X,ids,y,buy)
    cost=time.process_time()-t0
    out=dict(seed=h,side=side,ids=ids,reports=y,receipts=receipts,work=w,cpu=cost,hypotheses=len(H))
    if not H:return out
    t=H[0]
    more=np.random.default_rng(h+300).permutation(np.setdiff1d(np.arange(len(X)),ids))
    allids=ids+more[:16].tolist()
    ask=more[16:]
    out.update(tree=t,more=more[:16].tolist(),later=Y[more[:16]].tolist())
    programs=[compile_vm(lib,t,D,q) for q in (False,True,False)]
    assert programs[0]==programs[2]
    data=deploy(programs)
    assert np.max(abs(data[0]-value(lib,t,X)))<=5.01e-8 and np.array_equal(data[0],data[2])
    for n in (16,32):
        index=allids[:n]
        t0=time.process_time()
        fresh,alt=inverse(lib,trees,table,forms,X,index,Y[index])
        sec=time.process_time()-t0
        def score(v):
            a,b=choose(v[index],Y[index])
            err=np.abs((a*v+b-Y)/(Y[-1]-Y[0]))
            return dict(head=[a,b],worst=float(err.max()),within=float((err[ask]<.01).mean()),mae=float(err[ask].mean()))
        out[str(n)]=dict(cold=len(fresh),restart=score(deploy([compile_vm(lib,fresh[0],D)])[0]) if fresh else None,work=alt,cpu=sec,live=score(data[0]),cut=score(data[1]),restored=score(data[2]))
    return out

def pilot():
    lib,_=learn()
    common=(lib,*catalogue(lib,D),options(D))
    for seed in range(133,141):
        for side in range(2):
            print(json.dumps(trial(seed,side,common)),flush=True)
if __name__=='__main__':pilot()
