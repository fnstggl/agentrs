"""Check graph routing, refit, isolate deployments and grade; never imported by learner."""
from pathlib import Path
from collections import defaultdict
import json,subprocess,sys,time
import numpy as np
from .worlds.pairing import problem
from .pairing import fit
from .graph import Program

def ids(c):
    _,left,right=c
    return (np.array(left)[:,None]*(1+max(right))+np.array(right)).ravel()

def solve(c,x,y):
    # Majority with ties high. Separate implementation from the graph fitter.
    total=defaultdict(int)
    for j,v in zip(x,y,strict=True):
        total[c[j]]+=1 if v else -1
    return np.array([int(total[i]>=0) for i in c])

def deploy(programs):
    isolated="""import sys,runpy,json
P=runpy.run_path(sys.argv[1])['Program']
for line in sys.stdin:
 print(json.dumps(P.load(line).run(list(range(256)))))
"""
    r=subprocess.run([sys.executable,'-I','-B','-S','-c',isolated,str(Path(__file__).with_name('graph.py'))],
                     input=''.join(z.dump()+'\n' for z in programs),text=True,capture_output=True,check=True)
    return [np.array(json.loads(line)) for line in r.stdout.splitlines()]

def same(a,b):
    return bool(np.array_equal(np.equal.outer(a,a),np.equal.outer(b,b)))

def check(row):
    seed,i=row['seed'],row['i']
    (a,b,sale,q,other),truth,(kind,u,v)=problem(seed,i)
    live=row['arms']['live']
    assert len({ar['snap'] for ar in row['arms'].values()})==1
    result=dict(seed=seed,i=i,kind=kind,work_ns=row['work_ns'],possible=row['possible'],peak_kb=row['peak_kb'],
                stored_bytes=row['stored_bytes'],quality={},single={},actions={})
    jobs=[]
    def grade(key,c,x,y,graph=None):
        pred=solve(c,x,y)
        result['quality'][key]=[int((pred[j]==truth[j]).sum()) for j in (q,other)]
        if graph is not None:
            assert graph.run(list(range(256)))==c.tolist()
            jobs.append((fit(graph,x,y),pred))
        return pred
    for name,arm in row['arms'].items():
        x,y=arm['x'],arm['y']
        assert len(set(x))==len(x)==32 and set(x)<=set(sale)
        assert np.array_equal(truth[x],y) and x[:8]==sale[:8].tolist()
        assert x[8:16]==[t[0] for t in arm['trace']]
        assert x[16:]==[j for j in sale if j not in x[:16]][:16]
        c=ids(arm['k'])
        for n in [16,32]:
            grade(name+str(n),c,x[:n],y[:n],Program.load(arm['g']))
        result['actions'][name]=x[8:16]
        if name!='live':
            continue
        assert live['k']==live['batch']==live['reuse16']
        result['covered']=all(any(same(attribute,observed) for observed in
            [np.zeros(16),*cuts,*(2*left+right for left in cuts for right in cuts)]) for attribute,cuts in
            [(u,np.unique(a,axis=0)),(v,np.unique(b,axis=0))])
        result['right_roles']=same(u,arm['k'][1]) and same(v,arm['k'][2])
        result['changed']=arm['k']!=arm['freeze8']
        diff=Program.load(arm['cut'])
        cut=np.array(diff.run(list(range(256))))
        assert arm['g']==arm['restore']
        result['cut_changed']=bool(np.any(cut!=c))
        for n in (16,32):
            t=str(n)
            grade('cut'+t,cut,x[:n],y[:n],diff)
            grade('restore'+t,c,x[:n],y[:n],Program.load(arm['restore']))
            grade('local'+t,np.arange(256),x[:n],y[:n])
            for k in ('map','draw','replay','freeze8','flat','library','reuse'):
                key=k+t
                grade(key,ids(arm[key if k in ('reuse','flat','library') else k]),x[:n],y[:n])
        grade('split',c,x[16:],y[16:])
        early=ids(arm['before'])
        p=grade('before15',early,x[:15],y[:15])
        r=grade('before16',early,x[:16],y[:16])
        result['single']=dict(help=int(((p[q]!=truth[q])&(r[q]==truth[q])).sum()),
                              hurt=int(((p[q]==truth[q])&(r[q]!=truth[q])).sum()),
                              reachable=int((early[q]==early[x[15]]).sum()))
    outputs=deploy([z for z,v in jobs])
    for (_,v),out in zip(jobs,outputs,strict=True):
        assert np.array_equal(v,out)
    result['checked']=len(jobs)
    return result

if __name__=='__main__':
    for name in sorted(sys.argv[1:]):
        for line in Path(name).read_text().splitlines():
            print(json.dumps(check(json.loads(line)),separators=(',',':')),flush=True)
