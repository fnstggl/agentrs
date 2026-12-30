"""Second and final method preflight. All readers are frozen before scoring."""
from inquire import *
from hashlib import sha256
import subprocess
from time import process_time

def export(g,x,y,intervention='intact'):
    return compile_vm(g,sign_fit(y,run(g,x)),intervention)

def entry(seed,w,h):
    trials=384
    a,b,g,draws=problem(seed)
    def read(x):return run(g,x)
    rec=dict(seed=seed,teacher=g.tolist(),draws=draws,policies={},solvers={})
    systems={}
    for mode in ('live','blind','sever','force','coverage','disagree','passive'):
        t=process_time()
        winner,x,y,log=agent((a[:8],b[:8]),read,a[8:16],seed,w,h,mode,trials)
        systems[mode]=export(winner,x,y)
        rec['policies'][mode]=dict(events=log,cpu=process_time()-t)
        if mode=='live':
            lock=winner
            early=x,y
    x,y=early
    xx,yy=np.vstack([x,a[16:32]]),np.vstack([y,b[16:32]])
    for name in ('cut','sham','restore'):
        systems[name]=export(lock,x,y,name)
    systems['locked32']=export(lock,xx,yy)
    for name in ('identity','reverse','early','uniform','shuffled','pooled','all32','double16','double32','replay','later'):
        t=process_time()
        if name in ('all32','double32','later'):u,v=xx,yy
        elif name=='replay':u,v=np.tile(x,(2,1)),np.tile(y,(2,1))
        else:u,v=x,y
        if name=='reverse':
            u,v=np.vstack((x[:8],x[:7:-1])),np.vstack((y[:8],y[:7:-1]))
        if name in ('identity','reverse','uniform','shuffled'):
            stages=[8,10,12,14,16]
        elif name=='early':stages=[8,16]
        elif name in ('replay','later'):stages=[8,10,12,14,16,20,24,28,32]
        else:stages=[len(u)]
        prior=uniform if name=='uniform' else w[:,::-1] if name=='shuffled' else w
        parent=None
        log=[]
        for j,k in enumerate(stages):
            count=trials if len(stages)>=5 else trials*5//len(stages)
            if name.startswith('double'):count*=2
            parent,meta,c=advance(parent,u[:k],v[:k],seed,j,prior,count)
            log.append([k,parent[0].tolist(),meta[0].tolist(),c.tolist()])
            if name=='identity':
                r=rec['policies']['live']['events'][j]
                assert parent.tolist()==r['beam'] and meta.tolist()==r['fit'] and c.tolist()==r['bill']
        systems[name]=export(parent[0],u,v)
        systems[name+'refit']=export(parent[0],xx,yy) if name!='replay' else systems[name]
        rec['solvers'][name]=dict(events=log,cpu=process_time()-t)
    assert systems['identity']==systems['live']==systems['restore']
    raw=list(dict.fromkeys(systems.values()))
    out=json.loads(subprocess.run([sys.executable,'-IB','../deliberation/fresh.py'],text=True,
        input=json.dumps([raw,a[32:].tolist()]),capture_output=True,check=True).stdout)
    rec['scores']={}
    rec['digest']={}
    rec['deployments']=len(raw)
    for name,program in systems.items():
        correct=np.array(out[raw.index(program)])==b[32:]
        rec['scores'][name]=[int(correct.sum()),int(correct.all(1).sum())]
        rec['digest'][name]=sha256(program.encode()).hexdigest()
    return rec

if __name__=='__main__':
    w=weights()
    h=heads()
    with open(sys.argv[1],'x') as f:
        for i in range(64):
            r=entry(671930+i,w,h)
            print(json.dumps(r,separators=(',',':')),file=f,flush=True)
