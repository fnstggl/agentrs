import sys,json,subprocess,time,resource
import numpy as np
from lab.merge_live import train,practice,propose,live,rank,emit,inputs,predict,Counter,hashlib
from .host import ALL,task

def cpu():
    return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])

def sha(s):return hashlib.sha256(s.encode()).hexdigest()

def exact(seen):
    data=str(len(seen))+' '+' '.join(f'{i} {y}' for i,y in seen)
    raw=subprocess.check_output(['timing/exact'],input=data,text=True)
    return [json.loads(z) for z in raw.splitlines()]

def convert(t):
    return tuple(map(convert,t)) if isinstance(t,list) else t

def runtime(progs,seen):
    wire={sha(p):p for p in progs.values()}
    data=json.dumps([seen,list(wire.values())])
    v=subprocess.check_output([sys.executable,'-B','-m','timing.verify'],input=data,text=True)
    got=dict(zip(wire,map(json.loads,v.splitlines()),strict=True))
    return {name:got[sha(p)] for name,p in progs.items()}

def split(seed,pre):
    ids=np.random.default_rng(seed+55555).permutation(np.setdiff1d(np.arange(4096),[i for i,_ in pre]))
    return ids[:256].reshape(8,32).tolist(),ids[256:272].tolist(),ids[-1024:]

def trial(seed,kind,net,policies):
    t=cpu()
    pre,Y=task(seed,kind)
    offers,tail,ask=split(seed,pre)
    later=[(j,int(Y[j])) for j in tail]
    out=dict(seed=seed,kind=kind,start=pre,later=later,buy={},cost={})
    graphs={};records={}
    for name in ['live','blind','sever']:
        calls=[]
        def meter(f):
            j=f['row']
            assert j in offers[len(calls)] and len(f['rivals'])
            calls.append(dict(f))
            return int(Y[j])
        z=cpu()
        seen,g,states,bill=live(pre,offers,net,policies,name,meter)
        assert len(calls)==8 and len(set(i for i,y in seen))==16
        out['cost'][name]=[cpu()-z,bill]
        out['buy'][name]=dict(stages=states,rows=seen[8:],active=sum(not x['passive'] for x in calls),
                              receipts=calls if name=='live' else sha(json.dumps(calls)))
        graphs[name]=g
        records[name]=seen
    root=graphs['live']
    graphs['initial']=out['buy']['live']['stages'][0]['best']
    out['graphs']=graphs.copy()
    programs={k:emit(g) for k,g in graphs.items()}
    programs['cut']=emit(root,True)
    programs['restore']=emit(root)
    assert programs['restore']==programs['live']
    out['changed']=programs['live']!=programs['initial'] and programs['live']!=programs['cut']
    for n in (16,32):
        seen=records['live']+([] if n==16 else later)
        scores=out[str(n)]={}
        z=cpu()
        candidates=exact(seen)
        out['cost']['full'+str(n)]=[cpu()-z,[q[1:] for q in candidates]]
        pool={k:p for k,p in programs.items() if k not in ('blind','sever')}
        for title,r in zip(('four','five','full'),candidates):
            out['graphs'][title+str(n)]=r[0]
            pool[title]=emit(convert(r[0]))
        for name,w,rule in [('restart',80,'learned'),('simple',160,'correlation'),('narrow',24,'learned')]:
            z=cpu()
            bill=Counter()
            plans=propose(seen,net,w,bill,rule)
            g=rank(plans,seen,bill)[0][0]
            out['cost'][name+str(n)]=[cpu()-z,bill]
            out['graphs'][name+str(n)]=g
            pool[name]=emit(g)
        # Record both cold refit only and a more permissive rebuild.
        if n==16:locked={a+'_lock':pool[a] for a in ('full','restart','five')}
        else:pool.update(locked)
        z=cpu()
        graded=runtime(pool,seen)
        for name in ('blind','sever'):
            lookup=records[name]+([] if n==16 else later)
            pool[name]=programs[name]
            if lookup==seen and pool[name]==programs['live']:
                graded[name]=graded['live']
            else:graded.update(runtime({name:pool[name]},lookup))
        out['cost']['refit'+str(n)]=cpu()-z
        for a,(head,vals) in graded.items():
            vals=np.array(vals)
            scores[a]=dict(head=head,correct=int(sum(Y[ask]==vals[ask])),all=int(sum(Y==vals)),
                           vm=sha(pool[a])[:20],output=sha(json.dumps(vals.tolist()))[:20])
        assert scores['live']==scores['restore']
    out['total']=cpu()-t
    out['rss_kib']=max(resource.getrusage(who).ru_maxrss for who in (0,-1))
    return out

def history(h,n):
    t=cpu()
    net,loss=train(h)
    policies=practice(h+22222)
    print(json.dumps(dict(history=h,cpu=cpu()-t,steps=len(loss),
                          practice_sha=hashlib.sha256(b''.join(x.tobytes() for x in net)).hexdigest(),
                          initial=float(np.mean(loss[:30])),final=float(np.mean(loss[-30:])))),flush=True)
    for j in range(n):
        for k in ['keep','reverse','reroute','mixed','double','join','delay','nested']:
            print(json.dumps(trial(100*h+j,k,net,policies),separators=(',',':')),flush=True)

if __name__=='__main__':history(*map(int,sys.argv[1:]))
