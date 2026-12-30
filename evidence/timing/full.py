"""One locked comparison. Retention versus a reconstruction with all the same tools."""
import json,sys,time
from .run import *
from .fork import fork
from lab.alias_graph import alias_space
from lab.merge_live import propose,rank

def pooled(seen,net,bill,mode):
    # No purchase loop. Fresh compiler on the original observations and
    # independently on pooled records. Give the controls the order too.
    old=propose(seen[:8],net,24,bill,mode)
    bank=dict.fromkeys(old)
    bank.update(dict.fromkeys(alias_space(old,seen[:8],bill)))
    new=propose(seen,net,56,bill,mode)
    bank.update(dict.fromkeys(new))
    return rank(list(bank),seen,bill)[0][0]

def one(seed,kind,net,policies):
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
        seen,g,states,bill=fork(pre,offers,net,policies,name,meter)
        assert len(calls)==8 and len(set(i for i,y in seen))==16
        out['cost'][name]=[cpu()-z,bill]
        out['buy'][name]=dict(stages=states,rows=seen[8:],active=sum(not x['passive'] for x in calls),
                              receipts=calls)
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
        for name in ['restart','ordinary','no_growth']:
            z=cpu()
            bill=Counter()
            if name=='no_growth':
                g=rank(propose(seen,net,80,bill),seen,bill)[0][0]
            else:g=pooled(seen,net,bill,'correlation' if name=='ordinary' else 'learned')
            out['cost'][name+str(n)]=[cpu()-z,bill]
            out['graphs'][name+str(n)]=g
            pool[name]=emit(g)
        if n==16:locked={a+'_lock':pool[a] for a in ('full','restart','ordinary','five')}
        else:pool.update(locked)
        z=cpu()
        by={}
        for a in ('blind','sever'):
            pool[a]=programs[a]
            by[a]=records[a]+([] if n==16 else later)
        # One new interpreter per horizon. No state shared across fits.
        jobs={a:[by.get(a,seen),p] for a,p in pool.items()}
        graded=json.loads(subprocess.check_output([sys.executable,'-B','-m','timing.batch'],input=json.dumps(jobs),text=True))
        out['cost']['refit'+str(n)]=cpu()-z
        for a,(head,vals) in graded.items():
            vals=np.array(vals)
            scores[a]=dict(head=head,correct=int(sum(Y[ask]==vals[ask])),all=int(sum(Y==vals)),
                           vm=sha(pool[a]),output=sha(json.dumps(vals.tolist())))
        assert scores['live']==scores['restore']
    out['total']=cpu()-t
    out['rss_kib']=max(resource.getrusage(who).ru_maxrss for who in (0,-1))
    return out

def panel(h):
    t=cpu()
    net,loss=train(h)
    policies=practice(h+22222)
    print(json.dumps(dict(history=h,cpu=cpu()-t,steps=len(loss),
                          practice_sha=hashlib.sha256(b''.join(x.tobytes() for x in net)).hexdigest(),
                          initial=float(np.mean(loss[:30])),final=float(np.mean(loss[-30:])))),flush=True)
    for j in range(2):
        for k in ['keep','reverse','reroute','mixed','double','join','delay','nested']:
            print(json.dumps(one(100*h+j,k,net,policies),separators=(',',':')),flush=True)

if __name__=='__main__':panel(int(sys.argv[1]))
