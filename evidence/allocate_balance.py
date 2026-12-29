"""Equal search for even label spending. The counterfactual use of answers stays in the judge."""
from allocate_live import *
from audit_allocate import read,stat


def repeat(i,observed):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks,targets,_=worlds(ORIGIN_ALLOC,i)
    m=Motifs.empty()
    for x,y in tasks:
        m,_=m.observe(bank,x,y)
    trained=time.process_time()
    rs=[]
    for (x,y),rec in zip(targets,observed['rows']):
        p=F.Explore(axis,carry=True,routing=Repair(m,True),exporter=Quantiles(),inquire=Ask('product'))
        h=host(x,y)
        a,tr,work=r.E.research_episode(bank,h,3,None,policy=p)
        ref=rec.get('extension',rec)
        assert work['fits']==280192 and len(h.y)==11
        assert [q['row'] for q in tr]==ref['ids'][:3]
        assert [[q['forecast'],q['alternative'],q['error']] for q in tr]==ref['trace'][:3]
        def grade_(obj,X,Y):
            reset=A.Host(X.clone(),Y.clone(),x[:0],None)
            return float((r.E.deploy(obj,reset,None,None,x[56:])-y[56:]).square().mean())
        for k in (1,2):
            assert grade_(tr[k]['before'],h.X[:8+k],h.y[:8+k])==ref['loss'][k]
        # The alternate allocation terminates here with an actual screen at 11.
        end=grade_(a,h.X,h.y)
        # Independent judge only. How well does the 9-label structure work
        # on ALL of the original arm's paid data after a fresh affine refit?
        order=list(range(8))+[8+j for j in ref['ids']]
        held=grade_(tr[1]['before'],x[order],y[order])
        rs.append(dict(ids=ref['ids'][:3],loss11=end,held9at12=held,fits=work['fits']))
    return dict(i=i,seed=ORIGIN_ALLOC+3000*i,rows=rs,practice_cpu=trained-t,cpu=time.process_time()-trained)


def report(src,extra,lock):
    from audit_allocate import recover
    path,choices,_=recover(src,lock)
    assert len(src)==len(extra)==16
    for a,b in zip(src,extra):
        assert (a['i'],a['seed'])==(b['i'],b['seed']) and len(b['rows'])==4
        for v,u in zip(a['rows'],b['rows']):
            assert u['ids']==v.get('extension',v)['ids'][:3] and u['fits']==280192
            assert min(u['loss11'],u['held9at12'])>=0
    def array(key):
        return np.asarray([[q[key] for q in h['rows']] for h in extra])
    held,end=array('held9at12'),array('loss11')
    even=(end+path[:,:,2])/2
    def estimate(x):
        return stat(x.mean(1))
    y9,y12=path[:,:,1],path[:,:,4]
    return dict(even=float(even.mean()),held=float(held.mean()),at11=float(end.mean()),
                over_even={k:estimate(even-np.where(mask,y12,y9)) for k,mask in choices.items()},
                random_over_even=estimate(even-(y12+y9)/2),
                extra_search_11=estimate(path[:,:,3]-end),
                fixed_update=estimate(y9-held),reconsider=estimate(held-y12),
                total=estimate(y9-y12),fits_each=2*280192+2*144096,
                diagnostic_fits=64*280192,practice_cpu=sum(q['practice_cpu'] for q in extra),
                cpu=sum(q['cpu'] for q in extra))


if __name__=='__main__':
    src=read([BASE/'allocate.jsonl'])
    if sys.argv[1]=='read':
        print(json.dumps(report(src,read([BASE/'balanced_rows.jsonl']),
                                json.loads((BASE/'allocate_lock.json').read_text())),indent=1,allow_nan=False))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(repeat(i,src[i]),allow_nan=False),flush=True)
