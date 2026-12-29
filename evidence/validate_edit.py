"""Move the second search forward. Acquire a final observation to test the replacement."""
from allocate_balance import *


def arm(bank,p,x,y,ref,control):
    h=host(x,y)
    a,tr,s=r.E.research_episode(bank,h,4,None,policy=p)
    assert len(h.y)==12 and s['fits']==284192 and s['refreshes']==2
    ids=[q['row'] for q in tr]
    assert len(set(ids))==4 and ids[:3]==ref['ids'][:3]
    assert [q['row'] for q in tr[:3]]==control['ids']
    assert torch.equal(h.y[8:],y[8+torch.tensor(ids)])
    for q,t in zip(tr[:3],ref['trace']):
        assert [q['forecast'],q['alternative'],q['error']]==t
    # Judge only. Freeze executable programs from eleven, recompute their
    # affine parameters on twelve. Compare to full reselection in the beam.
    old=tr[3]['before']
    def pred(obj,n):
        cold=A.Host(h.X[:n].clone(),h.y[:n].clone(),x[:0],None)
        return r.E.deploy(obj,cold,None,None,x[56:])
    def mse(v):
        return float(((v-y[56:])**2).mean())
    early,kept,last=pred(old,11),pred(old,12),pred(a,12)
    assert mse(early)==control['loss11']
    return dict(row=ids[-1],forecasts=[tr[3][k] for k in ('forecast','alternative','error')],
                start=mse(early),held=mse(kept),final=mse(last),
                drift=float((kept-last).square().mean()),half=mse((kept+last)/2),
                distinct=len(set(v.tree for v in a.programs)),fits=s['fits'])


def compare(i,source,extra):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks,targets,_=worlds(ORIGIN_ALLOC,i)
    m=Motifs.empty()
    for x,y in tasks:
        m,_=m.observe(bank,x,y)
    t1=time.process_time()
    rows=[]
    assert source['i']==extra['i']==i
    for (x,y),rec,control in zip(targets,source['rows'],extra['rows']):
        ref=rec.get('extension',rec)
        p=F.Explore(axis,carry=True,routing=Repair(m,True),exporter=Quantiles(),
                    inquire=Ask('product'),refresh=3,final_refresh=False)
        live=arm(bank,p,x,y,ref,control)
        forced=tuple(ref['ids'])
        same=live['row']==forced[-1]
        fixed=live if same else arm(bank,replace(p,force=forced),x,y,ref,control)
        assert fixed['row']==forced[-1]
        rows.append(dict(live=live,fixed=fixed,reused=same))
    return dict(i=i,rows=rows,practice_cpu=t1-t,cpu=time.process_time()-t1)


if __name__=='__main__':
    src=read([BASE/'allocate.jsonl'])
    bal=read([BASE/'balanced_rows.jsonl'])
    assert len(src)==len(bal)==16
    for i in map(int,sys.argv[1:]):
        print(json.dumps(compare(i,src[i],bal[i]),allow_nan=False),flush=True)
