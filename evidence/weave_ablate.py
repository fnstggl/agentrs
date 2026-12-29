"""Reconstruct the cause of the restart gap on public development rows."""
from weave_trial import *
from audit_weave import read,verify,Path
from swm2.v3gpu.rescue import rescue


def ablate(i,h,reset):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN_W,i)
    _,problems,_=environments(ORIGIN_W,i)
    m=Routing(torch.tensor(h['counts']['live']))
    rows=[]
    for j,(row,(x,y)) in enumerate(zip(h['rows'],problems)):
        locked=row['live']
        ids=locked['ids']
        out={}
        for name in ('cut','shuffle','rescue','shuffle_rescue'):
            shuffled=name.startswith('shuffle')
            if shuffled:
                # Scratch method with the 12 purchased examples and the same
                # unlabelled offers. Start over from eight randomly chosen rows.
                rng=np.random.default_rng(3211+10*i+j)
                order=list(map(int,rng.permutation(list(range(8))+[8+k for k in ids])))
                order.extend([k for k in range(8,56) if k-8 not in ids])
                order.extend(range(56,len(y)))
                b=host(x[order],y[order])
                forced=(0,1,2,3)
            else:
                b=host(x,y)
                forced=()
            p=F.Explore(axis,carry=name=='shuffle',inquire=Ask('product'),routing=m,exporter=Quantiles(),
                        force=forced,retain=rescue if name.endswith('rescue') else None)
            art,tr,s=r.E.research_episode(bank,b,4,None,policy=p)
            assert s['fits']==143200
            if not shuffled:
                assert [a['row'] for a in tr]==ids
                assert [[a['forecast'],a['alternative'],a['error']] for a in tr]==locked['trace']
            fresh=A.Host(b.X,b.y,x[:0],None)
            out[name]=float((r.E.deploy(art,fresh,None,None,x[56:])-y[56:]).square().mean())
        out['live']=locked['loss'][-1]
        assert out['cut']==reset['rows'][j]['fresh']
        rows.append(out)
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    base=Path(__file__).parent
    data=read(sorted(base.glob('weave_?.jsonl')))
    verify(data,read([base/'weave_banks.jsonl']))
    reset=read(sorted(base.glob('resetw_?.jsonl')))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(ablate(i,data[i],reset[i]),allow_nan=False),flush=True)
