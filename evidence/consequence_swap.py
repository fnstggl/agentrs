"""Retrospective factorial intervention on the actual signed programs."""
from consequence_study import *
import itertools


def swap(old,new,mask):
    # Three independently executable parts. The gate's parameters are shared
    # wherever the second instruction occurs in either version of the tree.
    wiring,signs,parameters=[new if mask & (1<<k) else old for k in range(3)]
    assert torch.equal(old.ops[0].op.weights,new.ops[0].op.weights)
    assert old.ridge==new.ridge
    ops=tuple(F.CV.Oriented(p.op,s.sign) for p,s in zip(parameters.ops,signs.ops))
    return F.C.Program(wiring.tree,ops,old.ridge)


def replay(block):
    t=time.process_time()
    i=block['i']
    bank,direction=load(CACHE,ORIGIN,i)
    rows=[]
    for (x,y),record in zip(recipients_fresh(i),block['rows']):
        # Intervene downstream from the logged purchase. Nothing to optimize.
        policy=F.Explore(direction,force=(record['live'],),screen_once=True)
        h=host(x,y)
        new,tr,s=r.E.research_episode(bank,h,1,None,policy=policy)
        old=tr[0]['before']
        assert s['fits']==69600 and len(h.y)==9
        assert (new.tree!=old.tree)==record['revision']['new_tree']
        for j,k in enumerate(('forecast','alternative','error')):
            assert abs(tr[0][k]-record['revision']['forecast'][j])<1.e-6
        arms=[swap(old,new,m) for m in range(8)]
        def run(p):
            return r.E.deploy(p,h,None,None,x[56:])
        vals=[run(p) for p in arms]
        assert torch.equal(vals[-1],run(new)) and torch.equal(vals[0],run(old))
        loss=[float((v-y[56:]).square().mean()) for v in vals]
        assert abs(loss[0]-record['revision']['old_mse'])<1.e-6
        assert abs(loss[-1]-record['actual'])<1.e-6
        rows.append(dict(j=record['j'],loss=loss,changed=[not torch.equal(vals[7],vals[7^k]) for k in (1,2,4)]))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


def combine(data):
    assert [b['i'] for b in data]==list(range(16))
    rows=[r for b in data for r in b['rows']]
    a=np.array([r['loss'] for r in rows])
    assert a.shape==(64,8)
    attribution=np.zeros((64,3))
    for order in itertools.permutations(range(3)):
        idx=0
        for k in order:
            attribution[:,k]+=(a[:,idx]-a[:,idx+(1<<k)])/6
            idx+=1<<k
    np.testing.assert_allclose(attribution.sum(1),a[:,0]-a[:,7],atol=1.e-9)
    ci=lambda v:paired(v.reshape(16,4).mean(1))
    out=dict(cpu=sum(b['cpu'] for b in data),loss=a.mean(0).tolist(),total=ci(a[:,0]-a[:,7]))
    for j,name in enumerate(('wiring','sign','boundary')):
        drop=a[:,7^(1<<j)]-a[:,7]
        out[name]=dict(changed=sum(r['changed'][j] for r in rows),
                       wins=int((drop>1.e-7).sum()),losses=int((drop< -1.e-7).sum()),
                       alone=ci(a[:,0]-a[:,1<<j]),drop=ci(drop),attribution=ci(attribution[:,j]))
    return out


if __name__=='__main__':
    data=[json.loads(l) for f in sys.argv[1:] for l in Path(f).read_text().splitlines()]
    result=[replay(b) for b in data]
    print(json.dumps(dict(summary=combine(result),records=result),indent=1))
