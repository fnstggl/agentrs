"""After the frozen read, complete the 2x2 using the original purchase IDs."""
from belief_trial import *


def fork(group):
    start=time.process_time()
    i=group['i']
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    for (x,y),r0 in zip(new_problems(i),group['rows']):
        ident=r0['selected']['conditional']
        h=host(x,y)
        arm=F.Explore(axis,carry=True,force=(ident,))
        a,tr,counts=r.E.research_episode(bank,h,1,None,policy=arm)
        assert counts['fits']==131200 and tr[0]['row']==ident
        initial=r.E.deploy(tr[0]['before'],h,None,None,x[56:])
        assert abs(float((initial-y[56:]).square().mean())-r0['held'])<2e-5
        out=r.E.deploy(a,h,None,None,x[56:])
        loss=float((out-y[56:]).square().mean())
        if ident==r0['selected']['product']:
            assert abs(loss-r0['reopened'])<2e-5
        rows.append(loss)
    return dict(i=i,loss=rows,cpu=time.process_time()-start)


def factor(data,ref):
    assert [q['i'] for q in data]==[q['i'] for q in ref]==list(range(16))
    out=dict(cpu=sum(q['cpu'] for q in data))
    for name,part in [('all',slice(None)),('open',slice(0,2)),('restricted',slice(2,4))]:
        a=np.array([b['loss'][part] for b in data])
        b,c,d=[np.array([[fn(v) for v in z['rows'][part]] for z in ref]) for fn in (
            lambda v:v['actual'],lambda v:v['outcomes'][v['selected']['product']],lambda v:v['reopened'])]
        def diff(x):
            return paired(x.mean(1))
        out[name]=dict(joint=float(a.mean()),better_question_at_fixed_beam=diff(c-b),
                       better_question_at_reopening=diff(d-a),reopen_given_simulated_choice=diff(b-a),
                       reopen_given_product=diff(c-d),interaction=diff((d-a)-(c-b)),
                       wins=int(((d-a).mean(1)>0).sum()),above_point_one=int((a>.1).sum()))
    return out


if __name__=='__main__':
    ref=[json.loads(s) for p in sorted(Path('evidence').glob('belief_?.jsonl')) for s in p.read_text().splitlines()]
    data=[fork(b) for b in ref]
    print(json.dumps(dict(summary=factor(data,ref),records=data),indent=1))
