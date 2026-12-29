"""No oracle. Reweight the same hypothetical worlds before choosing an offer."""
from imagined_study import *


def run(i):
    start=time.process_time()
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    for x,y in recipients_fresh(i):
        h=host(x,y)
        scorer=Imagine(criterion='conditional')
        art,tr,stats=r.E.research_episode(bank,h,1,None,policy=F.Explore(axis,screen_once=True,inquire=scorer))
        assert len(tr)==1 and len(h.y)==9 and stats['fits']==69600
        plan=scorer.calls[0]
        got=tr[0]['row']
        assert got==int(plan['score'].argmax())
        grade=float((r.E.deploy(art,h,None,None,x[56:])-y[56:]).square().mean())
        rows.append(dict(action=got,expected=float(-plan['score'][got]),actual=grade,fits=plan['fits']))
    return dict(i=i,rows=rows,cpu=time.process_time()-start)


def report(data):
    assert [b['i'] for b in data]==list(range(16))
    original=[json.loads(l) for f in sorted(Path('evidence').glob('consequence_?.jsonl')) for l in f.read_text().splitlines()]
    precise=json.loads(Path('evidence/imagined_precise.json').read_text())['data']
    z=[]
    for i,b in enumerate(data):
        assert len(b['rows'])==4
        for q,r,v in zip(b['rows'],original[i]['rows'],precise[i]['rows']):
            assert abs(q['actual']-r['loss'][q['action']])<2e-5
            old=v['ids']['simulated']
            z.append([q['actual'],r['loss'][old],r['loss'][r['controls']['variance']],r['loss'][r['controls']['product']],
                      q['action']!=old,q['expected']])
    a=np.array(z)
    out=dict(mse=float(a[:,0].mean()),changed=int(a[:,4].sum()),expected=float(a[:,5].mean()),
             cpu=sum(b['cpu'] for b in data))
    for j,k in enumerate(('original','variance','product'),1):
        diff=(a[:,j]-a[:,0]).reshape(16,4).mean(1)
        out[k]=dict(gain=paired(diff),wins=int((diff>0).sum()),without_best=float(np.sort(diff)[:-1].mean()))
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        data=[json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        print(json.dumps(dict(summary=report(data),records=data),indent=1))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(run(i)),flush=True)
