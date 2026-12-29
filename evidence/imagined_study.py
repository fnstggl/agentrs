"""Post hoc simulator diagnostic on existing one-question outcomes."""
from consequence_study import *
from swm2.v3gpu.imagine import Imagine
from scipy.stats import spearmanr


def block(ref):
    s=time.process_time()
    i=ref['i']
    bank,axis=load(CACHE,ORIGIN,i)
    out=[]
    for (x,y),old in zip(recipients_fresh(i),ref['rows']):
        hook=Imagine(fast=True)
        policy=F.Explore(axis,screen_once=True,inquire=hook)
        h=host(x,y)
        art,tr,stats=r.E.research_episode(bank,h,1,None,policy=policy)
        chosen=tr[0]['row']
        guess=hook.calls[0]
        assert stats['fits']==69600
        v=guess['variance']
        assert int(v.argmax())==old['controls']['variance']
        picks={k:int(guess[k].argmax()) for k in ['gain','movement','moves','variance']}
        assert picks['gain']==chosen
        actual=float((r.E.deploy(art,h,None,None,x[56:])-y[56:]).square().mean())
        assert abs(old['loss'][chosen]-actual)<2.e-5
        delta=old['before']-np.asarray(old['loss'])
        rank=lambda val:float(spearmanr(val,delta).statistic) if float(val.std())>0 and np.ptp(delta)>0 else 0.
        out.append(dict(picks=picks,actual=actual,distinct=guess['distinct'],
                        rank={k:rank(guess[k].numpy()) for k in picks},
                        forecast=guess['gain'].tolist(),fits=guess['fits']))
    return dict(i=i,rows=out,cpu=time.process_time()-s)


def report(data,ref):
    assert len(data)==len(ref)==16
    for j,(x,y) in enumerate(zip(data,ref)):
        assert x['i']==y['i']==j and len(x['rows'])==len(y['rows'])==4
    pairs=[(x,y) for a,b in zip(data,ref) for x,y in zip(a['rows'],b['rows'])]
    scores={k:np.array([y['loss'][x['picks'][k]] for x,y in pairs]) for k in pairs[0][0]['picks']}
    scores.update(product=np.array([y['loss'][y['controls']['product']] for x,y in pairs]),
                  before=np.array([y['before'] for x,y in pairs]))
    return dict(cpu=sum(b['cpu'] for b in data),fits=sum(x['fits'] for x,y in pairs),
                actions_changed=sum(x['picks']['variance']!=x['picks']['gain'] for x,y in pairs),
                distinct=float(np.mean([x['distinct'] for x,y in pairs])),
                expected=float(np.mean([max(x['forecast']) for x,y in pairs])),
                correlation={k:float(np.mean([x['rank'][k] for x,y in pairs])) for k in pairs[0][0]['picks']},
                results={k:[float(v.mean()),paired((v-scores['gain']).reshape(16,4).mean(1))] for k,v in scores.items()})


if __name__=='__main__':
    ref=[json.loads(l) for p in sorted(Path('evidence').glob('consequence_?.jsonl')) for l in p.read_text().splitlines()]
    if sys.argv[1]=='read':
        data=[json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        print(json.dumps(report(data,ref),indent=1))
    else:
        for j in map(int,sys.argv[1:]):
            print(json.dumps(block(ref[j]),separators=(',',':'),allow_nan=False),flush=True)
