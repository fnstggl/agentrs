"""Exploratory learning curve. Average over every disjoint training chunk of each size."""
from credit_short import *


def train_doses():
    start=time.process_time()
    archive=[list(stream(i)) for i in range(16)]
    built=time.process_time()
    order=np.random.default_rng(518741).permutation(16).tolist()
    rules={}
    for size in (1,2,4,8,16):
        for j in range(0,16,size):
            subset=order[j:j+size]
            # Exact repeats in a full-batch empirical mean contribute the
            # same gradient. Skip duplicate arithmetic on the smaller chunks.
            samples=[s for i in sorted(subset) for s in archive[i]]
            learned,trace=credit.learn(samples)
            rules[f'{size}.{j}']=dict(practice=subset,w=learned.weights,risk=trace[-1][1])
    assert np.allclose(rules['16.0']['w'],weights(),atol=.0001,rtol=.0001)
    # Sever the correspondence of candidate with future outcomes. Apply a
    # common permutation to all future examples within each context.
    g=torch.Generator().manual_seed(93471)
    shuffled=[(x,lp,error[torch.randperm(len(x),generator=g)]) for batch in archive for x,lp,error in batch]
    broken,trace=credit.learn(shuffled)
    rules['shuffled']=dict(practice=order,w=broken.weights,risk=trace[-1][1])
    return dict(rules=rules,cpu_build=built-start,cpu_train=time.process_time()-built)


def measure(trained,i):
    start=time.process_time()
    names=list(trained['rules'])
    w=torch.tensor([trained['rules'][k]['w'] for k in names])
    stats=[]
    for feat,lp,y,loss in stream_extended(i,ORIGIN):
        p=(w@feat.T+lp).softmax(1)
        idx=torch.searchsorted(p.cumsum(1),((torch.arange(8)+.5)/8).expand(len(w),8).contiguous())
        short=y[idx.clamp(max=len(lp)-1)].mean(1)
        stats.append(torch.stack([(p@y).square().mean(1),short.square().mean(1)],1))
    res=torch.stack(stats).view(8,3,len(w),2).mean(0).transpose(0,1)
    return dict(i=i,loss={k:t.tolist() for k,t in zip(names,res)},cpu=time.process_time()-start)


def summarize(d):
    rules=d['training']['rules']
    hist=d['test']
    assert [r['i'] for r in hist]==list(range(20))
    u=np.random.default_rng(6571).integers(20,size=(10000,20))
    values={k:np.array([h['loss'][k] for h in hist]) for k in rules}
    check=read([BASE/'credit_short.jsonl'])[16:]
    assert np.allclose(values['16.0'],[row['curves']['learned'] for row in check],atol=1.e-5)
    def group(size):
        ids=[k for k in values if k.startswith(str(size)+'.')]
        assert len(ids)==16//size and sorted(i for k in ids for i in rules[k]['practice'])==list(range(16))
        return np.stack([values[k] for k in ids])
    def gap(t):
        a=(t-values['16.0']).mean(1)
        return [a.mean(0).tolist(),*np.quantile(a[u].mean(1),[.025,.975],axis=0).tolist()]
    out={}
    for size in (1,2,4,8,16):
        v=group(size)
        a=v.mean(0)
        out[str(size)]=dict(mean=a.mean((0,1)).tolist(),curve=a.mean(0).tolist(),
                            chunk_means=v.mean((1,2)).tolist(),gain_full=gap(a))
    out['shuffled']=dict(mean=values['shuffled'].mean((0,1)).tolist(),gain_full=gap(values['shuffled']))
    return dict(results=out,cpu=d['training']['cpu_build']+d['training']['cpu_train']+sum(h['cpu'] for h in hist),
                fit_contexts=36*24,solver_fits=36*24*30880,optimizer_steps=32*100)


if __name__=='__main__':
    if sys.argv[1]=='train':
        trained=train_doses()
        test=[measure(trained,i) for i in range(20)]
        print(json.dumps(dict(training=trained,test=test),allow_nan=False,separators=(',',':')))
    else:
        print(json.dumps(summarize(json.loads((BASE/'credit_doses.json').read_text())),indent=1,allow_nan=False))
