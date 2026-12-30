"""Isolate the causal role of empirical frequencies in buying. No tuning."""
from . import weave, traffic, tags
from .tagstudy import score
from .reuse import alarm
import json
import time

def sample():
    x=traffic.episode('unchanged',0)[0]
    view=tags.View(x)
    words=tuple(map(tuple,x[view.rep].tolist()))
    for name,w in (('measured',weave.prior()[0]),('scrambled',weave.prior()[1]),('flat',weave.flat)):
        for seed in range(50,66):
            for k in traffic.KINDS:
                _,Y,first=traffic.episode(k,seed)
                start=time.process_time()
                ids,y,log=weave.buy(view,first,alarm(Y),w)
                trees={}
                for n,suffix in [(16,''),(32,'_32')]:
                    post=weave.Posterior(view.space,view.rev[ids[:n]],y[:n])
                    for key,q in (('measured',weave.prior()[0]),('flat',weave.flat),('scrambled',weave.prior()[1])):
                        t=post.emit(q)
                        if t is None:raise ValueError('empty proposal population')
                        trees[key+suffix]=t
                    trees['pool'+suffix]=weave.pool.solve(view.all,ids[:n],y[:n])
                cpu=time.process_time()-start
                yield dict(buy=name,kind=k,seed=seed,ids=ids,y=y,log=log,trees=trees,units=256,cpu=cpu,
                           scores=score(view,words,Y,ids,y,trees))
if __name__=='__main__':
    for r in sample():print(json.dumps(r,separators=(',',':')),flush=True)
