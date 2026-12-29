"""Replay live choices without truth access, then locate the exact graph."""
from motif_trial import *
from swm2.v3gpu.weave import catalogue
from audit_motif import read,verify


class Logger:
    def __init__(self,m):
        self.m=m
        self.screens=[]
        self.beams=[]

    def prepare(self,bank,d):
        screen,emit,bias=self.m.prepare(bank,d)
        def observed(x,y):
            score,n=screen(x,y)
            temp=max(.005,1.6*float(score.min())/(len(y)-2))
            self.screens.append((score-temp*bias).clone())
            return score,n
        return observed,emit,bias

    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        self.beams.append(([p.tree for p in programs],prob.reshape(len(programs),-1).sum(1).tolist()))
        return Quantiles()(offers,programs,ops,a,b,prob,pred,winner)


def run(i,h,p,truth):
    t=time.process_time()
    bank,axis=load(CACHE,START_M,i)
    _,targets,_=worlds(START_M,i)
    m=Motifs(torch.tensor(p['full']))
    lookup={tree:j for j,tree in enumerate(catalogue(5,(5,))[1])}
    rows=[]
    for j,(x,y) in enumerate(targets):
        log=Logger(m)
        q=F.Explore(axis,carry=True,routing=log,exporter=log,inquire=Ask('product'))
        env=host(x,y)
        art,tr,stat=r.E.research_episode(bank,env,4,None,policy=q)
        lock=h['rows'][j]['live']
        assert stat['fits']==284192
        assert [v['row'] for v in tr]==lock['ids']
        assert [[a['forecast'],a['alternative'],a['error']] for a in tr]==lock['trace']
        assert json.loads(json.dumps([a.tree for a in art.programs]))==lock['final']
        # Only now identify the true structure.
        def tu(z):
            return tuple(map(tu,z)) if type(z) is list else z
        tree=tu(truth['rows'][j]['tree'])
        idx=lookup[tree]
        def rank(v):
            return 1+int((v<v.reshape(4,-1)[:,idx].min()).sum())
        in_beam=[tree in trees for trees,mass in log.beams]
        weight=[sum(w for a,w in zip(trees,mass) if a==tree) for trees,mass in log.beams]
        rows.append(dict(rank=[rank(v) for v in log.screens],in_beam=in_beam,mass=weight,
                         hits=lock['final'].count(truth['rows'][j]['tree']),loss=lock['loss'][-1]))
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('motif_?.jsonl')))
    p=read([base/'motif_practice.jsonl'])
    truth=read([base/'motif_truth.jsonl'])
    verify(d,p,read([base/'motif_banks.jsonl']))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(run(i,d[i],p[i],truth[i]),allow_nan=False),flush=True)
