"""Post-lock causal check. Replay identical input rows with and without carry.

The registered restart changed which gate offsets entered the screen and
the number of finalists. Cross both factors and include the exact live
screen from scratch. Reuse rank computation only across beam widths.
"""
from weave_trial import *
from audit_weave import read,verify,Path
from swm2.v3gpu.weave import catalogue,evaluate,E
from dataclasses import dataclass


@dataclass
class Complete:
    memory: Routing
    center: bool
    cache: object=None

    def prepare(self,bank,d):
        _,emit,bias=self.memory.prepare(bank,d)
        def screen(x,y):
            if self.cache is None:
                moves=E.universal()[0 if self.center else 1:]
                cat=catalogue(d,(2,3,4))
                scores=[A.fit(evaluate(bank,x,u[None],cat)[0],y,.03)[0] for u in moves]
                self.cache=(torch.stack(scores).amin(0),sum(len(v) for v in scores))
            return self.cache
        return screen,emit,bias


def run_reset(h):
    t=time.process_time()
    i=h['i']
    bank,axis=load(CACHE,ORIGIN_W,i)
    _,problems,_=environments(ORIGIN_W,i)
    m=Routing(torch.tensor(h['counts']['live']))
    rows=[]
    for row,(x,y) in zip(h['rows'],problems):
        def solve(method,width,ids):
            b=host(x,y)
            for j in ids:
                b.buy(j)
            b.reveal=None
            p=F.Explore(axis,carry=False,routing=method,exporter=Quantiles(),width=width,inquire=Ask('product'))
            c,tr,stat=r.E.research_episode(bank,b,0,None,policy=p)
            assert not tr
            prediction=r.E.deploy(c,A.Host(b.X,b.y,x[:0],None),None,None,x[56:])
            return float((prediction-y[56:]).square().mean()),stat['fits'],[a.tree for a in c.programs]
        ids=row['live']['ids']
        fresh,n,trees=solve(m,32,ids)
        assert n==65600
        z=dict(fresh=fresh,live=row['live']['loss'][-1],four=row['four']['loss'][-1],
               same_trees=json.loads(json.dumps(trees))==row['live']['trees'][1])
        other=row['four']['ids']
        z['four_purchases']=solve(m,32,other)[0] if other!=ids else fresh
        for center in [False,True]:
            mode=Complete(m,center)
            for width in [32,124]:
                key=('all' if center else 'ring')+str(width)
                v,n,_=solve(mode,width,ids)
                assert n==21280*(6+center)+125*width
                z[key]=v
        assert z['ring124']==row['restart']['loss'][0]
        rows.append(z)
    return dict(i=i,rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    base=Path(__file__).parent
    data=read(sorted(base.glob('weave_?.jsonl')))
    verify(data,read([base/'weave_banks.jsonl']))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(run_reset(data[i]),allow_nan=False),flush=True)
