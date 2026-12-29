from allocate_live import *
from swm2.v3gpu.combine import evaluate

class Diagnostic:
    def __init__(self):
        self.history=[]
    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        obj=Quantiles()(offers,programs,ops,a,b,prob,pred,winner)
        self.history.append((prob,pred,a[:,0],b[:,0],obj))
        return obj

def case(i,j):
    m=Motifs.empty()
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks,targets,_=worlds(ORIGIN_ALLOC,i)
    for x,y in tasks:
        m,_=m.observe(bank,x,y)
    x,y=targets[j]
    d=Diagnostic()
    h=host(x,y)
    p=F.Explore(axis,carry=True,routing=Repair(m,True),exporter=d,inquire=Ask('product'),refresh=3,final_refresh=False)
    a,tr,s=r.E.research_episode(bank,h,4,None,policy=p)
    for k,(prob,pred,slope,bias,art) in enumerate(d.history):
        at=torch.searchsorted(prob.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(prob)-1)
        after=h.y[:k+8]
        print(k,'support',float(after.mean()),float(after.std()),'slope',slope[at].tolist())
        print('mean/SD of predictions on offers',float(pred[at].mean(0).mean()),float(pred[at].mean(0).std()),float(prob.max()))
        if k>=3:
            z=torch.stack([evaluate(t,h.X) for t in art.programs])
            print('support MSE',((slope[at,None]*z+bias[at,None]-h.y)**2).mean(1).tolist())
            print('range',pred[at].std(1).tolist())
            print('last',pred[at, tr[3]['row']].tolist(),float(h.y[-1]))
            print('query err',((slope[at,None]*torch.stack([evaluate(t,x[56:]) for t in art.programs])+bias[at,None]-y[56:])**2).mean(1).tolist())
            print('trees',[str(t.tree) for t in art.programs])
    w=d.history[3][0]
    v=d.history[4][0]
    k=v.argmax()
    print('mass shifts',float(w[k]),float(v[k]), 'ess',float(1/(w@w)),float(1/(v@v)))

if __name__=='__main__':
    case(11,1)
