"""Test the trained buyer live. Control outcomes follow deployment, never enter the policy."""
from action_train import *


class Pilot(Archive):
    def __init__(self,rule):
        super().__init__()
        self.buyer=AC.Buyer(tuple(rule['correct']['policy']))
        self.shuffled=AC.Buyer(tuple(rule['shuffled']['policy']))

    def __call__(self,*args):
        live=self.buyer(*args)
        super().__call__(*args)
        product=Ask('product')(*args)
        variance=Ask('variance')(*args)
        blind=self.shuffled(*args)
        self.ids={k:int(v.argmax()) for k,v in dict(learned=live,product=product,variance=variance,shuffled=blind).items()}
        return live


def trial(i):
    start=time.process_time()
    rule=json.loads((BASE/'action_rule.json').read_text())
    bank,axis=load(CACHE,ORIGIN,i)
    tasks,targets,_=worlds(ORIGIN,i,recipient_seed=31419000+i)
    mem=Motifs.empty()
    for x,y in tasks:
        mem,_=mem.observe(bank,x,y)
    prep=time.process_time()-start
    rows=[]
    for x,y in targets:
        t=time.process_time()
        q=Pilot(rule)
        p=F.Explore(axis,carry=True,routing=Repair(mem,True),exporter=Quantiles(),
                    inquire=q,evidence_rule=q.update,final_refresh=False)
        h=host(x,y)
        obj,tr,s=r.E.research_episode(bank,h,1,None,policy=p)
        assert s['fits']==140096 and len(tr)==1 and q.ids['learned']==tr[0]['row']
        live=time.process_time()-t
        t=time.process_time()
        score=grade((obj,tr,s),h,x,y)
        cost=q.judge(x,y)
        assert abs(cost[q.ids['learned']]-score['loss'][-1])<.00001
        judge=time.process_time()-t
        t=time.process_time()
        # Exercise the strongest existing buyer separately through real
        # deployment on a balanced one-quarter sample.
        control=None
        if len(rows)==i%4:
            f=host(x,y)
            alt=replace(p,inquire=Ask('product'),evidence_rule=q.score)
            res=r.E.research_episode(bank,f,1,None,policy=alt)
            z=grade(res,f,x,y)
            assert z['ids']==[q.ids['product']] and z['loss'][0]==score['loss'][0]
            assert abs(z['loss'][1]-cost[q.ids['product']])<.00001
            control=z['loss'][1]
        rows.append(dict(ids=q.ids,loss=cost,initial=score['loss'][0],actual=score['loss'][1],
                         forecast=score['trace'][0],check=control,cpu=[live,judge,time.process_time()-t]))
    return dict(i=i,seed=31419000+i,prep=prep,rows=rows)


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        print(json.dumps(trial(i),separators=(',',':'),allow_nan=False),flush=True)
