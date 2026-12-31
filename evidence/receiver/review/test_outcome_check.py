"""Reject planted deployment, budget and lock faults on a synthetic linear trace."""
import unittest
from copy import deepcopy

if __package__:
    from . import outcome_check as oc
else:
    import outcome_check as oc


def fixture():
    x=[[453],[449]]+[oc.g.probe(24^i,0) for i in range(30)]
    y=[1,1]+[0]*30
    events=[]
    for i,w in enumerate(x):
        st={} if i<2 else dict(action=i-2,paid=i,sign=0,route=False,one_units=0,prior_units=1)
        events.append(dict(stats=st,before=oc.sha([x[:i],y[:i],w,st])))
    tape=dict(x=x,y=y,bill=oc.p.charges(x),events=events)
    model=oc.p.LINEAR
    entry=dict(model=model,**oc.p.machine(oc.wire(model))[2])
    locks={str(n):dict(prefix=oc.sha([x[:n],y[:n]]),
                       graphs={a:deepcopy(entry) for a in oc.g.ARMS},
                       stats={a:dict(sign=0) for a in oc.g.ARMS[2:]}) for n in (16,32)}
    facts=(((453,)*5,)*256,[1]*256,[],model,0)
    return x,y,tape,locks,facts


class Review(unittest.TestCase):
    def test_history(self):
        x,y,tape,_,_=fixture()
        self.assertEqual(oc.transcript('seek',tape,{}),(x,y))
        for key in ('events','bill'):
            bad=deepcopy(tape)
            if key=='bill':
                bad[key]['retries']+=1
            else:
                bad[key][-1]['before']='wrong'
            with self.assertRaises(ValueError):
                oc.transcript('seek',bad,{})

    def test_frozen(self):
        x,y,_,locks,facts=fixture()
        out,_=oc.deploy(x,y,locks,facts,{})
        self.assertEqual(out[32]['scores']['extended-16']['hits'],256)
        for key in ('prefix','stats','graphs'):
            b=deepcopy(locks)
            if key=='prefix':
                b['16'][key]='wrong'
            elif key=='stats':
                b['16'][key]['extended']['sign']=1
            else:
                b['16'][key]['prior']['sha']='wrong'
            with self.assertRaises(ValueError):
                oc.deploy(x,y,b,facts,{})
        for key in ('answers','parts','paid','focus','sign'):
            b=deepcopy(out[32])
            item=b['scores']['prior-16']
            if type(item[key]) is list:
                item[key][1]^=1
            else:
                item[key]+=1
            with self.assertRaises(ValueError):
                oc.check_grade(out[32],b)

    def test_tie(self):
        self.assertEqual(oc.refit([0,1],[1,1]),(0,[1,1]))
        self.assertEqual(oc.refit([0,0],[1,1]),(1,[2,0]))


if __name__=='__main__':
    unittest.main()
