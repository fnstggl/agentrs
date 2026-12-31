"""Disjoint geometry, mutation, likelihood and tie checks."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import read_world as W
    from .read_focus import separate,capture
    from .read_machine import lower,Machine
    from .read_active import profiled,divider,rank,menu,predictions
    from .read_hidden import legal,predictions as family,optimum
    from .read_tape import verify,fixed_events,schedule,TARIFF
    from .read_deploy import score
else:
    import read_world as W
    from read_focus import separate,capture
    from read_machine import lower,Machine
    from read_active import profiled,divider,rank,menu,predictions
    from read_hidden import legal,predictions as family,optimum
    from read_tape import verify,fixed_events,schedule,TARIFF
    from read_deploy import score


def synthetic():
    g=W.FIRST+500000
    s,r=W.world(g,'Capture')
    x,seed=schedule(g,'plain')
    y=(W.signal(s,x)[0]^r^W.noise(g)).tolist()
    cost=dict(cpu=.1,wall=.2,kib=25000)
    return dict(g=g,k='Capture',stream=seed,cost=cost,replay=cost,ok=True,x=x,y=y,**TARIFF,
        sha=W.sha([x,y]),seals=[W.sha([x[:j],y[:j],w])for j,w in enumerate(x)],
        events=fixed_events(x,y))


class Check(unittest.TestCase):
    def test_ownership(self):
        for spec in [W.D01,[0,0,[[0,0]]],[0,16,[[0,0],[4,1]]],
                     [0,13,[[0,0],[16,1],[240,0],[255,1]]],W.world(2101,'Nearest')[0]]:
            graph=Machine(lower(spec))
            graph.proof(spec)
            x=W.goals(2143)
            paid,z=graph.release(W.OPEN,x,spec)
            self.assertEqual([a for m in x for w in m.tolist()for a in W.scalar(spec,w)],z.tolist())
        # Home wins the exact tie at 4. Occupying slot 4 reverses the tie at 0,
        # where home then wins by the lower index.
        self.assertEqual(W.scalar([0,16,[[0,0],[4,1]]],[4,5,4,0]),[0,1,1,0])
        bad=lower(W.D01).replace('[0,0,0,0,0,0,0,0,1','[0,0,0,0,0,0,0,1,1')
        with self.assertRaises(ValueError):
            Machine(bad).proof(W.D01)
        with self.assertRaises(ValueError):
            lower([0,16,[[0,0],[1,1],[1,0]]])

    def test_memory(self):
        for g in range(700,725):
            s=W.world(g,'Capture')[0]
            w=capture(s)['pair']
            self.assertEqual([W.scalar(s,u)for u in w],[[0,0],[1,1]])
            self.assertTrue(1<=len(separate(s,[0,0,s[2]]))<=2)
        self.assertFalse(separate([0,0,[[0,0]]],[0,5,[[0,0],[5,0]]]))
        self.assertTrue(separate([0,0,[[0,0]]],[0,5,[[0,0],[5,0]]],1))

    def test_hidden(self):
        for g in range(735,739):
            h=W.draw(g)[2]
            sites=legal(h[:-1])
            keys=W.goals(g)[0][:5]
            for credit in [0,16]:
                simulated=family(credit,h[:-1],h[-1][1],sites,keys)
                for i in [0,len(sites)//2,-1]:
                    t=[0,credit,sorted(h[:-1]+[[sites[i],h[-1][1]]])]
                    np.testing.assert_array_equal(W.signal(t,keys)[0],simulated[i])
        f=np.array([[0,1,0,1],[1,1,1,1]])
        case=optimum(np.array([1,0]),f)
        self.assertEqual(case['mass'],.95)
        self.assertEqual(case['q'],.975)

    def test_tape(self):
        t=synthetic()
        verify(t,'plain')
        for key in ('x','y','moves','events','seals','ok'):
            row=deepcopy(t)
            if key=='seals':
                row[key][1]=row[key][0]
            elif key=='events':
                row[key][31]['forecast'][0]^=1
            elif key=='ok':
                row[key]=False
            elif key=='moves':
                row[key]+=1
            else:
                row[key][-1][-1]^=1
                row['sha']=W.sha([row['x'],row['y']])
            with self.assertRaises(ValueError):
                verify(row,'plain')

    def test_grade(self):
        self.assertEqual(W.fit([0,1],[1,1]),0)
        t=synthetic()
        s,r=W.world(t['g'],t['k'])
        m=Machine(lower(s))
        paid,z=m.release(t['x'],W.goals(t['g']),s)
        v=dict(sha=m.metadata['sha'],cost=t['cost'])
        h=W.fit(paid[:16],t['y'][:16])
        y=z^r
        counts,hits,q=W.quality(z^h,y)
        d=dict(head=h,artifact=v['sha'],prefix=W.sha([t['x'][:16],t['y'][:16]]),
               features=np.packbits(z).tobytes().hex(),fee=t['cost'],execution=t['cost'],
               ok=True,hits=hits,q=q,strata=counts)
        score(t,v,d,16,paid,z,y,Counter())
        for field,value in [('head',1-h),('hits',hits+1),('ok',False),('features','00')]:
            with self.assertRaises(ValueError):
                score(t,v,{**d,field:value},16,paid,z,y,Counter())
        with self.assertRaises(ValueError):
            score(t,{**v,'cost':dict(cpu=4.99,wall=5.,kib=3000)},d,16,paid,z,y,Counter())

    def test_before_fix(self):
        # Original first two geometries use zero credit. These balanced
        # profiles expose the outcome-dependent use of a tie draw.
        x=W.OPEN+[[0,3,0,3]]*14
        flat=np.zeros((16,4),int)
        contrast=flat.copy()
        contrast[2:,1::2]=1
        result=[]
        for sites in ([0,29,89,98,102,108,145,222],[0,37,77,129,136,194,220,232]):
            h=[0,0,[[j,0]for j in sites]]
            a=W.signal(h,x)[1]
            loss=[]
            for y in (flat,contrast):
                from itertools import combinations
                hit=[int(np.sum(np.isin(a,z)!=y))for z in combinations(range(1,8),4)]
                loss.append(min(min(hit),a.size-max(hit)))
            result.append(loss)
        self.assertEqual(result,[[0,28],[0,0]])

    def test_rank(self):
        x=menu(9)
        bank=[]
        for k in ('Nearest','Capture'):
            s=W.world(632,k)[0]
            bank.append([s[0],s[1],*[q for q,c in s[2]],*[c for q,c in s[2]]])
        z=predictions(bank,x)
        for u,k in zip(z,('Nearest','Capture')):
            np.testing.assert_array_equal(u,W.signal(W.world(632,k)[0],x)[0])
        a,b=rank(z,np.asarray([.1,.9]))
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-12)
        j=divider(W.OPEN,np.zeros((2,4),dtype=int))
        self.assertEqual(j,(W.D01,0))


if __name__=='__main__':
    unittest.main()
