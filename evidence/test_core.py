from dataclasses import replace
import numpy as np
import unittest
from lab.adapter import encode
from lab.worlds.bench import Console
from lab.worlds.pairs import twins


def renamed(v):
    f=lambda i:200-7*i
    items=tuple((f(h),z) for h,z in reversed(v.items))
    legal=tuple((op,tuple(map(f,args))) for op,args in reversed(v.legal))
    return replace(v,items=items,goal=replace(v.goal,handle=f(v.goal.handle)),
                   legal=legal,prices=v.prices[::-1])


class Raw(unittest.TestCase):
    def test_permutations(self):
        v=Console(twins(47)[0]).reset()
        x,m,d,mask=encode(v)
        y,n,e,valid=encode(renamed(v))
        np.testing.assert_array_equal(x[::-1],y)
        np.testing.assert_array_equal(m[::-1,::-1],n)
        np.testing.assert_array_equal(d[::-1],e)
        np.testing.assert_array_equal(mask[::-1],valid)
        self.assertTrue((x[6:,-1,1]==0).all())
        self.assertTrue((x[:6,-1,1]==1).all())
        self.assertEqual(m.sum(),6)
        self.assertEqual(sum(valid),9)


class State(unittest.TestCase):
    def test_recall(self):
        from lab.core import init,update,zero
        from lab.adapter import batch
        from lab.worlds.bench import World,READ,press
        w=init(7)
        def run(bit):
            c=Console(World())
            v=c.reset()
            key=v.goal.handle
            a,_=c.step(press(0))
            b,_=c.step(READ)
            items=tuple((i,row[:-1]+(bit,)) if i==key else (i,row) for i,row in b.items)
            return replace(b,items=items)
        v0,v1=run(0),run(1)
        x=batch([v0,v1])
        s=zero(2)
        h,_,_=update(w,s,x)
        self.assertEqual(h.shape,(2,128))
        self.assertGreater(np.linalg.norm(h[0]-h[1]),1e-6)
        same=batch([v0,v0])
        a=update(w,h,same)[0]
        self.assertGreater(np.linalg.norm(a[0]-a[1]),1e-6)
        # Padded actions change neither the state nor the existing embeddings.
        hp,zp,_=update(w,s,batch([v0,v1],14))
        np.testing.assert_allclose(h,hp,atol=1e-6)
        np.testing.assert_allclose(zp[:,:9],update(w,s,x)[1],atol=1e-6)
        # Two-episode bit relay with fresh local state. A linear readout of the
        # retained state can recover the bit behind an identical second view.
        from lab.core import restart
        s2=restart(h)
        np.testing.assert_array_equal(s2.local,zero(2))
        np.testing.assert_array_equal(s2.memory,h)
        probe=update(w,s2.memory,same)[0]
        delta=a[1]-a[0]
        self.assertEqual(((probe-a.mean(0))@delta>0).tolist(),[False,True])
        blind=update(w,s2.local,same)[0]
        np.testing.assert_array_equal(blind[0],blind[1])

        # Independent pairs and fresh commissioning permutations. Episode one
        # reveals a new bit. Episode two begins identically for every recipient.
        from random import Random
        from lab.worlds.bench import direct
        r=Random(15327)
        records=[]
        for _ in range(64):
            board=World()
            for bit in (0,1):
                box=Console(replace(board,rows=tuple(r.sample(board.rows,8)),
                            initial=board.laws,laws=(direct(0,bit),*board.laws[1:])))
                box.reset()
                records.append(box.step(READ)[0])
        state=restart(update(w,zero(128),batch(records))[0])
        common=batch([Console(World()).reset()]*128)
        z=update(w,state.memory,common)[0]
        off=update(w,state.local,common)[0]
        y=np.tile([-1,1],64)
        x=z[:64]
        m=x.mean(0)
        p=np.linalg.solve((x-m).T@(x-m)+.01*np.eye(128),(x-m).T@y[:64])
        score=lambda h:np.mean(np.where((h[64:]-m)@p>0,1,-1)==y[64:])
        self.assertGreater(score(z),.8)
        self.assertEqual(score(off),.5)


class Actions(unittest.TestCase):
    def test_live_ranks(self):
        from lab.heads import model,act,actor_backward
        from lab.core import backward,update,zero
        from lab.adapter import batch
        from lab.twins import change_goal
        first,next_,_=change_goal(13)
        a,b=[Console(ws[0]).reset() for ws in (first,next_)]
        w=model(1)
        t=batch([a,b],pad=10)
        h,z,ctx=update(w,zero(2),t)
        p,v,c=act(w,h,z,t[-1])
        self.assertTrue(np.all(p[:,-1]==0))
        self.assertTrue(np.all(p[:,8]>0))
        np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
        new=batch([renamed(a),renamed(b)])
        hh,zz,_=update(w,zero(2),new)
        np.testing.assert_allclose(act(w,hh,zz,new[-1])[0],p[:,:9][:,::-1],atol=1e-6)
        # Find two distinct columns and use an opposing preference loss.
        # Same initial hidden state and items. Only the requested goal differs.
        i=0
        j=next(k for k in range(1,6) if a.items[k][1]!=a.items[i][1])
        for _ in range(50):
            h,z,ctx=update(w,zero(2),t)
            p,v,c=act(w,h,z,t[-1])
            g={k:np.zeros_like(q) for k,q in w.items()}
            d=np.zeros_like(p)
            d[0,i],d[0,j],d[1,i],d[1,j]=-1,1,1,-1
            dh,dz=actor_backward(w,g,c,d,np.zeros_like(v))
            backward(w,g,ctx,dh,dz)
            for key in w:
                w[key]-=.04*g[key]
            if p[0,i]>p[0,j] and p[1,i]<p[1,j]:
                break
        self.assertGreater(p[0,i],p[0,j])
        self.assertLess(p[1,i],p[1,j])


class Prediction(unittest.TestCase):
    def test_prequential(self):
        from lab.heads import model,predict,forecast,learn_predictions
        from lab.adapter import batch
        from lab.core import zero,update
        from lab.schema import dump
        from lab.worlds.bench import World,READ,press
        w={k:v.astype(float) for k,v in model(58).items()}
        box=Console(World())
        v=box.reset()
        t=batch([v])
        h,z,_=update(w,zero(1),t)
        before,_=predict(w,h,z)
        self.assertEqual(before.shape,(1,9,3,4))
        self.assertFalse(np.allclose(before[:,:,0],before[:,:,1]))
        frozen=forecast(v,0,before[0])
        s=dump(frozen)
        # Only after serialization, actually branch on two possible commands.
        y=[]
        for a in (press(0),READ):
            start=box.reset()
            end,paid=box.step(a)
            lamp=dict(end.items)[start.goal.handle][-1]
            y.append([float(start.items[:6]!=end.items[:6]),max(0,lamp),.5*(2-paid/1000),1.])
        goal=np.array(y)[None,:,None,:]
        for _ in range(180):
            g={k:np.zeros_like(a) for k,a in w.items()}
            p,c=predict(w,h,z[:,[0,6]])
            learn_predictions(w,g,c,(p-goal)/2)
            for name in w:w[name]-=.06*g[name]
        p,_=predict(w,h,z[:,[0,6]])
        self.assertLess(abs(p-goal).max(),.08)
        self.assertEqual(dump(frozen),s)
        np.testing.assert_allclose(np.stack([p,1-p],-1).sum(-1),1.)


    def test_gradients(self):
        from lab.heads import model,act,predict,actor_backward,learn_predictions
        from lab.core import zero,update,backward
        from lab.adapter import batch
        r=np.random.default_rng(7538)
        w={k:v.astype(float) for k,v in model(4).items()}
        t=batch([Console(twins(i)[0]).reset() for i in range(2)])
        t=(t[0].astype(float),*t[1:])
        prev=np.eye(9)[:2]
        def objective(derivative=False):
            h,z,c0=update(w,zero(2),t)
            h,z,c1=update(w,h,t,prev)
            p,v,c2=act(w,h,z,t[-1])
            y,c3=predict(w,h,z)
            if not derivative:
                return -np.log(p[:,0]).sum()+.5*(v*v).sum()-.05*np.log(y).sum()
            g={k:np.zeros_like(a) for k,a in w.items()}
            ds=p.copy()
            ds[:,0]-=1
            dh,dz=actor_backward(w,g,c2,ds,v)
            a,b=learn_predictions(w,g,c3,.05*(y-1))
            dh=backward(w,g,c1,dh+a,dz+b)
            backward(w,g,c0,dh,np.zeros_like(z))
            return g
        g=objective(True)
        for key,arr in w.items():
            direction=r.normal(size=arr.shape)
            d=1e-6*direction
            arr+=d
            pos=objective()
            arr-=2*d
            neg=objective()
            arr+=d
            self.assertAlmostEqual((pos-neg)/2e-6,float((g[key]*direction).sum()),places=5,msg=key)
