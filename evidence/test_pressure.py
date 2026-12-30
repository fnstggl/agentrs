import unittest
from itertools import product
from lab.pressure_host import instrument, setup, test as free_words
from lab.pressure_live import rollout
from lab.pressure_proof import representatives,event,real_step,guess_step,counter,minimal
from lab.pressure_run import cut,deploy
from lab.chamber import vm, PLAIN
from lab.graph import Program

class TestPressure(unittest.TestCase):
    def test_partition(self):
        signals=((5,6),(8,8),(0x8100,0x120),(0x204,0x804))
        key=lambda w:tuple(event(s,w) for s in signals)
        A=representatives(signals)
        self.assertEqual({key(w) for w in range(65536)},set(map(key,A)))
        self.assertEqual(len(A),len(set(map(key,A))))

    def test_ground(self):
        for kind in ('basic','retry','confirm','reverse','keep'):
            b,fn,G,j=instrument(210,kind)
            words=free_words(8759,32)+[[65535,0,65535,65535,0,65535,0,65535]*4]
            for word in words:
                s=(0,)*len(G)
                y=[]
                for w in word:
                    s,i=real_step(G,j,kind,s,w)
                    y.append(len(G)-i if kind=='reverse' else i)
                self.assertEqual(y,fn(word))
            self.assertEqual(minimal(G[1:],j-1,kind)[1],
                             dict(basic=8,confirm=16,retry=16,reverse=1,keep=1)[kind])

    def test_split(self):
        init=[]
        for k in ('confirm','retry'):
            b,fn,G,j=instrument(210,k)
            model,x,y,events,work=rollout(210,b,fn,setup(210))
            init.append((x[:12],y[:11]))
            self.assertGreaterEqual(len(model[2][0]),4)
            self.assertTrue(any(e[7][2] for e in events))
            self.assertIsNone(counter(G[1:],j-1,k,model,list(range(5)),b))
            bad,edge=cut(model)
            i,e,v,t=edge
            self.assertEqual(model[2][1][v],model[2][1][t])
            witness=counter(G[1:],j-1,k,bad,list(range(5)),b)
            self.assertTrue(witness)
            good,out=deploy([vm(b,m) for m in [model,bad]],[witness])
            self.assertEqual(good[0],fn(witness))
            self.assertEqual(good[0][:-1],out[0][:-1])
            self.assertNotEqual(out[0],good[0])
        self.assertEqual(*init)
