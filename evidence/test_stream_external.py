import unittest
from lab.worlds.stream_external import device
from test_stream_edit import minimal,shape,trace


class Terminal(unittest.TestCase):
    def test_setup(self):
        forms=set()
        for seed in range(64):
            old,new,words=device(seed)
            self.assertEqual(len(set(words)),8)
            self.assertTrue(all(len(w)==6 for w in words))
            self.assertEqual(len(old['graph']),3)
            self.assertEqual(len(new['graph']),15)
            self.assertTrue(minimal(new))
            self.assertEqual(set(new['labels']),set(old['labels']))
            forms.add(shape(new))
            edges=set()
            for w in words:
                self.assertEqual(trace(old,w),trace(new,w))
                s=0
                for a in w:
                    edges.add((s,a))
                    s=old['graph'][s][a]
            self.assertEqual(len(edges),9)
            self.assertEqual(len({a for s,a in edges}),3)
        self.assertGreater(len(forms),30)

    def test_confirmation(self):
        for seed in range(32):
            old,new,words=device(seed)
            x,=set(range(4)).difference(*words)
            normal=set(range(4))-{x}
            mapping={}
            for w in [()] + [(a,) for a in normal]:
                y=trace(old,w)[-1]
                for a in normal:
                    dest=trace(old,w+(a,))[-1]
                    self.assertNotEqual(y,dest)
                    successful=[]
                    for b in range(4):
                        m=trace(new,w+(x,a,b))
                        self.assertEqual(m[-3:-1],[y,y])
                        self.assertIn(m[-1],(y,dest))
                        if m[-1]==dest:
                            successful.append(b)
                    ack,=successful
                    self.assertEqual(mapping.setdefault(a,ack),ack)
            self.assertEqual(set(mapping.values()),normal)


if __name__=='__main__':
    unittest.main()
