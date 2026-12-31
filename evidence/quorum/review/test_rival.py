"""Synthetic all-mask and local-census checks."""
import json
from itertools import combinations
import unittest
import numpy as np
if __package__:
    from . import rival as r, rival_examples as e
else:
    import rival as r, rival_examples as e


def block(perm,mode):
    return [mode,[list(range(3*perm[i//3],3*perm[i//3]+3)) for i in range(12)]]


def one_row_neighborhood(spec,x):
    # Exhaustively enumerate legal one-row replacements independently
    # of the search. Evaluate all two-round boards in parallel by row.
    mode,rows=spec
    expected=np.asarray([e.observe(spec,m) for m in x])
    seeds=(np.asarray(x)[:,None]>>np.arange(12))&1
    for k in range(12):
        choices=[]
        for t in combinations((j for j in range(12) if j!=k),3):
            for first in range(3 if mode==3 else 1):
                choices.append([t[first]]+[j for j in t if j!=t[first]])
        trials=np.tile(np.asarray(rows),(len(choices),1,1))
        trials[:,k,:]=choices
        j=np.arange(len(choices))[:,None]
        a,b,c=trials.transpose(2,0,1)
        for u,s in enumerate(seeds):
            first=s[trials].sum(2)>=2
            head=s[a] if mode==3 else first[j,a].astype(int)
            reply=(head+first[j,b]+first[j,c])>=2
            good=(reply==((expected[u]>>np.arange(12))&1)).all(1)
            trials=trials[good]
            if not len(trials):
                break
            j=np.arange(len(trials))[:,None]
            a,b,c=trials.transpose(2,0,1)
        for w in trials:
            yield [mode,w.tolist()]


class Network(unittest.TestCase):
    def test_square_roots(self):
        x=np.arange(4096)
        a=e.runs(block((1,0,3,2),2),x)
        b=e.runs(block((2,3,0,1),2),x)
        c=e.runs(block((1,0,3,2),3),x)
        self.assertTrue(np.array_equal(a[1],b[1]))
        self.assertTrue(np.array_equal(a,c))
        for k in (2,4):
            self.assertEqual(float(np.mean(a[k]!=b[k])),.5)

    def test_coverage_and_projection(self):
        for seed,mode in ((34578,3),(34580,2)):
            x=e.passive(seed,'balanced')[:16]
            truth,invert=e.generate(seed,mode)
            y=[e.observe(truth,m)^invert for m in x]
            bank,log=r.census(x,y)
            self.assertTrue(log['complete'])
            self.assertIn(truth,bank)
            self.assertGreater(len(bank),1)
            observed=set(map(e.seal,bank))
            for alternative in one_row_neighborhood(truth,x):
                self.assertIn(e.seal(alternative),observed)
            self.assertEqual(len(observed),sum(log['counts']))
            for graph in bank:
                self.assertEqual(y,[e.observe(graph,m)^invert for m in x])
            full=np.stack([e.runs(graph,np.arange(4096))[[2,4]] for graph in bank])
            weights=np.array([3**12 if g[0]<3 else 1 for g in bank])
            forecast=np.average(full,weights=weights,axis=0)
            accuracy=np.where(full,forecast,1-forecast).mean(axis=(1,2,3))
            best,receipt=r.solve(x,y)
            self.assertAlmostEqual(receipt['conditional_upper'],np.maximum(forecast,1-forecast).mean())
            self.assertAlmostEqual(receipt['conditional_mean'],accuracy.max())
            self.assertAlmostEqual(accuracy[bank.index(best)],accuracy.max())
            self.assertEqual((best,receipt),r.solve(x,y))

    def test_partial(self):
        x=[0,4095]+[0]*14
        bank,log=r.census(x,x)
        self.assertIsNone(bank)
        self.assertFalse(log['complete'])
        self.assertFalse(log['counts_complete'])
        self.assertEqual(log['counts'][1],165**12)
        with self.assertRaises(ValueError):
            r.solve(x,[0]*16)

    def test_buyer_replay(self):
        graph,invert=e.generate(127319,2)
        history=[]
        def ask(mask):
            reply=e.observe(graph,mask)^invert
            history.append((mask,reply))
            return reply
        tape=r.buyer(ask)
        self.assertEqual(list(zip(tape['x'],tape['y'])),history)
        self.assertEqual(history[:2],[(0,4095),(4095,0)])
        self.assertEqual(len(history),32)
        self.assertLess(len(json.dumps(tape)),40000)
        self.assertEqual([t['before'] for t in tape['events']],
            [e.seal([tape['x'][:j],tape['y'][:j],m]) for j,m in enumerate(tape['x'])])
        self.assertEqual(tape,r.buyer(lambda m:e.observe(graph,m)^invert))


if __name__=='__main__':
    unittest.main()
