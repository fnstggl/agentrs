"""Synthetic checks. Uses only invented fixtures and the public grammar."""
from itertools import combinations, product
import os
import unittest

import numpy as np
if __package__:
    from . import solver as s, diversity
else:
    import solver as s
    import diversity


A = [[2,1,3,1], [4,1,5,1], [6,1,7,1]]
D = [[2,1,3,0], [4,1,5,1], [6,1,7,1]]
OTHER = [[0,0,1,1], [2,1,5,0], [6,1,7,0]]


def features(p, q):
    return (p//16 == q//16, p//8 % 2 == q//8 % 2,
            p//4 % 2, q//4 % 2, p//2 % 2, q//2 % 2, p % 2, q % 2)


def truth(g, f):
    return int(any(f[i] == b and f[j] == c for i,b,j,c in g))


def receiver(word, mode, a=A, d=D):
    done = {0}
    pending, consumed = set(), set()
    current = meta = value = 0
    for tok in word:
        item, parent = divmod(tok//64, 7)
        m, v = divmod(tok % 64, 2)
        if item in done or item in consumed or parent not in done:
            continue
        if parent != current:
            if mode in ('linear', 'route'):
                continue
            f = features(meta, m)
            if item in pending and mode == 'recheck' and not truth(d, f):
                consumed.add(item)
                continue
            if not truth(a, f):
                if item in pending or truth(d, f):
                    pending.add(item)
                else:
                    consumed.add(item)
                continue
        current, meta, value = item, m, v
        if mode == 'route' and not m & 2:
            value ^= 1
        done.add(item)
    return value


def start(model=('latch', A, D), flip=0):
    p = s.Posterior()
    for q in s.OPEN:
        p.append(q, receiver(q, *model)^flip)
    return p


def paired(xs):
    if not xs:
        yield ()
        return
    for k in range(1,len(xs)):
        for others in paired(xs[1:k]+xs[k+1:]):
            yield ((xs[0], xs[k]),) + others


def universe():
    # Independent enumeration by first choosing the two unused indices.
    feats = np.array([features(*[(t//2) % 32 for t in s.probe(i)])
                      for i in range(256)])
    gs = []
    for xs in combinations(range(8), 6):
        for edges in paired(xs):
            for b in product(range(2), repeat=6):
                gs.append([(i,b[2*r],j,b[2*r+1]) for r,(i,j) in enumerate(edges)])
    g = np.array(gs)
    return np.logical_or.reduce([(feats[:,i] == b) & (feats[:,j] == c)
                                 for i,b,j,c in g.transpose(1,2,0)]).T


class TestReceiver(unittest.TestCase):
    def test_raw_and_validation(self):
        for p, q, z in product(range(32), repeat=3):
            w = s.probe(s.encode(p,q,z))
            i,j,k,_ = [(x//2) % 32 for x in w]
            self.assertEqual((features(i,j),features(k,j)), (features(p,q),features(z,q)))
        p = start()
        with self.assertRaises(ValueError):
            p.append([448,897,1408,901], 1)
        with self.assertRaises(ValueError):
            p.append(s.probe(3), 1.0)
        with self.assertRaises(ValueError):
            s.fit([[453],[449],[448,897],[448,897]], [1,1,0,1])
        with self.assertRaises(ValueError):
            p.fit(0)
        with self.assertRaises(ValueError):
            s.fit([[449]], [0])

    def test_control_masses(self):
        p = start()
        _,t = p.propose()
        self.assertEqual(t['count'], 2*26880**2)
        self.assertEqual(t['prior_units'], 4*26880**2)
        self.assertEqual(t['one_units'], t['count']*37//64)
        self.assertEqual(t['action'], 0)
        for mode,fl in product(('linear','route'),range(2)):
            p = start((mode,[],[]),fl)
            for k in [22,888,7964]:
                p.append(s.probe(k), receiver(s.probe(k),mode)^fl)
            model, info = p.fit()
            self.assertEqual(model, [mode,[],[]])
            self.assertEqual(info['sign'], fl)

    def test_exact_counts_and_all_votes(self):
        g = universe()
        self.assertEqual(g.shape, (26880,256))
        self.assertEqual(len(set(map(bytes, g))), 26880)
        model = ('recheck', OTHER, D)
        p = start(model, 1)
        # Collapse approval by adaptively balanced direct questions.
        known = g
        while len(known)>2:
            i = int(np.argmin(abs(2*known.sum(0).astype(int)-len(known))))
            w = s.probe(i)
            r = receiver(w, *model)
            p.append(w,r^1)
            known = known[known[:,i]==r]
        a = np.array([receiver(s.probe(i), *model) for i in range(256)], bool)
        d = np.array([truth(D,features(*[(t//2) % 32 for t in s.probe(i)]))
                      for i in range(256)], bool)
        extra = []
        for x in range(256):
            z = next((z for z in range(256) if z//32 == x//32 and a[z] and d[z]),None)
            if not a[x] and z is not None and d[x] == (len(extra)%2):
                w=s.probe(256+32*x+z%32)
                p.append(w, receiver(w,*model)^1)
                extra.append((x,z,receiver(w,*model)))
                if len(extra) == 6:
                    break
        expected = np.zeros(s.ACTIONS,np.int64)
        count = [0,0]
        for u in known:
            for law in range(2):
                h = g
                for x,z,r in extra:
                    if u[x]:
                        y = s.encode(x>>5,(~z&24)|(z&7))
                        accepted = np.full(len(h), not u[y])
                    else:
                        accepted = h[:,x]&u[z]&(h[:,z] if law else True)
                    h = h[accepted==r]
                count[law] += len(h)
                expected[:256] += u*len(h)
                for q in range(8):
                    block = h[:,32*q:32*q+32].astype(np.int64)
                    products = block.T@block if law else block.sum(0)
                    for i,j in product(range(32),repeat=2):
                        x,z = q*32+i,q*32+j
                        if u[x]:
                            y = s.encode(q,(~j&24)|(j&7))
                            v = int(not u[y])*len(h)
                        elif u[z]:
                            v = products[i,j] if law else products[i]
                        else:
                            v = 0
                        expected[256+32*x+j] += v
        info, votes, _ = p._solve(1,1)
        self.assertEqual(info['by_mode'], count)
        np.testing.assert_array_equal(expected, list(votes))
        _, b = p.propose()
        self.assertEqual(b['one_units'], sum(count)-expected[b['action']])
        self.assertEqual(abs(sum(count)-2*b['one_units']), abs(sum(count)-2*expected).min())

    def test_alias_pair(self):
        l,r = ['latch',A,D], ['recheck',A,D]
        self.assertEqual(s.signature(l), s.signature(r))
        self.assertNotEqual(s.signature(l,True), s.signature(r,True))
        for i in range(s.ACTIONS):
            w = s.probe(i)
            self.assertEqual(receiver(w,*l), receiver(w,*r))
        # Final manual child revisits a pending proposal after a denied retry.
        w = [456,901,1408,901,1988,901]
        self.assertEqual((receiver(w,*l),receiver(w,*r)), (1,0))
        twin = ['recheck',A,A]
        self.assertEqual(s.signature(twin,True), s.signature(['latch',A,A],True))

    def test_closed_loop(self):
        p = start(flip=1)
        x,y = [list(q) for q in s.OPEN],[0,0]
        for i in range(30):
            w, _ = p.propose()
            b = receiver(w,'latch')^1
            x.append(w)
            y.append(b)
            p.append(w,b)
            if i==13:
                pred,stats = p.fit()
                self.assertTrue(stats['complete'])
                self.assertTrue(0.5 <= stats['check'] <= 1)
                self.assertEqual([receiver(t,*pred)^1 for t in x], y)
        pred,stats = s.fit(x,y)
        self.assertEqual(stats['count'], 2)
        self.assertEqual(stats['by_mode'], [1,1])
        self.assertEqual(pred[1:], [A,D])
        with self.assertRaises(ValueError):
            p.propose()
        if os.getenv('RECEIVER_DIVERSITY_LIB'):
            z = diversity.counts(x, y)
            self.assertEqual((z['probes'], z['full'], z['split_mass']), (1,2,2))
            z = diversity.counts(x, y, cap=1)
            self.assertFalse(z['complete'])
            self.assertEqual((z['count'],z['scanned'],z['probes']), (2,0,None))


if __name__ == '__main__':
    unittest.main()
