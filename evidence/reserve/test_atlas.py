"""Synthetic traces for the saturating template rule."""
import itertools
import unittest
try:
    from . import atlas, test_rival as fixtures
except ImportError:
    import atlas, test_rival as fixtures


class Check(unittest.TestCase):
    def test_measurement(self):
        # Vertex introduction along a path. Check all 45 possible test pairs,
        # including repeated labels from the template, by direct rematching.
        path=[(i,i+1) for i in range(9)]
        for edge in itertools.combinations(range(10),2):
            labels=path+[edge]*(edge not in path)
            other=[p for p in itertools.combinations(range(10),2) if p not in labels]
            model=dict(kind='fill',jobs=labels+other[:24-len(labels)])
            q=labels.index(edge)+1
            response=fixtures.observed(model,[q,q,1,1,*range(2,10),0,0])
            self.assertEqual(response[:2],[1,1])
            self.assertEqual(2-sum(response[2:4]),sum(j<2 for j in edge))
            self.assertEqual(response[4:12],[int(j not in edge) for j in range(2,10)])

    def test_acquisition(self):
        for seed in (2,5,12):
            truth=fixtures.fixture(seed,'fill')
            flip=seed%2
            x=[[0]*14,[1]+[0]*13]
            y=[fixtures.observed(truth,w,flip) for w in x]
            while len(x)<32:
                w,bill=atlas.buy(x,y)
                self.assertTrue(len(w)==len(bill['p'])==14)
                self.assertTrue(all(0<=z<=1 for z in bill['p']))
                x.append(w)
                y.append(fixtures.observed(truth,w,flip))
                if len(x) in (16,32):
                    answer=atlas.solve(x,y)
                    self.assertTrue(answer['work']['atlas']['recognized'])
                    self.assertEqual([fixtures.observed(answer,t,flip) for t in x],y)
                    self.assertEqual(len(set(map(tuple,answer['jobs']))),24)
            self.assertEqual(atlas.buy(x[:9],y[:9])[0],x[9])
            self.assertEqual(answer,atlas.solve(x,y))

    def test_other_families(self):
        for mode in ('public','single','reserve','fill'):
            model=fixtures.fixture(94,mode)
            x=[[0]*14,[1]+[0]*13]+[[(k*13+j)%24+1 for j in range(14)] for k in range(14)]
            y=[fixtures.observed(model,t) for t in x]
            r=atlas.solve(x,y)
            self.assertEqual(r,fixtures.rival.solve(x,y))


if __name__=='__main__':
    unittest.main()
