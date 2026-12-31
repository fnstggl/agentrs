"""Local conventional solver tests on invented independent trajectories."""
from random import Random
import unittest
if __package__:
    from . import rival,council_smoke as sample
else:
    import rival,council_smoke as sample


def forecast(receipts,positives,negatives):
    values=[0.]*8
    total=0
    for hits,false,code,mult in receipts:
        counts=(negatives-false,positives-hits,false,hits)
        if min(counts)<0 or not 0<=code<256 or mult<1:
            raise ValueError('invalid forecast')
        weighted=[]
        for reverse in (False,True):
            for f in (3,8,15):
                for m in (3,8,15):
                    a,b=(100-f,m) if reverse else (f,100-m)
                    factor=1
                    for k,v in zip(counts,(100-a,a,100-b,b)):
                        factor*=v**k
                    weighted.append((factor,(a,b)))
        den=100*sum(w for w,_ in weighted)
        for j in range(8):
            values[j]+=mult*(sum(w*q[(code>>j)&1] for w,q in weighted)/den)
        total+=mult
    return [v/total for v in values]


class Council(unittest.TestCase):
    opening=[[0]*9,[0]+[1]*8]

    def check(self,report,x,y):
        for k,model in enumerate(report['centers']):
            appeal,votes=model
            self.assertEqual(appeal,k==3)
            self.assertEqual(len(votes),3 if k>=2 else 1)
            for v in votes:
                self.assertEqual(v[0],0)
                self.assertEqual(sorted(v),list(range(25)))
            self.assertAlmostEqual(report['best_ll'][k],sample.head(model,x,y)[0],places=10)
        self.assertEqual(report['map'],report['centers'][report['conditional_family']])
        self.assertAlmostEqual(sum(report['family_mass']),1,places=11)
        self.assertEqual(sum(report['draws']),report['bank'])
        self.assertEqual(sum(report['proposals']),sum(report['moves']))
        self.assertTrue(all(a<=b for a,b in zip(report['accepted'],report['proposals'])))
        self.assertEqual(report['head_evaluations'],report['cells']*18)
        self.assertEqual(report['queries'],len(x))
        self.assertEqual(report['trajectories'],len(x)*(sum(report['scores'])+
                              int(report.get('positive_quota',-1)>=0)))

    def test_diagnostic(self):
        labels=[[0]*8,[1]+[0]*7]
        w,r=rival.buy_report(self.opening,labels)
        self.check(r,self.opening,labels)
        for i in range(32):
            for mode in range(4):
                bits=sample.bits(sample.artificial(819+i,mode),w)
                self.assertEqual(bits[3::2],[int(mode==3)]*3)
        for a,b in zip(r['family_mass'],(.4,.2,.2,.2)):
            self.assertAlmostEqual(a,b,places=11)
        self.assertEqual(rival.buy_report(self.opening,labels),(w,r))

    def test_adaptive(self):
        rng=Random(10417)
        x=self.opening+[[rng.randrange(25) for _ in range(9)] for _ in range(14)]
        for m in (0,2,3):
            g=sample.artificial(4331,m)
            y=[[v^int(rng.random()<.08) for v in sample.bits(g,w)] for w in x]
            word,report=rival.buy_report(x,y)
            self.check(report,x,y)
            self.assertEqual(word,report['word'])
            self.assertEqual(sum(a[-1] for a in report['forecasts']),192)
            pos=sum(sum(w) for w in y)
            actual=forecast(report['forecasts'],pos,8*len(x)-pos)
            for a,b in zip(actual,report['p']):
                self.assertAlmostEqual(a,b,places=11)
            self.assertLessEqual(report['reduction'],report['variance']+1.e-12)

    def test_rebuild(self):
        rng=Random(61599)
        x=self.opening+[[rng.randrange(25) for _ in range(9)] for _ in range(30)]
        g=sample.artificial(924,3)
        y=[sample.bits(g,w) for w in x]
        est,report=rival.solve_report(x,y)
        self.check(report,x,y)
        self.assertEqual(list(est),report['project'])
        self.assertAlmostEqual(sample.head(est,x,y)[0],report['project_ll'],places=10)
        self.assertLessEqual(report['distance'],report['map_distance'])
        option,second=rival.map_report(x,y)
        self.assertEqual(list(option),report['map'])
        self.assertEqual(second['family_log_evidence'],report['family_log_evidence'])
        self.assertEqual(second['centers'],report['centers'])

    def test_input(self):
        y=[[0]*8]*2
        for x in ([[-1]*9,[1]*9],[[True]*9,[1]*9],[[25]*9,[0]*9],[[0]*8,[1]*9]):
            self.assertRaises(ValueError,rival.solve_report,x,y)
        self.assertRaises(ValueError,rival.buy_report,self.opening,[[0]*8,[2]*8])
        self.assertRaises(ValueError,rival.buy_report,self.opening*16,y*16)
        self.assertRaises(ValueError,forecast,[[3,1,4,1]],2,7)


if __name__=='__main__':
    unittest.main()
