import unittest
import numpy as np
from . import buyer,model,host
from .compile import key,build,normalize,validate


class Test(unittest.TestCase):
    def test_code(self):
        h=81141
        start,passive,late=host.public(h)
        src=host.words(h,'coded',7,4)
        plan=buyer.fixed(start,src)
        for g,f in host.group(h).values():
            for x,q in zip(src,plan[1:]):
                v=host.read(g,0,q)
                self.assertEqual([(v>>i)&1 for i in range(4)],
                    [host.read(g,0,[z]+[192]*31) for z in x])
            if not g[2]:
                self.assertEqual(host.read(g,0,plan[0]),2*host.read(g,0,start[1]))

    def test_fits(self):
        h=90361
        a,b,c=host.public(h)
        g,f=host.group(h)['recovery']
        rows=[[q,host.read(g,f,q)] for q in a+b+c]
        bank,stats=model.solve(rows)
        self.assertEqual(len(model.library()),7982)
        for spec in bank.values():
            validate(spec)
            self.assertEqual([build(spec).run(q)[-1] for q in a+b+c],model.predict([spec],a+b+c)[0].tolist())
        self.assertTrue(model.fits(g,rows))
        self.assertLessEqual(stats['best'],min(t['loss'] for m in ('library','random') for t in stats[m]['starts']))

    def test_live(self):
        h=74438
        start,passive,late=host.public(h)
        src=host.words(h,'coded',7,4)
        pair=[]
        for g,f in host.group(h).values():
            paid,log=buyer.buy('active',start,passive,src,lambda q:host.read(g,f,q))
            norm,head=normalize(paid)
            self.assertTrue(model.fits(g,norm))
            for i,v in enumerate(log['log'],8):
                d=v['decision']
                self.assertEqual(v['seal'],buyer.sha(d))
                self.assertEqual(d['prefix'],buyer.sha(paid[:i]))
                self.assertEqual(d['question'],paid[i][0])
                self.assertGreaterEqual(d['entropy']+1e-11,max(d['passive'],d['fixed']))
                self.assertAlmostEqual(sum(d['expected']),1)
                self.assertEqual(d['count'],482)
            if f:
                self.assertTrue(all(v['prob']==1. for v in log['log']))
            if g!=host.group(h)['keep'][0]:
                pair.append(log['log'][0]['seal'])
        self.assertEqual(len(pair),2)
        self.assertEqual(pair[0],pair[1])


if __name__=='__main__':
    unittest.main()
