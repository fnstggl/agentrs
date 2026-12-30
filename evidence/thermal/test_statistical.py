"""Independent validation of the thermal solver interface and accounting."""
import unittest
from math import log

if __package__:
    from . import statistical
    from .stat_fixtures import check_graph,example,meter
else:
    import statistical
    from stat_fixtures import check_graph,example,meter


WEIGHTS = [1,2,3,4,4,3,2,1]
OLD = [[i,i,0] for i in range(8)]


class StatisticalChecks(unittest.TestCase):
    def check_bank(self,rows,w,noisy,cycles=1,steps=32):
        graphs,stats = statistical._run(rows,w,noisy,cycles,steps)
        self.assertEqual(len(graphs),len(stats['scores']))
        self.assertEqual(stats['best'],stats['scores'][0])
        self.assertEqual(stats['frames'],stats['simulations']*8*len(rows))
        self.assertEqual(stats['proposals'],24*steps*stats['cycles_used'])
        self.assertEqual(stats['complete'],0)
        self.assertEqual(stats['fallback'],int(not stats['support']))
        ranks = []
        for graph,record in zip(graphs,stats['scores']):
            check_graph(graph,rows,w,noisy,record)
            if stats['support']:
                self.assertEqual(record['violations'],0)
                if record['family']!='old':
                    ranks.append(-record['log_likelihood']+
                                 (log(56) if record['family']=='delayed' else 0))
            else:
                self.assertGreater(record['violations'],0)
                ranks.append(record['sse'])
        self.assertEqual(ranks,sorted(ranks))
        for name,n in [('immediate',47396),('delayed',73856)]:
            costs = stats['by_family'][name]
            self.assertEqual(costs['profile_simulations'],n*costs['profiles'])
            self.assertEqual(costs['starts'],12*stats['cycles_used'])
            self.assertEqual(costs['simulations'],costs['starts']+costs['proposals']-
                             costs['self']+costs['profile_simulations']+costs['transfers'])
        return graphs,stats

    def test_nonmultiple_widths(self):
        for n,noisy in [(7,False),(13,True),(24,True),(32,False)]:
            rows,w,_ = example(501,'delayed',n,noisy)
            self.check_bank(rows,w,noisy)

    def test_rounding_and_offset(self):
        tape = [[1]*8 for _ in range(8)]
        values = [40,80,100,120,120,120,120,120]
        self.assertEqual(meter(OLD,tape,WEIGHTS),values)
        for sign in (1,-1):
            commands = [[sign*x for x in row] for row in tape]
            expected = [sign*v for v in values]
            records = []
            for b in (-8,7):
                rows = [[commands,[b]+[b+v for v in expected]]]
                graphs,s = self.check_bank(rows,WEIGHTS,False)
                self.assertEqual(graphs[0],OLD)
                self.assertEqual(s['best']['log_likelihood'],0)
                records.append((graphs,s))
            self.assertEqual(*records)

    def test_noisy_ties_and_storage(self):
        zero = [[0]*8 for _ in range(8)]
        rows = [[zero,[0,-2,-1,0,1,2,-1,0,1]]]
        graphs,s = self.check_bank(rows,WEIGHTS,True)
        self.assertEqual(graphs[0],OLD)
        self.assertEqual(s['support'],65)
        self.assertEqual(s['archive_capped'],1)
        self.assertEqual(s['distinct_truncated'],1)
        self.assertEqual(s['best']['ones'],4)
        self.assertEqual(s['best']['twos'],2)
        self.assertAlmostEqual(s['best']['log_likelihood'],2*log(1/16)+4*log(4/16)+2*log(6/16))

    def test_infeasible_readings(self):
        zero = [[0]*8 for _ in range(8)]
        for noisy in (True,False):
            rows = [[zero,[0,3]+[0]*7]]
            graphs,s = self.check_bank(rows,WEIGHTS,noisy)
            self.assertEqual(len(graphs),3)
            self.assertEqual(s['fallback'],1)
            self.assertEqual(s['cycles_capped'],1)
            self.assertIsNone(s['best']['log_likelihood'])

    def test_public_api(self):
        rows,w,_ = example(700,'immediate',16,True)
        g,s = statistical.solve(rows,w)
        check_graph(g,rows,w,True,s['best'])
        self.assertEqual(s['steps'],8192)
        self.assertEqual(s['cycles_limit'],48)

    def test_validation(self):
        zero = [[0]*8 for _ in range(8)]
        for rows in ([],[[zero,[0]*8]],[[zero,[-99]+[100]*8]],[[zero[:7],[0]*9]],
                     [[[[False]*8]*8,[0]*9]],[[[[2]*8]*8,[0]*9]]):
            with self.assertRaises(ValueError):
                statistical.solve(rows,WEIGHTS)
        with self.assertRaises(ValueError):
            statistical.solve([[zero,[0]*9]],[1]*8)


if __name__=='__main__':
    unittest.main()
