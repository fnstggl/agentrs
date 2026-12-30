"""Break tests on one unchanged and one changed public panel transaction."""
from copy import deepcopy
import unittest

if __package__:
    from . import panel_check as p
else:
    import panel_check as p


class PanelAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,_ = p.group(0)
        cls.changed,cls.keep = rows[0],rows[2]

    def test_deploy(self):
        for row in (self.changed,self.keep):
            costs,masks = p.inspect(row)
            self.assertEqual(len(masks['16']),25)
            self.assertEqual(len(masks['32']),45)
            self.assertEqual(costs['live'],row['bills']['live']['steps'])

    def test_interventions(self):
        x = self.changed
        for name in ('cut','sham','identity','restore'):
            graphs = deepcopy(x['graphs'])
            g = graphs[name]
            g[0][0] = (g[0][0]+1)%len(g)
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,name):
                p.controls(x['base'],x['path'][-1]['selected'],graphs)

    def test_ledger(self):
        for path,value,error in [
            ('tape',0,'allocation'),
            ('buyer.events.0.receipt','wrong','purchases'),
            ('buyer.bill.fee',0,'purchases'),
            ('paid.30.1.1',-1,'ordered transcript'),
            ('audit.digest','x','identity digest'),
            ('bills.cold.previous','x','restart'),
            ('bills.suppress.rows','x','evidence'),
            ('bills.reopen.steps',0,'advances'),
            ('bills.witness.expanded',-1,'cost witness'),
            ('bills.enumerate.steps',-1,'enumeration'),
            ('results.16.live.vm','wrong','D01 grades live'),
            ('results.32.start.hash','wrong','D01 grades start'),
            ('results.32.filtered.correct',-1,'D01 grades filtered'),
            ('results.32.cold32.labels.1',-1,'D01 grades cold32')]:
            x = deepcopy(self.changed)
            place = x
            *fields,key = [int(v) if v.isdigit() and v not in ('16','32') else v
                           for v in path.split('.')]
            for field in fields:
                place = place[field]
            place[key] = value
            with self.subTest(field=path),self.assertRaisesRegex(ValueError,error):
                p.inspect(x)

    def test_necessary_split(self):
        row = p.group(0)[0][9]
        self.assertEqual((row['key'],row['kind']),(967602,'nested'))
        data = row['paid']
        self.assertEqual((data[10][0][:2],data[10][1][0],data[10][1][2]),([0,3],3,2))
        edge,live = (row['graphs'][name] for name in ('edges','live'))
        self.assertEqual((p.r.path(edge,[])[-1],p.r.path(edge,[0,3])[-1]),(0,0))
        self.assertEqual((p.r.path(live,[])[-1],p.r.path(live,[0,3])[-1]),(0,6))
        result = row['results']['16']
        self.assertTrue(p.r.minimal(live,result['live']['labels']))
        self.assertEqual(set(s for w,y in data[:16] for s in p.r.path(live,w)),set(range(7)))
        self.assertEqual(result['live']['correct'],4**9)
        self.assertEqual(result['cut']['correct'],185174)
        self.assertEqual(result['live'],result['broad'])
        self.assertEqual(result['live'],result['witness'])

    def test_controls(self):
        counts = dict(nonminimal=0,duplicate=0,buyer_cap=0,combined=[0,0])
        for h in range(8):
            for row in p.group(h)[0]:
                gs = row['graphs']
                counts['duplicate'] += int(gs['buyer']==gs['witness'])
                counts['buyer_cap'] += int(row['buyer']['bill'].get('capped',0)>0)
                live = row['results']['16']['live']
                if (row['kind']=='compound' and live['exact'] and len(gs['live'])>len(gs['start'])):
                    self.assertFalse(p.r.minimal(gs['live'],live['labels']))
                    reached = [0]
                    for s in reached:
                        for t in gs['live'][s]:
                            if t not in reached:
                                reached.append(t)
                    self.assertEqual(len(reached),len(gs['live']))
                    counts['nonminimal'] += 1
                for j,name in enumerate(('enumerate','enumerate32')):
                    bill = row['bills'][name]
                    amount = bill['steps']
                    if not bill['base']:
                        amount += sum(bill[k]['ranking_steps'] for k in ('broad','filtered'))
                        amount += sum(bill['filter'].get(k,0) for k in ('refinement_edges','pair_edges'))
                    counts['combined'][j] = max(counts['combined'][j],amount)
        self.assertEqual(counts,dict(nonminimal=96,duplicate=512,buyer_cap=41,combined=[3825565,3755973]))

    def test_unseen(self):
        g = [[1]*4,[2]*4,[3]*4,[4]*4,[5]*4,[0]*4]
        row,seen = p.fitted(g,[[[0],[1,3]],[[1],[1,2]]],dict(graph=g,labels=[0]*6))
        self.assertEqual(row['labels'],[1,2,0,0,0,0])
        self.assertEqual(seen,[True,True,False,False,False,False])


if __name__=='__main__':
    unittest.main()
