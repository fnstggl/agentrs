"""Planted faults against recorded development deployments."""
from copy import deepcopy
import unittest

if __package__:
    from . import deployed as d
else:
    import deployed as d


class Deployment(unittest.TestCase):
    def test_inputs(self):
        rows,_ = d.archive('live')
        d.membership(rows,'live')
        for bad in (rows[1:],rows+[rows[-1]],rows[:1]*2+rows[2:],rows[::-1]):
            with self.assertRaisesRegex(ValueError,'^membership$'):
                d.membership(bad,'live')

    def test_deployments(self):
        row = d.archive('live')[0][0]
        d.inspect(row)
        cases = [
            ('tape',lambda q:q.update(tape=42)),
            ('charge',lambda q:q.update(charge=447)),
            ('receipts',lambda q:q['paid'].pop()),
            ('paid action',lambda q:q['trace'][0].update(choice=0)),
            ('readings',lambda q:q['paid'][21].__setitem__(1,1001)),
            ('acquisition bill',lambda q:q['trace'][15].update(cost=0)),
            ('candidate bytes',lambda q:q['trace'][12].update(program='bad')),
            ('projected prediction',lambda q:q['trace'][8]['pred'].__setitem__(1,5)),
            ('replay',lambda q:q['audit'].update(hash='bad')),
            ('checkpoint',lambda q:q['bill']['live'].update(posterior='bad')),
            ('target',lambda q:q.update(target=None)),
            ('selection input',lambda q:q['bill']['live32'].update(input=q['bill']['suppress32']['input'])),
            ('selection input',lambda q:q['bill']['replay32'].update(input=q['bill']['live32']['input'])),
            ('integer branches',lambda q:q['bill']['integer'].update(branches=9001)),
            ('integer screen',lambda q:q['bill']['integer32'].update(snap_signatures=1001)),
            ('solver bill',lambda q:q['bill']['pooled'].update(words=1)),
            ('conventional proposal',lambda q:q['specs'].update(nnls=q['specs']['start'])),
            ('reference',lambda q:q['specs'].update(reference=q['specs']['start'])),
            ('arms',lambda q:q['caps']['16']['score'].pop('integer')),
            ('truth',lambda q:q['caps']['32']['gold'].pop()),
            ('program',lambda q:q['caps']['32']['outputs'].update(live=q['caps']['32']['outputs']['live32'])),
            ('program',lambda q:q['caps']['16']['outputs'].update(cut=q['caps']['16']['outputs']['sham'])),
            ('fresh fit',lambda q:q['caps']['32']['outputs'].update(live=q['caps']['16']['outputs']['live'])),
            ('predictions',lambda q:q['caps']['32']['outputs']['restore'][3].pop()),
            ('VM steps',lambda q:q['caps']['16']['outputs']['identity'].__setitem__(4,0)),
            ('endpoint',lambda q:q['caps']['16']['score'].update(live=128)),
            ('aliases',lambda q:q['caps']['32']['aliases'].update(identity='live')),
            ('aliases',lambda q:q['caps']['32']['aliases'].clear()),
            ('spec membership',lambda q:q['specs'].update(extra=q['specs']['live']))]
        for i,(expected,corrupt) in enumerate(cases):
            with self.subTest(i=i):
                bad = deepcopy(row)
                corrupt(bad)
                with self.assertRaisesRegex(ValueError,'^'+expected+'$'):
                    d.inspect(bad)

    def test_alternate(self):
        row = d.archive('special')[0][0]
        d.inspect(row)
        row['trace'][4]['pred'][0] = 5
        with self.assertRaisesRegex(ValueError,'^alternate forecast$'):
            d.inspect(row)


if __name__=='__main__':
    unittest.main()
