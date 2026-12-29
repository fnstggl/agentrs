"""Reconstruct each twin's reward algebraically, independently of the port."""
from pathlib import Path
import json
import unittest
import numpy as np
from lab.worlds.pairs import twins
from lab.value_audit import reduce,PRICES


class Published(unittest.TestCase):
    def test_pair_rewards(self):
        records=[json.loads(Path(f'value_{s}.json').read_text()) for s in range(101,109)]
        for r in records:
            seed=r['seed']
            self.assertEqual(r['verify']['fits'],32*6*4*4)
            rows={}
            for i,j,c,b,g,a,out in r['rows']:
                # Determine drivers from their truth tables for verification only.
                pair=twins(510000000+1000*seed+i,hidden=False)
                q=pair[0].goal
                ids=[next(k for k in range(6) if w.lamps(1<<k)[q]!=w.lamps(0)[q]) for w in pair]
                helpful=(b+j)%6 in ids
                self.assertEqual(out,[[int(x==min(ids)),int(helpful or x==min(ids))] for x in ids])
                self.assertEqual(a[5],int(helpful and c<500))
                self.assertEqual(a[3:5],[1,0])
                rows[i,j,c]=b,g,a
            for (i,j,c),(b,g,a) in rows.items():
                self.assertEqual(rows[i,j,30][:2],(b,g))
                self.assertEqual(rows[i,(j+1)%6,c][2][0],a[1])
        self.assertEqual(json.loads(json.dumps(reduce(records))),json.loads(Path('value_summary.json').read_text()))
