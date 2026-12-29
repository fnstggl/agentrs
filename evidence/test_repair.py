import unittest
import numpy as np
import json
from pathlib import Path
from lab.worlds.pairs import twins
from lab.repair import summary
from collections import Counter


class Repair(unittest.TestCase):
    def test_records(self):
        data=list(map(json.loads,Path('repair.jsonl').read_text().splitlines()))
        totals={k:Counter() for k in ('old','veto','expanded')}
        for record in data:
            base=750000000+record['seed']*1000
            rng=np.random.default_rng(base)
            self.assertEqual(record['nonzero'],0)
            self.assertEqual(len(record['rows']),16)
            total=0
            for i,arms in enumerate(record['rows']):
                pair=twins(base+i,hidden=bool(i%2))
                k=int(rng.integers(2))
                w=pair[k]
                rules=[t.laws[w.goal] for t in pair]
                drivers=[next(j for j in range(6) if ((f>>(1<<j))^f)&1) for f in rules]
                for name,(hit,cost,seq) in arms.items():
                    self.assertTrue(0<len(seq)<=4 and (len(seq)==4 or seq[-1]=='8'))
                    self.assertNotIn('8',seq[:-1])
                    self.assertTrue(seq.count('6')<=1 and '7' not in seq)
                    self.assertEqual(cost,sum(5 if j<6 else 30 if j==6 else 0 for j in map(int,seq)))
                    total+=cost
                    choose=drivers[k]==min(drivers)
                    latch=0
                    for j in map(int,seq):
                        if j<6:
                            latch^=1<<j
                        if j==6:
                            z=w.base^w.movement[latch]
                            useful=((rules[0]^rules[1])>>z)&1
                            choose|=useful
                            if name in totals:
                                totals[name]['useful' if useful else 'useless' if latch else 'start']+=1
                    self.assertEqual(choose,hit)
            self.assertEqual(record['bill']['fees'],512*240+total)
        self.assertEqual(totals['old']['start'],55)
        self.assertEqual(totals['expanded'],{'useful':111})
        self.assertEqual(totals['veto']['useful'],90)
        self.assertEqual(summary(data),json.loads(Path('repair_summary.json').read_text()))
