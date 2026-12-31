"""Adversarial controls for the independent selection reader."""
import json
from pathlib import Path
import os
import unittest
from itertools import product
import numpy as np
if __package__:
    from . import selection_check as s
else:
    import selection_check as s


class Tests(unittest.TestCase):
    def test_conjunctions(self):
        # Literal brute force over global assignments on independent words.
        words=[[],[0,1],[2,3],[4,3],[0,3,9,10,14,47],[1,2,9,12],[4,19,20],
               [9,14,16],[3,16,49,43],[19,12,17,9,14,83],[3,0,16,51],[0,2,41,73]]
        for word in words:
            s.check_word(word)
            vector=s.accepted(tuple(sorted(word)))
            for i,rule in enumerate(s.MASKS):
                yes=False
                for values in product(range(2),repeat=4):
                    valid=True
                    for t in word:
                        if t<8:
                            slot=t//2
                            if i==2146 and (t&1) and slot:slot=(slot%3)+1
                            if values[slot]!=t%2:valid=False
                        else:
                            j=t-8
                            valid=valid and bool(rule[j//16]>>(2*values[j//4%4]+values[j%4])&1)
                        if not valid:break
                    if valid:
                        yes=True
                        break
                self.assertEqual(yes,vector[i])

    def test_early(self):
        x=[[],[0,1],[2,3],[1,2,9,12],[0,3,9],[3,4]]
        y=[0,1,0,1,1,0]
        prior=[1/7]*7
        a=s.prequential(x,y,prior)
        b=s.prequential(x,y[:3]+[1-t for t in y[3:]],prior)
        self.assertEqual(a[:4],b[:4])
        self.assertAlmostEqual(a[0][0],.5,places=12)
        self.assertEqual(a[0][1],[0,1])
        self.assertEqual(s.RANDOM,[4,0])

    def test_locks(self):
        root=Path(os.environ['JOINTS_DIR']) if 'JOINTS_DIR' in os.environ else Path(s.__file__).resolve().parents[1]
        record=json.loads(s.gzip.decompress((root/'learned-info.json.gz').read_bytes()))[0]
        row=record['arms']['live']['16']
        s.graph(row,row['info']['index'])
        raw=json.loads(row['raw'])
        raw['nodes'][6+9]=['combine',5,5]
        corrupt=json.dumps(raw,sort_keys=True,separators=(',',':'))
        with self.assertRaisesRegex(ValueError,'transition'):
            s.digital(corrupt,row['shift'],tuple(row['masks']),'intact')
        events=row['info']['forecasts']
        tape=json.loads(s.gzip.decompress((root/'tapes-info.json.gz').read_bytes()))[0]['data']
        events[6]['pair']=[1,1]
        with self.assertRaisesRegex(ValueError,'pre-answer'):
            s.validate_forecasts(tape['x'][:16],tape['y'][:16],
                                [(e['p'],e['pair']) for e in events],
                                [e['state'] for e in events],events)


if __name__=='__main__':
    unittest.main()
