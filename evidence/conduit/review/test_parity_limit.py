"""Direct path and corruption checks for the population bounds."""
import itertools
import json
from pathlib import Path
import unittest
if __package__:
    from . import parity_limit as p
else:
    import parity_limit as p


def minterms():
    words=[]
    for lane in range(3):
        for steps in itertools.product((0,1),repeat=5):
            j=lane
            q=0
            for k,d in enumerate(steps):
                q|=1<<(6*k+2*j+d)
                j=(j+d)%3
            words.append(q)
    return words


class TestLimit(unittest.TestCase):
    def test_path_labels(self):
        terms=minterms()
        self.assertEqual(len(set(terms)),96)
        result=p.certificate(p.PACK)
        for row in result['parity_witness']:
            w=row['through']
            self.assertEqual(row['outcome'],int(any((w&t)==t for t in terms)))
            a,b=row['staged']
            self.assertEqual((a&4095)|(b&~4095),w)
            self.assertEqual(row['outcome'],int(sum(row['bits'])%2==0))

    def test_oversubscribed(self):
        with self.assertRaises(AssertionError):
            p.certificate(p.PACK*2)

    def test_no_parity(self):
        with self.assertRaises(AssertionError):
            p.certificate([(1,2,0,53,2,5,127449)])

    def test_receipts(self):
        root=Path(__file__).resolve().parent
        data=json.loads((root/'parity_limit.json').read_text())
        self.assertEqual(p.certificate(p.PACK),data['packing'])
        self.assertEqual(p.density(),data['density'])
        extra=json.loads((root/'rectangle_limit.json').read_text())
        self.assertEqual(extra['minimum_errors'],extra['packed']-extra['lost'])
        self.assertEqual(extra['lost'],24*1200000)
        self.assertAlmostEqual(extra['minimum_errors']/(1<<30),extra['through'],places=11)
        self.assertAlmostEqual(15*extra['through']/16,extra['staged'],places=11)


if __name__=='__main__':
    unittest.main()
