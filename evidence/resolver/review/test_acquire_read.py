"""Meter and precommitment checks of the earned active trials."""
import json
from pathlib import Path
import unittest
if __package__:
    from . import acquire_read as a
else:
    import acquire_read as a
m=a.m
t=a.t


class Scheduled(unittest.TestCase):
    def test_term_predictions(self):
        data=json.loads(Path('resolver/learning.json').read_bytes())
        terms=t.codebook(data)
        for size in (1,16,31):
            sha,voting,offers,values=a.candidates(size,terms)
            self.assertEqual(m.sha(offers),sha)
            self.assertEqual(m.sha(values.astype(float).tobytes()),voting)
            for i in (0,10,20,65,95,181,255):
                self.assertEqual(t.answers(terms,tuple(offers[i])),
                                 m.sha(values[i,1:].astype('int8').tobytes()))

    def test_undo(self):
        a1=[[9,7],[25,7],[9,1023]]*2
        b=t.revised(a1,'sham')
        self.assertNotEqual(a1,b)
        self.assertEqual(t.revised(b,'sham'),a1)
        self.assertEqual(t.revised(a1,'cut')[:3],[[8,7],[24,7],[9,1023]])


if __name__=='__main__':
    unittest.main()
