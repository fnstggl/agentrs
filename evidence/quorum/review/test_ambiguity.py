from itertools import combinations
import unittest
if __package__:
    from . import ambiguity as proof,posterior_limits as m
else:
    import ambiguity as proof,posterior_limits as m


class Information(unittest.TestCase):
    def test_triples(self):
        proof.once_test()
        for omit in range(11):
            self.assertEqual(220,len({proof.signature(t)&~(1<<omit) for t in m.TRIPLES}))

    def test_temporal(self):
        self.assertEqual(proof.local_test()['gap_bits_at_3_5'],[5888,5376])
        self.assertEqual(proof.sign_test()['head_at_16_32'],[1,0])

    def test_model_risk(self):
        outcomes=[m.truth(proof.block_rows(p),'Lag') for p in proof.MATCHINGS]
        a=m.loss(outcomes,m.DOMAIN)
        self.assertEqual(a,[1,3,3,3*m.BITS//4,m.BITS,3])
        self.assertEqual(proof.block_test()['best_bit'],.75)

    def test_packing(self):
        for law in m.RULES:
            rows=proof.local_rows(2)
            a,b=m.truth(rows,law)
            for x in (0,12,77,477,1028,2047,2056,3423,4095):
                history=proof.pulse(rows,law,x)
                for bits,n in ((a,2),(b[:12],3),(b[12:],5)):
                    key=min(x,4095-x)
                    board=sum(((val>>key)&1)<<j for j,val in enumerate(bits))
                    if x>=2048:board^=4095
                    self.assertEqual(history[n-1],board)

    def test_full_disclosures(self):
        rows=proof.local_rows(1)
        for law in m.RULES:
            reports=m.population(rows,0,law)
            self.assertEqual(len(reports),495 if law=='Lag' else 165)
            seen=m.loss(reports,m.DOMAIN)
            if law=='Once':self.assertEqual(seen,[165,0,0,0,0,1])
            if law=='Lag':self.assertGreater(seen[3],0)
        for name,x in m.designs().items():
            self.assertEqual(m.union(x).bit_count(),30,name)


if __name__=='__main__':
    unittest.main()
