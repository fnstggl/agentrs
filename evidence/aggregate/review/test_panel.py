"""Small checks of independent execution and corruption detection."""
import unittest
import numpy as np

if __package__:
    from . import panel as review
else:
    import panel as review


class TestPanel(unittest.TestCase):
    def test_program(self):
        from lab.indicator import assemble
        terms = (("store",2,0,7),("select",0,5,9),("plain",2,1,0),("store",4,9,0))
        raw = assemble(terms).dump().encode()
        self.assertEqual(review.compile_digest(terms),(review.digest(raw),len(raw)))
        modified = terms[:3]+(("store",4,0,9),)
        self.assertNotEqual(review.compile_digest(modified),review.compile_digest(terms))

    def test_held_bit(self):
        atom = ("store",2,0,6)
        w = (5,0,0,64)
        self.assertEqual(review.physical([atom],w),1)
        self.assertEqual(review.physical([atom],(5,1,0,64)),0)
        self.assertEqual(review.atoms([w])[0,review.ids([atom])[0]],1)

    def test_static_refutation(self):
        tape = list(zip(review.OPEN+review.CONTRAST,[8,0,8,6]))
        model = review.Posterior(tape)
        self.assertEqual(model.law.tolist(),[0,0,1])
        self.assertEqual(model.y.tolist(),[0,8,0,2])

    def test_half_and_rank(self):
        x = np.ones((16,8))
        np.testing.assert_allclose(review.ridge(x,np.arange(16)%9),np.ones(8))
        self.assertEqual(review.rounded(np.array([-.1,.49999999999999,8.1]),1).tolist(),[8,7,0])

    def test_head_and_scores(self):
        terms = review.NAMED[:8]
        records = list(zip(review.OPEN*8,[0,8]*8))
        post = review.Posterior(records)
        score = dict(hits=2,absolute=0,predictions="08",measured=16,head=[1]*8,flip=0)
        values = terms,16,post.x[:2],post.y[:2],post,0
        review.grade(score,*values)
        with self.assertRaisesRegex(ValueError,"scores"):
            review.grade(dict(score,predictions="07"),*values)
        with self.assertRaisesRegex(ValueError,"refit"):
            review.grade(dict(score,head=[0]*8),*values)


if __name__=="__main__":
    unittest.main()
