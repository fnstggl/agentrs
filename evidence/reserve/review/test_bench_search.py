"""Independent arithmetic and adversarial tests for reservation search diagnostics."""
import random
import unittest
if __package__:
    from . import bench_search as s
else:
    import bench_search as s

h = s.h


class Checks(unittest.TestCase):
    def test_fit_and_perturbations(self):
        rng = random.Random(75937)
        for mode in ('reserve','fill'):
            m = h.model(mode,rng.sample(h.PAIRS,24))
            words = [list(k) for k in h.OPEN]+[
                [rng.randrange(25) for _ in range(14)] for _ in range(14)]
            y = [h.display(h.play(w,m),1) for w in words]
            data = s.observations(words,y)
            self.assertEqual(s.objective(m,data),0)
            neighbors = list(s.perturb.neighbors(m))
            self.assertEqual(len({g for _,g in neighbors}),780)
            variants = [m]+[v for _,v in rng.sample(neighbors,24)]
            if mode=='reserve':
                actual = s.binary_losses(data,variants)
            else:
                actual = [s.occupancy(data,v) for v in variants]
            self.assertEqual(actual,[s.objective(v,data) for v in variants])
            for value,v in zip(actual,variants):
                self.assertEqual(value==0,h.evaluate(words,v)==h.evaluate(words,m))

    def test_rank_sign(self):
        jobs = [(0,1),(1,2),(0,2)]
        jobs.extend(p for p in h.PAIRS if p not in jobs)
        forest = h.model('reserve',jobs[:24])
        full = h.model('fill',jobs[:24])
        x = [list(k) for k in h.OPEN]+[[1,2,3]+[0]*11]
        def replies(m):
            return s.observations(x,[h.play(w,m) for w in x])
        self.assertEqual(s.objective(forest,replies(full)),2)
        self.assertEqual(s.objective(full,replies(forest)),1)
        self.assertEqual(s.longer(replies(forest)),72)
        self.assertEqual(s.longer(replies(full)),72)


if __name__=='__main__':
    unittest.main()
