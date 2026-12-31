"""Synthetic exhaustive checks of the direct-only buyer and agreement ranker."""
from functools import lru_cache
from itertools import combinations
import unittest
import numpy as np

if __package__:
    from . import approval
else:
    import approval

G = 26880
A = [[0,1,1,1],[2,1,3,1],[4,1,6,1]]
D = [[0,0,3,0],[1,1,6,1],[2,0,7,0]]
MODES = ('latch','recheck')


def contexts(c):
    u,r = divmod(c-256,32) if c>=256 else (c,c%32)
    p,q,s = (u%32)^24,u//32,r^24
    def encode(v,w):
        return 32*(w%8)+16*int(v//16==w//16)+8*int(v//8%2==w//8%2)+v%8
    return encode(p,q),encode(s,q),encode(q,s)


X,Z,Y = np.asarray([contexts(c) for c in range(256,8448)]).T


@lru_cache(1)
def table():
    terms = [[i,b,j,d] for i in range(8) for b in (0,1) for j in range(i+1,8) for d in (0,1)]
    rules = [[a,b,c] for a,b,c in combinations(terms,3)
             if len(set(a[::2]+b[::2]+c[::2]))==6]
    features = []
    for code in range(256):
        p,q = code%32^24,code//32
        features.append([p//16==q//16,p//8%2==q//8%2,p//4%2,q//4%2,p//2%2,q//2%2,p%2,q%2])
    f = np.array(features).T
    fired = {tuple(t):(f[i]==u)&(f[j]==v) for t in terms for i,u,j,v in [t]}
    answers = np.array([fired[tuple(a)]|fired[tuple(b)]|fired[tuple(c)] for a,b,c in rules])
    return rules,answers


def predict(m,a,d):
    return np.concatenate([a,np.where(a[X],~a[Y],d[X]&a[Z]&(d[Z] if m else True))])


def synth(mode,flip):
    rules,truth = table()
    actual = predict(mode,truth[rules.index(A)],truth[rules.index(D)])
    buyer = approval.Posterior()
    x,y = [],[]
    for i in range(32):
        if i<2:
            w,z = list(approval.solver.OPEN[i]),1
        else:
            w,stats = buyer.propose()
            z = int(actual[stats['action']])
        x.append(w)
        y.append(z^flip)
        buyer.append(w,y[-1])
    return x,y,buyer.data


def exhaustive(data):
    rules,truth = table()
    candidates = np.ones(G,dtype=bool)
    for c,v in data:
        if c<256:
            candidates &= truth[:,c]==v
    forecasts,models = [],[]
    for m in range(2):
        for i in np.flatnonzero(candidates):
            a = truth[i]
            valid = np.ones(G,dtype=bool)
            for c,v in data:
                if c<256:
                    continue
                x,z,y = contexts(c)
                result = ~a[y] if a[x] else truth[:,x]&a[z]&(truth[:,z] if m else True)
                valid &= result==v
            for j in np.flatnonzero(valid):
                models.append([MODES[m],rules[i],rules[j]])
                forecasts.append(predict(m,a,truth[j]))
    matrix = np.stack(forecasts)
    votes = matrix.sum(axis=0)
    scores = np.where(matrix,votes,len(matrix)-votes)
    pairs = list(zip(scores[:,:256].sum(1).tolist(),scores[:,256:].sum(1).tolist()))
    best = max(pairs)
    return models[pairs.index(best)],best,len(models),pairs.count(best)


class Approval(unittest.TestCase):
    def test_stages(self):
        rules,truth = table()
        self.assertEqual(len(rules),G)
        actual = predict(0,truth[rules.index(A)],truth[rules.index(D)])
        for flip in (0,1):
            buy,base = approval.Posterior(),approval.solver.Posterior()
            for q in approval.solver.OPEN:
                buy.append(q,1-flip)
                base.append(q,1-flip)
            candidates = truth
            seen = set()
            quiet = True
            for _ in range(14):
                word,stats = buy.propose()
                votes = candidates.sum(0)*(2*G)
                mass = (len(candidates)+G*int(quiet))*2*G
                c = min((i for i in range(256) if i not in seen),key=lambda i:abs(mass-2*votes[i]))
                self.assertTrue(stats['direct_only'])
                self.assertEqual((stats['action'],stats['ranked_queries'],stats['prior_units'],stats['one_units']),
                                 (c,256-len(seen),mass,mass-votes[c] if flip else votes[c]))
                self.assertEqual(word,approval.solver.probe(c))
                seen.add(c)
                quiet = quiet and not actual[c]
                candidates = candidates[candidates[:,c]==actual[c]]
                for b in buy,base:
                    b.append(word,int(actual[c])^flip)
            for _ in range(4):
                a,u = buy.propose()
                b,v = base.propose()
                u.pop('cpu_ns')
                v.pop('cpu_ns')
                self.assertEqual((a,u),(b,v))
                for t in buy,base:
                    t.append(a,int(actual[u['action']])^flip)

    def test_agreement(self):
        for m in (0,1):
            x,y,data = synth(m,m)
            for n in (28,31,32):
                chosen,stats = approval.fit(x[:n],y[:n])
                target,score,total,ties = exhaustive(data[:n-2])
                worked = stats['work']
                self.assertEqual(chosen,target)
                self.assertEqual((worked['direct_agreement'],worked['fork_agreement']),score)
                self.assertEqual((total,ties,m),(stats['count'],worked['fork_ties'],stats['sign']))
                self.assertEqual(worked['fork_candidates'],worked['direct_models'])
            _,stats = approval.fit(x[:16],y[:16])
            self.assertEqual(stats['work']['direct_ties'],2)
            self.assertEqual(stats['work']['direct_models'],4*G)

    def test_controls(self):
        for flip in (0,1):
            x = list(approval.solver.OPEN)
            for k in ('linear','route'):
                y = [1-flip,int(k=='linear')^flip]
                m,s = approval.fit(x,y)
                self.assertEqual((m,s['sign'],s['engineering']),([k,[],[]],flip,True))
        with self.assertRaises(ValueError):
            approval.fit([[453],[449],[448,897],[448,897]],[1,1,1,0])


if __name__=='__main__':
    unittest.main()
