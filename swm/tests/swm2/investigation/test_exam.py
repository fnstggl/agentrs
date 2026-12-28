"""Identity of examinations and the tuned mixture of conventional learners (ledger V37)."""
import numpy as np

from swm2.investigation import classic as K
from swm2.investigation import exam as X


def test_a_copied_problem_is_found_whatever_the_order_of_rows_and_columns():
    r = np.random.default_rng(0)
    A = r.normal(size=(40, 6))
    A[3, 2] = np.nan
    assert X.signature(A) == X.signature(A[r.permutation(40)][:, r.permutation(6)])
    B = A.copy()
    B[5, 1] += 0.01
    assert X.signature(A) != X.signature(B) and X.signature(A) != X.signature(A[:39])


def test_examinations_of_invented_problems_are_told_apart_by_content():
    a, b, c = X.Exam("mech", 4, 0), X.Exam("newmech", 4, 0), X.Exam("mech", 4, 1)
    assert a.ids == b.ids == c.ids                                                           # row numbers only: the old identity was blind here
    assert len({a.content, b.content, c.content}) == 3 and a.content == X.Exam("mech", 4, 0).content
    assert not set(a.each) & set(c.each)


def test_mixture_weights_are_the_optimum_and_never_worse_than_the_best_member():
    r = np.random.default_rng(1)
    P = r.uniform(0.05, 0.95, (4, 30, 20))
    P[3] = P[0]                                                                              # a double brings nothing
    w, loss = K.shares_of(P), lambda w: -np.log(w @ P.reshape(4, -1)).mean()
    assert abs(w.sum() - 1) < 1e-6 and (w >= 0).all()
    assert loss(w) <= min(loss(np.eye(4)[i]) for i in range(4))
    assert loss(w) <= min(loss(q) for q in r.dirichlet(np.ones(4), 3000)) + 1e-4


def test_an_examination_names_the_mixture_it_used():
    m = [["forest", {"min_samples_leaf": 1}, 0.6], ["shares", {}, 0.4]]
    assert K.choice(m) == K.choice([list(x) for x in m]) and K.choice(m) != K.choice([m[0], ["shares", {}, 0.41]])
