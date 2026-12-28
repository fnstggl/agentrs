"""Operations nobody gave the learner (invent.py)."""
import numpy as np
import torch

from swm2.v3cpu import invent as IN
from swm2.v3cpu import lives as LI
from swm2.v3cpu import programs as PG
from swm2.v3cpu import relations as RE
from swm2.v3cpu import space as SP


def test_evidence_is_that_of_the_programs_and_has_a_gradient():
    r = np.random.default_rng(0)
    y = r.integers(0, 3, 32)
    Z = r.normal(size=(5, 32)) + y * [[0], [1], [2], [0], [.5]]
    Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, ddof=1, keepdims=True)
    t = torch.tensor(Z, dtype=torch.float32, requires_grad=True)
    e = IN.evidence(t, torch.as_tensor(y)[None].expand(5, -1), torch.full((5,), 3))
    np.testing.assert_allclose(e.detach().numpy(), PG.alone(Z, y, 3), atol=2e-2)
    e.sum().backward()
    assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def origin(seed, u, T=5, d=4, n=32):
    """Labels follow from u(input i, input j); what is on record is that the pair matters a little"""
    r = np.random.default_rng(seed)
    i, j = r.permutation(d)[:2]
    l = type("L", (), {})()
    l.past, l.record = [], {}
    for _ in range(T):
        X = r.normal(size=(n, d))
        z = u(X[:, i], X[:, j])
        l.past.append((X, (z > np.median(z)).astype(int), 2))
    for a in range(d):
        for b in range(a + 1, d):
            l.record[("add", a, b)] = [1.0 if {a, b} == {i, j} else 0.0]
    return IN.Origin(l, pairs=3)


def test_an_operation_is_invented_validated_and_kept_only_where_there_is_one():
    u = LI.UNKNOWN["length"]
    v = IN.Vocabulary(starts=3, back=2)
    v.origins = [origin(s, u) for s in range(8)]
    v.consolidate(most=1)
    assert v.log[-1]["kept"] and list(v.words) == ["new1"]
    fresh = [origin(100 + s, u) for s in range(4)]
    assert (IN.worth(v.words["new1"], fresh) > 5).all()                                      # it explains origins it has never seen
    before = [o.best() for o in v.origins]
    r = np.random.default_rng(9)
    n = IN.Vocabulary(starts=2, back=2)
    n.origins = [origin(200 + s, lambda a, b: r.normal(size=len(a))) for s in range(6)]        # labels without any cause
    n.consolidate(most=1)
    assert not n.words and n.log[-1]["stage"] == "propose" and not n.log[-1]["kept"]
    assert before[0] == v.origins[0].best()


def test_a_word_is_tried_like_every_other_operation():
    torch.manual_seed(0)
    m = RE.Relations(D=6, K=2, M=2)
    u, r = LI.UNKNOWN["wave"], np.random.default_rng(3)
    told, plain = PG.Library(m, words={"wave": u}), PG.Library(m)
    for _ in range(5):
        X = r.normal(size=(32, 4))
        y = (u(X[:, 2], X[:, 0]) > 0).astype(int)
        for l in (told, plain):
            l.rest(X, y, 2, np.ones(4, bool))
    assert ("wave", 2, 0) in told.kept and ("wave", 0, 2) in told.record and not any("wave" in str(p) for p in plain.record)
    assert told.quantities(X, 6).shape == (32, 6)


def test_a_learned_space_finds_an_operation_from_one_origin():
    """A tiny space, trained here for seconds; the operation is not among the practice functions"""
    s = SP.train(0, steps=700, B=64, d=6, width=48)
    u = LI.UNKNOWN["length"]
    op, _ = SP.find(s, [origin(1, u, T=8)], tries=64, steps=25)
    fresh = [origin(300 + i, u) for i in range(3)]
    free = IN.fit([origin(1, u, T=8)], 0, steps=40)
    assert IN.worth(op, fresh).mean() > 5 and IN.worth(op, fresh).mean() > IN.worth(free, fresh).mean()
    a, b = np.random.default_rng(0).normal(size=(2, 7))
    np.testing.assert_allclose(op(a, b), op(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).numpy(), atol=1e-5)      # as a word and with a gradient the same function


def test_the_operation_of_an_origin_pays_for_its_own_fit():
    torch.manual_seed(0)
    s = SP.Space(d=4, width=16).requires_grad_(False)                                        # untrained: nothing worth inventing
    m, r = RE.Relations(D=6, K=2, M=2), np.random.default_rng(3)
    l = PG.Library(m, space=s, at=(2,))
    for _ in range(3):
        l.rest(r.normal(size=(32, 3)), r.integers(0, 2, 32), 2, np.ones(3, bool))
    assert l.extra >= 2 and any("here" in repr(p) for p in l.record) and not any("here" in repr(p) for p in l.kept)
    assert PG.Library(m, words={"x": s}).words is not l.words


def test_what_was_fitted_to_an_origin_is_not_counted_as_known_there():
    l = type("L", (), {})()
    r = np.random.default_rng(0)
    l.past = [(r.normal(size=(32, 3)), r.integers(0, 2, 32), 2)]
    l.record = {("add", 0, 1): [2.0], ("here", 1, 2): [30.0], ("here", 0, 1): [25.0]}
    o = IN.Origin(l)
    assert o.best() == 2.0 and o.pairs[0] == (1, 2)


def test_a_world_of_cultures_is_lived_through():
    from swm2.v3cpu import cultures as CU
    from swm2.investigation import episodes as E
    torch.manual_seed(0)
    m, s = RE.Relations(D=E.D, K=2, M=2), SP.Space(d=4, width=16).requires_grad_(False)
    rows, log = CU.live(m, s, ("test",), ("length", "nearer"), N=2, T=3, fams=E.HELD_FAM, D=E.D)
    assert len(rows) == 2 * 2 * len(CU.ARMS) and all(np.isfinite(r["loss"]).all() and np.shape(r["loss"]) == (2, 3) for r in rows) and len(log) == 2
    by = {(r["arm"], r["culture"], r["origin"]): r["loss"] for r in rows}
    assert by["carried", 0, 0] == by["within", 0, 0] == by["bank", 0, 0] and by["told", 0, 0] != by["given", 0, 0]
    again, _ = CU.live(m, s, ("test",), ("length", "nearer"), N=1, T=3, fams=E.HELD_FAM, D=E.D)
    assert [r["loss"] for r in again] == [r["loss"] for r in rows if r["origin"] == 0]


def test_two_quantities_are_judged_together():
    r = np.random.default_rng(0)
    a, b = r.normal(size=(2, 1, 32))
    y = torch.as_tensor(((a * b) > 0).astype(int))
    Z = lambda *z: torch.as_tensor(np.stack(z, -1), dtype=torch.float32)
    k = torch.tensor([2])
    one, two = float(IN.evidence(Z(a)[..., 0], y, k)), float(IN.evidence(Z(a, b), y, k))
    assert two > one + 5 and abs(float(IN.evidence(Z(a), y, k)) - one) < 1e-4
