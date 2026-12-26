"""Update rules for an open choice: each rule wins where it should, and the weighing can be learned."""
import numpy as np

from swm2.sl import revise as R


def hist(kind, rng, n=24):
    F, V = [], []
    a, b = "p_top", "p_left"
    for t in range(n):
        f = rng.random(8)
        v = a if kind == "steady" else ((a if t < 8 or t >= 16 else b) if kind == "switch" else (a if f[3] > 0.5 else b))
        if kind == "steady" and rng.random() < 0.2:
            v = b
        F.append(f)
        V.append(v)
    return F, V


def test_each_rule_is_best_somewhere():
    rng = np.random.default_rng(0)
    s = {k: np.mean([R.history_scores(*hist(k, rng), 9)[4:].mean(0) for _ in range(20)], 0) for k in ("steady", "switch", "context")}
    assert R.EXPERTS[int(s["steady"].argmax())] in ("cumulative", "similar")
    assert R.EXPERTS[int(s["switch"].argmax())] in ("decay", "last")
    assert R.EXPERTS[int(s["context"].argmax())] == "split"


def test_split_needs_evidence_and_finds_the_condition():
    rng = np.random.default_rng(1)
    F, V = hist("context", rng, 16)
    j, th = R.best_split(np.array(F), V)
    assert j == 3 and 0.2 < th < 0.8
    assert R.best_split(np.array(F), ["p_top"] * 16) is None


def test_predictions_use_only_the_past():
    rng = np.random.default_rng(2)
    F, V = hist("switch", rng)
    a = R.history_scores(F[:10], V[:10], 9)
    b = R.history_scores(F, V, 9)[:9]
    assert np.allclose(a, b)


def test_probabilities_are_normalised():
    rng = np.random.default_rng(3)
    F, V = hist("switch", rng)
    ds = R.experts(F, V, np.asarray(F[0]), R.prefix_scale(F), 9)
    for d in ds + [R.Mixture().predict(ds, R.history_scores(F, V, 9))]:
        assert abs(sum(d[0].values()) + (9 - len(d[0])) * d[1] - 1) < 1e-9


def test_learning_the_weighing_improves_prediction_on_new_histories():
    rng = np.random.default_rng(4)

    def rows(n):
        out = []
        for i in range(n):
            F, V = hist(("steady", "switch", "context")[i % 3], rng)
            S = R.history_scores(F, V, 9)
            out += [(S[:t - 1], np.exp(S[t - 1])) for t in range(2, len(V))]
        return out
    tr, te = rows(45), rows(45)

    def score(M):
        return np.mean([np.log((M.weights(S) * p).sum()) for S, p in te])
    assert score(R.Mixture().fit(tr)) > score(R.Mixture()) and np.isfinite(score(R.Mixture()))


def test_evidence_is_credited_to_every_operation_that_explains_it():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/swm3/phase8"))
    import p8_revise as V
    hist = [{"t": 0, "op": "A", "value": "a", "f": [0.0]}, {"t": 1, "op": "A", "value": "a", "f": [0.0]}, {"t": 2, "op": "B", "value": "b", "f": [0.0]},
            {"t": 3, "op": "B", "value": "b", "f": [0.0]}]
    w = {"hist": hist}
    assert [x[2] for x in V.histories(w)["A"]] == ["a", "a"]                      # the contradicting tasks never reach A
    x = {"created": {"A": 0, "B": 2}, "fit": {"A": [["a"], ["a"], ["b"], ["b", "c"]], "B": [["a"], [], ["b"], ["b"]]}}
    shared, replay = ({**w, "explain": {**x, "replay": r}} for r in (False, True))
    assert [v[2] for v in V.histories(shared)["A"]] == ["a", "a", "b"]            # an ambiguous task is not evidence
    assert [v[2] for v in V.histories(shared)["B"]] == ["b", "b"]
    assert [(v[0], v[2]) for v in V.histories(replay)["B"]] == [(0, "a"), (2, "b"), (3, "b")]
