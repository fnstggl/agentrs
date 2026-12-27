"""The judges: a real effect is found, no effect is not, a reversed one is refuted, and nothing turns into a verdict without data."""
import numpy as np
import pytest

from swm2.discovery2 import claims as C

R = np.random.default_rng(0)
FAM = np.repeat([f"k{i}" for i in range(24)], 6)


def noise(s=0.3, shape=(3, 144, 8)):
    return R.normal(0, s, shape)


def test_verdict_needs_the_whole_interval():
    assert C.verdict([0.3, 0.2, 0.4], 0.1) == "SUPPORTED"
    assert C.verdict([0.3, 0.05, 0.4], 0.1) == "INCONCLUSIVE"
    assert C.verdict([0.02, -0.02, 0.06], 0.1) == "UNSUPPORTED"
    assert C.verdict([-0.3, -0.4, -0.2], 0.0) == "UNSUPPORTED"
    assert C.verdict([0.02, -0.02, 0.06], 0.1, adequate=False) == "INCONCLUSIVE"
    assert C.worst("SUPPORTED", "UNSUPPORTED", "INCONCLUSIVE") == "UNSUPPORTED"


def test_interval_counts_kinds_not_worlds():
    """Twenty worlds of three kinds that disagree must not look like sixty independent measurements."""
    by = np.repeat(["a", "b", "c"], 20)
    x = np.repeat([0.9, 0.0, -0.3], 20) + R.normal(0, 0.01, 60)
    assert C.boot([x], by)[1] < 0 < C.boot([x], by)[0]


def test_interval_has_about_the_right_coverage():
    hit = 0
    for q in range(60):
        r = np.random.default_rng(q)
        x = np.repeat(r.normal(0, 0.3, 24), 6) + r.normal(0, 0.3, 144) + r.normal(0, 0.05, (3, 1))
        lo, hi = C.boot(x, FAM, n=400, seed=q)[1:]
        hit += lo <= 0 <= hi
    assert hit >= 51                                                                         # 95 % wanted; 85 % is the least tolerated in 60 draws


@pytest.mark.parametrize("gain, want", [(0.6, "SUPPORTED"), (0.0, "UNSUPPORTED"), (-0.6, "UNSUPPORTED")])
def test_same_histories(monkeypatch, gain, want):
    base = np.linspace(-0.5, -2.0, 8)[None, None]

    def histories(kind, ev="own"):
        up = 0.0 if kind == C.SYSTEM and ev == "own" else gain + (1.0 if ev == "other" else 0.0)
        return base - 0.6 + up + noise(), FAM, [1, 2, 3, 4, 6, 8, 10, 12]
    monkeypatch.setattr(C, "histories", histories)
    monkeypatch.setattr(C, "corrected", lambda: {})
    assert C.judge("2", C.CLAIMS["2"])["status"] == want
    assert C.judge("9", C.CLAIMS["9"])["status"] == want
    assert (C.judge("1", C.CLAIMS["1"])["status"] == "SUPPORTED") == (gain >= 0)               # foreign evidence is 1.0 + gain worse, the margin is 0.5


@pytest.mark.parametrize("w, want", [(1.0, "SUPPORTED"), (0.0, "UNSUPPORTED")])
def test_choosing(monkeypatch, w, want):
    names = ["random", "info", "fill", "focus"]

    def many(pat):
        return {str(p): {"rows": [{"cluster": f, **{n: {"end": float(R.normal(0, 0.1))} for n in names + [f"Q:E2.w.one.s{s}" for s in range(3)]}, **{f"Q:E2.w.boot1.s{s}": {"end": float(w + R.normal(0, 0.1))} for s in range(3)}} for f in FAM[::3]]} for p in range(2)}
    monkeypatch.setattr(C, "many", many)
    assert C.judge("3", C.CLAIMS["3"])["status"] == want

    def rec(name):
        def row(t):
            d = {"task": f"t{t % 20}"}
            for k, v in [("plan1", 0.0), ("script", 1.0)] + [(f"Q:E2.p.one.s{s}", 0.0) for s in range(3)] + [(f"Q:E2.p.boot1.s{s}", w) for s in range(3)]:
                d[k] = {"end": v + float(R.normal(0, 0.1)), "acts": ["scan"]}
            return d
        return {"rows": [row(t) for t in range(60)]}
    monkeypatch.setattr(C, "rec", rec)
    assert C.judge("4", C.CLAIMS["4"])["status"] == want


@pytest.mark.parametrize("own, other, want", [(0.5, 0.0, "SUPPORTED"), (0.0, 0.0, "UNSUPPORTED"), (0.5, 0.5, "NOT")])
def test_inventions_must_beat_their_controls(monkeypatch, own, other, want):
    kinds = ["highwater", "lateproduct", "crossgate"]

    def many(pat):
        if "growth" in pat and "(?!growth)" not in pat:
            return {f: {"rows": [{"updater": "law", "family": f, "x": {"none": [0 + R.normal(0, .1)], "own": [-own + R.normal(0, .1)], "shuffled": [-other + R.normal(0, .1)], "unrelated": [0.0], "noise": [0.0]}, "made": {}} for _ in range(6)]} for f in sorted(set(FAM))}
        x = lambda v: [float(-v + R.normal(0, .1))] * 7
        return {(f, str(p)): {"family": f, "ideas": ["x"], "x": {"without.same": x(0), "idea.same": x(own), "random.same": x(other), "wrong.same": x(other), "oracle.same": x(own), "without.other": x(0), "idea.other": x(0)}} for f in kinds for p in range(60)}
    monkeypatch.setattr(C, "many", many)
    for n in ("5", "6"):
        s = C.judge(n, C.CLAIMS[n])["status"]
        assert s == want if want != "NOT" else s != "SUPPORTED"


RAW = ("base", "rich", "after_raw_base", "after_raw_rich")


@pytest.mark.parametrize("drift, step, want7, want8", [(0.6, 0.1, "SUPPORTED", "SUPPORTED"), (0.0, 0.0, "UNSUPPORTED", "UNSUPPORTED")])
def test_experience(monkeypatch, drift, step, want7, want8):
    ks = list(range(17))
    w0 = np.random.default_rng(5).normal(0, 0.2, 144)

    def experience(arm):
        n = {"15": 0, "60": 1, "240": 2, "40": 0, "120": 1, "280": 2, "600": 3, "960": 3}.get(arm.split(".w")[-1], 3)
        up = 0.0 if arm in RAW else drift + step * n
        x = -0.25 * np.arange(17)[None, None] * np.exp(up) + w0[None, :, None] * 0.2 - step * max(n, 0) * (np.arange(17) > 0)
        return np.repeat(np.maximum(x, -4), 1 if arm in RAW else 3, 0), FAM, ks
    monkeypatch.setattr(C, "experience", experience)
    assert C.judge("7", C.CLAIMS["7"])["status"] == want7
    assert C.judge("8", C.CLAIMS["8"])["status"] == want8


def test_no_advantage_before_the_first_experiment(monkeypatch):
    """A learner that is better before it has seen anything knows the worlds; claim 7 must not count that."""
    def experience(arm):
        x = np.tile(-0.3 * np.arange(17), (1, 144, 1)) - (0.0 if arm in RAW else 0.5)
        return x, FAM, list(range(17))
    monkeypatch.setattr(C, "experience", experience)
    assert C.judge("7", C.CLAIMS["7"])["status"] != "SUPPORTED"


@pytest.mark.parametrize("g, want", [(0.3, "SUPPORTED"), (0.0, "UNSUPPORTED")])
def test_transfer(monkeypatch, g, want):
    monkeypatch.setattr(C, "mlnets", lambda arm: (noise(0.05, (3, 144, 4)) - (g if arm.startswith(("all", "updater")) else 0.0), FAM))
    assert C.judge("10", C.CLAIMS["10"])["status"] == want


@pytest.mark.parametrize("up, want14, want15", [((0.1, 0.3, 0.5), "SUPPORTED", "SUPPORTED"), ((0.1, 0.1, 0.1), "NOT", "NOT")])
def test_improvers(monkeypatch, up, want14, want15):
    def raw(kind="damaged"):
        out = {}
        for t in ("neighbour", "twospeed", "training_seq"):
            for q in range(6):
                for s in "012":
                    out["I0", s, t, q] = 0.0
                    for g in range(3):
                        for a in ("self", "raw_self"):
                            out[f"{a}{g + 1}", s, t, q] = up[g] + float(R.normal(0, 0.02))
                    for a in ("prac1", "prac3", "raw_prac1", "raw_prac3", "mixed_up"):
                        out[a, s, t, q] = 0.1 + float(R.normal(0, 0.02))
        return out
    monkeypatch.setattr(C, "raw_trials", raw)
    for n, w in (("14", want14), ("15", want15)):
        s = C.judge(n, C.CLAIMS[n])["status"]
        assert s == w if w != "NOT" else s != "SUPPORTED"


def test_missing_records_raise(monkeypatch):
    monkeypatch.setattr(C, "PRE", "nothing.")
    for n in ("1", "3", "7", "10", "12", "14"):
        with pytest.raises(LookupError):
            C.judge(n, C.CLAIMS[n])
