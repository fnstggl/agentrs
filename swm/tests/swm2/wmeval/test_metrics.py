import numpy as np

from swm2.wmeval import metrics


def arrays(p_pos, y):
    p_pos, y = np.asarray(p_pos, float), np.asarray(y, float)
    return {"p_pos": p_pos, "y": y, "p_true": np.where(y == 1, p_pos, 1 - p_pos),
            "correct": ((p_pos >= 0.5) == (y == 1)).astype(float), "conf": np.maximum(p_pos, 1 - p_pos),
            "brier": (p_pos - y) ** 2, "abst": np.zeros(len(y), dtype=bool)}


def test_auroc_auprc_known_values():
    y = np.array([0, 0, 1, 1.0])
    assert metrics.auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert metrics.auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert metrics.auroc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5  # ties count one half
    assert abs(metrics.auprc(np.array([0.5, 0.5, 0.5, 0.5]), y) - 0.5) < 1e-12  # constant score = prevalence
    assert metrics.auprc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    # ranked 0.9(neg) 0.8(pos) 0.2(pos) 0.1(neg): precision 1/2 at recall 1/2, 2/3 at recall 1
    assert abs(metrics.auprc(np.array([0.1, 0.9, 0.8, 0.2]), y) - (0.5 * 0.5 + 0.5 * 2 / 3)) < 1e-12


def test_ece_zero_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.5, 1.0, 20000)
    correct = (rng.uniform(size=p.size) < p).astype(float)
    assert metrics.ece(p, correct) < 0.02
    assert metrics.ece(np.full(1000, 0.99), np.r_[np.ones(500), np.zeros(500)]) > 0.45


def test_threshold_for_precision():
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    y = np.array([1, 1, 1, 0, 1, 0.0])
    assert metrics.threshold_for_precision(score, y, 0.8, min_flagged=1) == 0.5  # 4 of 5 at >= 0.5
    assert metrics.threshold_for_precision(score, y, 0.8, min_flagged=6) is None
    assert metrics.threshold_for_precision(score, 1 - y, 0.8, min_flagged=1) is None
    f = metrics.prf(score >= 0.5, y)
    assert (f["tp"], f["fp"], f["fn"], f["precision"], f["recall"]) == (4, 1, 0, 0.8, 1.0)


def test_summarize_paired_differences_and_abstention_fallback():
    rng = np.random.default_rng(1)
    n = 600
    y = (rng.uniform(size=n) < 0.2).astype(float)
    clusters = [f"t{i % 12}" for i in range(n)]
    base = arrays(np.full(n, 0.2), y)
    good = arrays(np.where(y == 1, 0.9, 0.05), y)
    silent = arrays(np.full(n, 0.5), y)
    silent["abst"][:] = True  # never answers: must score exactly like the base in the full view
    half = arrays(np.where(y == 1, 0.9, 0.05), y)
    half["abst"][n // 2:] = True
    rep = metrics.summarize({"W1": base, "good": good, "silent": silent, "half": half}, clusters, binary=True, b=200)
    r = rep["predictors"]
    assert rep["n"] == n and rep["n_clusters"] == 12
    assert r["W1"]["diff_vs_W1"]["log_loss"] == {"est": 0.0, "lo": 0.0, "hi": 0.0}
    assert r["silent"]["log_loss"] == r["W1"]["log_loss"] and r["silent"]["coverage"]["est"] == 0.0
    assert r["silent"]["covered"] == {"n": 0}
    d = r["good"]["diff_vs_W1"]["log_loss"]
    assert d["hi"] < 0 and d["lo"] <= d["est"] <= d["hi"]
    assert r["good"]["auroc"]["est"] == 1.0 and r["W1"]["auroc"]["est"] == 0.5
    assert abs(r["half"]["coverage"]["est"] - 0.5) < 1e-9 and r["half"]["covered"]["n"] == n // 2
    assert r["W1"]["log_loss"]["est"] > r["half"]["log_loss"]["est"] > r["good"]["log_loss"]["est"]
    # deterministic given the seed; a mask restricts rows and clusters
    again = metrics.summarize({"W1": base, "good": good}, clusters, binary=True, b=200)
    assert again["predictors"]["good"]["log_loss"] == r["good"]["log_loss"]
    sub = metrics.summarize({"W1": base, "good": good}, clusters, binary=True, b=50, mask=y == 1)
    assert sub["n"] == int(y.sum()) and sub["predictors"]["good"]["accuracy"]["est"] == 1.0
    empty = metrics.summarize({"W1": base}, clusters, binary=True, b=50, mask=np.zeros(n, dtype=bool))
    assert empty["n"] == 0 and empty["predictors"] == {}
