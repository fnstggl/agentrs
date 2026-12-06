"""C6-COMM-1(b): permutation nulls of evalx.comm under within-world correlation. A per-message null over-rejects
when messages and meanings are each correlated within a world but independent of each other; the cluster-level null
(and the within-cluster circular shift) hold their level and keep power against a real dependence."""
import numpy as np
import pytest

from crucible6.evalx.comm import decision, transmission
from crucible6.evalx.comm.meanings import obs_decodability
from crucible6.evalx.comm.metrics import mi_test, null_indices, topsim_test


def _sticky(g, n, k, stay):
    x = np.empty(n, int)
    x[0] = g.integers(k)
    for t in range(1, n):
        x[t] = x[t - 1] if g.random() < stay else g.integers(k)
    return x


def correlated(seed, W=12, n=60, stay=0.97, dep=0.0):
    """W worlds; in each, the meaning (2 values) and the message (4 symbols) are independent sticky chains (the
    correlated null); with dep > 0 the message copies the meaning with that probability."""
    g = np.random.default_rng(seed)
    Z, M, G = [], [], []
    for w in range(W):
        z, m = _sticky(g, n, 2, stay), _sticky(g, n, 4, stay)
        if dep:
            m = np.where(g.random(n) < dep, z, m)
        Z += z.tolist()
        M += m.tolist()
        G += [w] * n
    return Z, M, G


def _rate(null, R=60, dep=0.0, alpha=0.05, groups=True):
    hits = 0
    for r in range(R):
        Z, M, G = correlated(5000 + r, dep=dep)
        hits += mi_test(M, Z, 199, r, groups=G if groups else None, null=null)["p"] < alpha
    return hits / R


def test_message_level_null_over_rejects_under_within_world_correlation():
    assert _rate("message", groups=False) > 0.5                  # the defect: nominal 5%


@pytest.mark.parametrize("null", ["cluster", "shift"])
def test_cluster_robust_nulls_hold_their_level(null):
    assert _rate(null) <= 0.12                                   # 5% nominal; 60 replicates (binomial slack)


@pytest.mark.parametrize("null", ["cluster", "shift"])
def test_cluster_robust_nulls_keep_power(null):
    assert _rate(null, dep=0.5) >= 0.8


def test_default_null_follows_groups_and_reports_itself():
    Z, M, G = correlated(1)
    assert mi_test(M, Z, 50, 0)["null"] == "message"
    r = mi_test(M, Z, 50, 0, groups=G)
    assert r["null"] == "cluster" and r["clusters"] == 12 and r["exact"] is False


def test_exact_enumeration_with_few_clusters():
    Z, M, G = correlated(2, W=4)
    r = mi_test(M, Z, 1000, 0, groups=G)
    assert r["exact"] and r["n_perm"] == 24 and r["p_min"] == pytest.approx(1 / 24)
    assert r["p"] >= 1 / 24                                      # the identity is one of the permutations


def test_cluster_permutation_moves_whole_sequences_with_unequal_sizes():
    groups = [0] * 5 + [1] * 3 + [2] * 7
    perms, info = null_indices(15, 50, 3, groups, "cluster")
    members = {0: list(range(5)), 1: list(range(5, 8)), 2: list(range(8, 15))}
    for idx in perms:
        for c, mem in members.items():
            src = [int(i) for i in idx[mem]]
            partner = [k for k, m in members.items() if src[0] in m][0]
            assert src == list(np.resize(members[partner], len(mem)))   # one partner, in order (cycled)
    shifts, _ = null_indices(15, 20, 3, groups, "shift")
    for idx in shifts:
        for mem in members.values():
            assert sorted(int(i) for i in idx[mem]) == mem              # a rotation inside the cluster
    with pytest.raises(ValueError):
        null_indices(15, 5, 0, groups[:-1], "cluster")


def test_topsim_null_is_cluster_level_when_grouped():
    hits_msg = hits_cl = 0
    for r in range(12):
        g = np.random.default_rng(700 + r)
        Z, M, G = [], [], []
        for w in range(8):
            z = np.stack([_sticky(g, 20, 3, 0.97), _sticky(g, 20, 3, 0.97)], 1)
            m = np.stack([_sticky(g, 20, 4, 0.97), _sticky(g, 20, 4, 0.97)], 1)
            Z += [tuple(v) for v in z]
            M += [tuple(v) for v in m]
            G += [w] * 20
        hits_msg += topsim_test(Z, M, 160, 49, r)["p"] < 0.05
        rc = topsim_test(Z, M, 160, 49, r, groups=G)
        assert rc["null"] == "cluster"
        hits_cl += rc["p"] < 0.05
    assert hits_msg >= 6 and hits_cl <= 2


def test_decodability_with_grouped_folds_does_not_leak_world_identity():
    """Features identify the world; the meaning is world-sticky but has no relation to the listener's view within a
    world. Random folds leak world identity into the decoder; grouped folds and a cluster null do not."""
    g = np.random.default_rng(11)
    X, Z, G = [], [], []
    for w in range(15):
        emb = g.normal(size=6)
        z = _sticky(g, 40, 2, 0.995)
        X += [emb + 0.01 * g.normal(size=6) for _ in range(40)]
        Z += [(int(v),) for v in z]
        G += [w] * 40
    leaky = obs_decodability(X, Z, n_perm=99, seed=0)
    grouped = obs_decodability(X, Z, n_perm=99, seed=0, groups=G)
    assert leaky["decodable"] is True
    assert grouped["decodable"] is False and grouped["null"] == "cluster"


def test_l3_secondary_refuses_a_message_level_mi_null():
    rule = decision.l3_template("L3-test", "Y", delta_Y=0.0, n_resamples=200)
    rule["secondary"]["gating"] = True
    S, W = 5, 4
    Y = {c: np.zeros((S, W)) for c in ("C0", "C1", "C2", "C3", "C5")}
    Z, M, G = correlated(3)
    with pytest.raises(ValueError, match="cluster-level null"):
        decision.evaluate_l3(rule, Y, np.zeros((S, W)), np.zeros((S, 3)), {"mode": "independent", "n_learners": 2},
                             secondary={"mi": mi_test(M, Z, 20, 0)})
    out = decision.evaluate_l3(rule, Y, np.zeros((S, W)), np.zeros((S, 3)), {"mode": "independent", "n_learners": 2},
                               secondary={"mi": mi_test(M, Z, 20, 0, groups=G)})
    assert out["secondary"]["mi_null"] == "cluster"


def test_transmission_passes_groups_through():
    Z, M, G = correlated(4)
    rows = transmission.protocol_persistence([(Z, M, G), (Z, M)], n_perm=20, seed=0)
    assert rows[0]["mi"]["null"] == "cluster" and rows[1]["mi"]["null"] == "message"
    a = transmission.adoption(Z, M, Z, M, n_perm=20, newcomer_groups=G)
    assert a["newcomer_mi"]["null"] == "cluster"
