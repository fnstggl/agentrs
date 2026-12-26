"""One-example generalisation: variants, best-first bindings, experience statistics and the learned rule."""
import numpy as np

from swm2.sl import generalise as G
from swm2.sl import templates as T
from swm2.ws.program import parse

SORT = "(arrange (l_sort (l_objs x s_cc8 p_true) {k}) {d})"


def test_variants_open_chosen_types_only():
    e = parse(SORT.format(k="k_width", d="d_up"))
    v = dict(G.variants(e))
    assert set(v) == {"exact", "CDI", "CDI+S", "CDI+K", "CDI+P", "CDI+S+K", "CDI+S+P", "CDI+K+P", "CDI+S+K+P"}
    t, b = G.open_types(e, v["CDI+K"])
    assert t == parse("(arrange (l_sort (l_objs x s_cc8 p_true) ?K0) ?D0)") and b == {"?K0": "k_width", "?D0": "d_up"}
    assert T.fill(t, b) == e


def test_bindings_start_with_the_example_and_prefer_experienced_values():
    e, st = parse(SORT.format(k="k_width", d="d_up")), G.LeafStats()
    for k in ("k_minor", "k_minor", "k_size"):
        st.add(parse(SORT.format(k=k, d="d_right")))
    t, b = G.open_types(e, ("K",))
    ks = [x["?K0"] for x in G.ranked_bindings(t, b, {"C": [], "D": [], "I": []}, st)]
    assert ks[0] == "k_minor" and set(ks) == set(G.NULLARY["K"]) and ks.index("k_size") < ks.index("k_row")
    t, b = G.open_types(e, ("D", "K"))
    xs = [tuple(x.values()) for x in G.ranked_bindings(t, b, {"D": list(T.DIRS4)}, st)]
    assert len(xs) == len(set(xs)) == 4 * len(G.NULLARY["K"])


def test_variability_is_learned_from_pairs_with_the_same_shape():
    st = G.LeafStats()
    for k, d in (("k_width", "d_up"), ("k_size", "d_up"), ("k_minor", "d_up")):
        st.add(parse(SORT.format(k=k, d=d)))
    assert st.variability("K")[0] > 0.7 and st.variability("S")[0] < 0.3 and st.variability("P")[0] < 0.3


def test_the_rule_opens_what_varied_in_its_experience_and_not_otherwise():
    e = parse(SORT.format(k="k_height", d="d_left"))
    vary, fixed = G.LeafStats(), G.LeafStats()
    for i, k in enumerate(G.NULLARY["K"]):
        vary.add(parse(SORT.format(k=k, d="d_up")))
        fixed.add(parse(SORT.format(k="k_width", d="d_up")))
    X, r = [], []
    for st, good in ((vary, "CDI+K"), (fixed, "CDI")):
        for _ in range(30):
            for n, k in G.variants(e):
                X.append(G.features(e, n, k, st))
                r.append(1.0 if n == good else 0.0)
    rule = G.GeneralisationRule(l2=1.0).fit(X, r)
    assert rule.choose(e, vary)[0] == "CDI+K" and rule.choose(e, fixed)[0] != "CDI+K"
    assert np.isfinite(rule.w).all()
