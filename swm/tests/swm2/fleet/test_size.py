import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import size as Z  # noqa: E402
import why as W  # noqa: E402


def test_the_example_of_the_review_is_open_within_the_margin():
    g = {"96": [.004, -.001, .009], "192": [0, -.002, .002], "384": [0, -.002, .002]}
    s = Z.sentences(g, g)
    assert s["as written first, ceiling 0.010"] == "ADEQUATE" and s["within 0.005"] == "OPEN" and s["better"] == []


def test_sentences():
    ok, more, wide = [0, -.002, .002], [.008, .003, .013], [.004, -.004, .012]
    s = lambda a: Z.sentences({"96": ok, "384": a}, {"96": ok, "384": a})
    assert s(ok)["within 0.005"] == "ADEQUATE" and s(more)["as written first, ceiling 0.010"] == "TOO SMALL" and s(more)["within 0.005"] == "OPEN" and s(more)["better"] == ["384"]
    assert s([.01, .006, .014])["within 0.005"] == "NOT ADEQUATE" and s(wide)["as written first, ceiling 0.010"] == "OPEN"


def test_step_size_is_picked_by_the_mean_and_ties_go_to_the_smaller():
    rows = [[True, l, s] for l in (3e-3, 1e-2) for s in (1, 0)]
    assert Z.pick(rows, [[1.], [1.], [1.], [1.]])[0] == 3e-3
    lr, at = Z.pick(rows, [[1.], [1.], [.5], [.9]])
    assert lr == 1e-2 and at[lr] == [3, 2]
    assert Z.pick(rows, [[.8], [.8], [.5], [2.]])[0] == 3e-3                                 # a failed seed counts


def test_identical_arms_tie_failed_seeds_count_and_the_largest_may_still_improve():
    r = np.random.default_rng(0)
    base = .82 + r.normal(0, .01, (16, 1)) + r.normal(0, .01, (1, 16)) + r.normal(0, .003, (16, 16))
    grow = {k: r.normal(.01, .001, 16) for k in ("48", "384")}
    x = Z.read({k: base for k in Z.ARMS}, grow)
    assert all(v == [0, 0, 0] for v in x["gain over width 48"].values()) and x["width 48"]["within 0.005"] == "ADEQUATE" and x["256 steps"]["better"] == []
    bad = base.copy()
    bad[3] = 1.0
    y = Z.read({**{k: base for k in Z.ARMS}, "384": bad}, {"48": grow["48"], "384": grow["384"] + .01})
    assert y["gain over width 48"]["384"][0] < -.01 and y["holds beyond 256 steps"].startswith("NOT SAID")
    assert np.allclose(Z.cross(base - bad), W.cross(base - bad), atol=1e-4)
    assert Z.cross(base - bad, .9833)[1] < Z.cross(base - bad)[1]


def record(planned=256):
    P = torch.randn(32, 7)
    rows = [[True, l, s] for l in Z.RATES for s in range(16)]
    curve = {str(a): {"last": {"near": [[.8 + .001 * i + 1 / a] * 4 for i in range(32)]}} for a in (planned // 2, planned)}
    j = dict(rows=rows, planned=planned, guard=[.3, .1], form="function", weights={"step": planned, "rows": [Z.mark(x) for x in P]}, curve=curve)
    return j, {"a": planned, "P": P}


def turned(j, d, o):
    c = {a: {"last": {"near": [x["last"]["near"][i] for i in o]}} for a, x in j["curve"].items()}
    return dict(j, rows=[j["rows"][i] for i in o], curve=c, weights=dict(j["weights"], rows=[j["weights"]["rows"][i] for i in o])), dict(d, P=d["P"][o])


def test_a_record_must_have_both_step_sizes_all_seeds_and_its_own_weights():
    """The three breaks of R000021/F62, and a reordering of everything together, which must change nothing."""
    j, d = record()
    lr, at, near = Z.checked(j, d, 256)
    good = [Z.mark(d["P"][i]) for i in at[lr]]
    j2, d2 = turned(j, d, list(np.random.default_rng(0).permutation(32)))
    lr2, at2, near2 = Z.checked(j2, d2, 256)
    assert lr2 == lr == 3e-3 and [Z.mark(d2["P"][i]) for i in at2[lr2]] == good and [near2[128][i] for i in at2[lr]] == [near[128][i] for i in at[lr]]
    swapped = d["P"].clone()
    swapped[[20, 21]] = d["P"][[21, 20]]
    twice = turned(j, d, [*range(31), 30])
    for a, b in ((turned(j, d, list(range(16)))), twice, (j, dict(d, P=swapped)), (j, dict(d, a=128)), (dict(j, form="terms"), d)):
        with pytest.raises(SystemExit):
            Z.checked(a, b, 256)


def marks(gain, r, offset=0.0, late=0.0):
    base = np.random.default_rng(1).normal(.81, .004, 16)
    good, bad = base - gain - offset + r.normal(0, .0005, 16), base + .01
    at = lambda v: dict(young=(v + .01).tolist(), mature=(v - .01).tolist(), networks=v.tolist())
    return dict(rows=[[l, s] for l in Z.RATES for s in range(300, 316)], marks={"384": at(np.concatenate([bad, good])), "512": at(np.concatenate([bad - .02, good - late]))})


def test_improvers_are_paired_by_seed_and_judged_after_the_step_they_were_picked_at():
    r = np.random.default_rng(1)
    x = Z.improvers({16: marks(-.004, r), 48: marks(0, r), 128: marks(0, r), 256: marks(.001, r)})
    assert x["step size"] == dict.fromkeys((16, 48, 128, 256), 1e-2)                         # what happens at step 512 does not pick
    assert x["as improver"]["width 48"] == "ADEQUATE" and x["as trainer"]["better"] == [256] and x["as improver"]["gain over width 48"][16][2] < 0
    assert Z.improvers({16: marks(0, r), 48: marks(0, r), 128: marks(0, r), 256: marks(.004, r)})["as trainer"]["width 48"] == "NOT ADEQUATE"
    bad = marks(0, r)
    bad["rows"][3] = bad["rows"][4]
    with pytest.raises(SystemExit):
        Z.picked({48: bad})


def test_luck_on_the_bench_that_picks_does_not_reach_the_second_one():
    r = np.random.default_rng(2)
    lucky = Z.improvers({16: marks(0, r), 48: marks(0, r), 128: marks(0, r), 256: marks(0, r, offset=.004)})
    assert lucky["as improver"]["better"] == [256] and lucky["as improver"]["width 48"] == "NOT ADEQUATE"
    same = .81 + r.normal(0, .004, (16, 1)) + r.normal(0, .004, (1, 16))
    f = lambda g=0.0: {k: same - g for k in ("as improver", "as trainer")}
    x = Z.again({16: f(), 48: f(), 128: f(), 256: f()})
    assert x["as improver"]["gain over width 48"][256] == [0, 0, 0] and x["width 48 in general"] == "ADEQUATE" and x["as improver"]["better"] == []
    y = Z.again({16: f(), 48: f(), 128: f(), 256: dict(f(), **{"as trainer": same - .004})})
    assert y["as improver"]["width 48"] == "ADEQUATE" and y["width 48 in general"] == "NOT ADEQUATE"


def test_the_two_benches_share_no_recipient():
    a, b = torch.randn(3, 4, 5), torch.randn(3, 4, 5)
    assert len(Z.apart(a, b)) == 12
    c = b.clone()
    c[2, 1] = a[0, 3]
    for bad in (c, a, torch.cat([b[:2], b[:1]])):
        with pytest.raises(SystemExit):
            Z.apart(a, bad)


def test_picks_and_growth_come_out_of_what_is_published():
    """The example of R000022/F66: rounded means would tie, the stored scores do not."""
    near = [[3e-3, s, [.9] * 4, [.80001, .8, .8, .8]] for s in range(16)] + [[1e-2, s, [.9] * 4, [.8] * 4] for s in range(16)]
    assert Z.rebuilt(near)[0] == 1e-2 and Z.rebuilt([near[i] for i in np.random.default_rng(0).permutation(32)]) == Z.rebuilt(near)
    tie = [[l, s, a, [.8] * 4] for l, s, a, _ in near]
    assert Z.rebuilt(tie)[0] == 3e-3 and len(Z.rebuilt(tie)[1]) == 16


def study(w=48, **new):
    r = np.random.default_rng(0)
    P, d = torch.randn(32, 5), dict(marks(0, r), width=w, **{**Z.G30, **new})
    who = {a: [Z.mark(x + int(a)) if a != "512" else Z.mark(x) for x in P] for a in ("384", "512")}
    d["process"] = "p1"
    return d, {"arguments": f"icap{w} wide {w} 0.5 512 3e-3,1e-2 300 end=0 untrained=0.5 each=2".split(), "process": "p1", "rows": [list(x) for x in d["rows"]], "marks": who, "seals": {a: Z.seals(d["rows"], who[a], d["marks"][a]) for a in who}}, {"a": 512, "P": P}


def test_improvers_are_known_by_their_weights_and_the_registered_recipe():
    d, m, P = study()
    assert Z.labelled(48, d, m, P) == m["marks"]["512"]
    swap = P["P"].clone()
    swap[[3, 4]] = P["P"][[4, 3]]                                                            # two editors that no judged number tells apart
    for a in ((48, d, m, dict(P, P=swap)), (48, d, dict(m, rows=m["rows"][::-1]), P), (128, d, m, P), (48, study(end=1.0)[0], m, P), (48, study(each=1)[0], m, P), (48, d, m, dict(P, a=384))):
        with pytest.raises(SystemExit):
            Z.labelled(*a)


def test_scores_that_pick_cannot_change_places():
    """Only the two blocks of step 384 are exchanged, everything at 512 stays: the pick would turn round (R000023/F69)."""
    d, m, P = study()
    x = {k: v[16:] + v[:16] for k, v in d["marks"]["384"].items()}
    turned = dict(d, marks=dict(d["marks"], **{"384": x}))
    assert Z.picked({48: turned})[48][0] != Z.picked({48: d})[48][0]
    with pytest.raises(SystemExit):
        Z.labelled(48, turned, m, P)


def test_another_recipient_on_the_bench_that_picked_is_noticed():
    now = {"recipients": [["a", "b"], ["c", "d"]], "judging keys": [["bench", 0]], "practice keys": [], "judged on": "x"}
    good = {"salt": "bench", "judged on": "x", "recipients": [["a", "b"], ["c", "d"]]}
    Z.same_bench(now, [good, good])
    for bad in (dict(good, recipients=[["a", "b"], ["c", "e"]]), dict(good, recipients=[["c", "d"], ["a", "b"]]), dict(good, salt="search"), dict(good, **{"judged on": "y"}), None):
        with pytest.raises(SystemExit):
            Z.same_bench(now, [good, bad])


def test_draw_keys_must_be_new():
    k = lambda s: {"practice keys": [[s, 0, 1]], "judging keys": [[s, 0]]}
    Z.new_keys(k("bench"), k("search"))
    with pytest.raises(SystemExit):
        Z.new_keys(k("bench"), k("bench"))


def test_the_labels_beside_the_preparation_are_those_prepare_makes(tmp_path, monkeypatch):
    import prepare_marked as Q
    a = "icap48 wide 48 0.5 512 3e-3,1e-2 300 end=0 untrained=0.5 each=2".split()
    assert Q.labels(a) == [[l, 300 + s] for l in (3e-3, 1e-2) for s in range(16)] and len(Q.labels("x wide 48 0.5 256 1e-2 16 each=8".split())) == 8
    monkeypatch.setattr(Q.RD, "RUNS", str(tmp_path))
    (f, save), P, r = Q.noted(a), torch.randn(32, 5), marks(0, np.random.default_rng(0))
    f("prepare_icap48", {"a": 64, "P": P})
    f("prepare_icap48", {"a": 512, "P": P + 1})
    m = Q.RD.load("prepare_icap48_marks")
    global bench                                                                             # where prepare.py has it
    bench = type("B", (), {"salt": "bench", "rec": torch.randn(2, 4, 3), "dev": type("D", (), {"digest": "x"})})
    out = {"rows": [tuple(x) for x in Q.labels(a)], "marks": {0: r["marks"]["384"], 64: r["marks"]["384"], 512: r["marks"]["512"]}}
    save("prepare_icap48", out)
    n = Q.RD.load("prepare_icap48_marks")
    assert sorted(n["seals"]) == ["512", "64"] and n["seals"]["512"] == Z.seals(Q.labels(a), n["marks"]["512"], r["marks"]["512"]) and n["bench"]["recipients"][1][3] == Z.mark(bench.rec[1, 3]) and n["bench"]["salt"] == "bench"
    with pytest.raises(SystemExit):
        save("prepare_icap48", dict(out, rows=out["rows"][::-1]))
    assert m["marks"]["512"] == [Z.mark(x) for x in P + 1] and m["marks"]["64"] == [Z.mark(x) for x in P] and torch.equal(Q.RD.load("prepare_icap48")["P"], P + 1)
    with pytest.raises(SystemExit):
        f("prepare_icap48", {"a": 64, "P": P[:5]})


def test_a_start_from_stored_weights_or_notes_of_another_process_are_refused():
    d, m, P = study()
    a = m["arguments"]
    Z.labelled(48, d, dict(m, arguments=[*a[:7], "each=2", "untrained=0.50", "end=0.0"]), P)  # the same in another order
    for bad in (dict(m, arguments=[*a, "prepare_h50"]), dict(m, process="p2"), dict(m, arguments=a[:-1]), dict(m, arguments=[*a, "curved=1"]), dict(m, arguments=[*a[:6], "100", *a[7:]]), {k: v for k, v in m.items() if k != "process"}):
        with pytest.raises(SystemExit):
            Z.labelled(48, d, bad, P)


def test_a_pick_that_turns_round_when_scored_again_is_unresolved():
    """The example of R000024/F70: every row stays its own nearest, the two means exchange places."""
    b, v = [.8 + .005 * s for s in range(16)], np.array([.004, -.004, .004, -.004])
    rows, stored = [[True, l, s] for l in Z.RATES for s in range(16)], [x + v for x in b] + [x + .001 - v for x in b]
    x = Z.same_pick(rows, stored, [r + (.001 if i < 16 else -.001) for i, r in enumerate(stored)])
    assert not x["verified"] and x["picked"] == 3e-3 and x["would pick now"] == 1e-2 and x["means that picked"] == {"0.003": .8375, "0.01": .8385}
    assert Z.same_pick(rows, stored, [r + .001 for r in stored])["verified"]
    with pytest.raises(SystemExit):
        Z.same_pick(rows, stored, [stored[i] for i in [1, 0, *range(2, 32)]])
    good = {"width 48": {"within 0.005": "ADEQUATE", "as written first, ceiling 0.010": "ADEQUATE", "better": []}, "256 steps": {"within 0.005": "OPEN", "better": ["1024"]}}
    y = Z.with_selection(dict(good), {"48": {"verified": True}, "192": x, "12": x})
    assert y["width 48"]["within 0.005"] == "OPEN" and "192" in y["width 48"]["unresolved"] and "12" not in y["width 48"]["unresolved"].split() and y["256 steps"] == good["256 steps"]


def test_growth_is_open_if_one_of_its_two_picks_turns_round():
    """R000025/F73: at 384 the stored pick grows by .002, the pick after scoring again by .019; width 48 by .010. Only 48 and 384 matter for this sentence."""
    b, v = [.8 + .005 * s for s in range(16)], np.array([.004, -.004, .004, -.004])
    rows, end = [[True, l, s] for l in Z.RATES for s in range(16)], [x + v for x in b] + [x + .001 - v for x in b]
    half = [r + (.002 if i < 16 else .020) for i, r in enumerate(end)]
    x = Z.same_pick(rows, end, [r + (.001 if i < 16 else -.001) for i, r in enumerate(end)])
    lr, at = Z.pick(rows, end)
    r, near = np.random.default_rng(0), {128: half, 256: end}
    wide = {"48": [.010] * 16, "384": Z.growth_of(near, at[lr], 256)}
    assert np.allclose(np.mean(wide["384"]), .002) and np.allclose(np.mean(Z.growth_of(near, at[1e-2], 256)), .020)
    loss = {k: .8 + r.normal(0, .004, (16, 16)) for k in ("48", *Z.LARGER)}
    read = Z.read(loss, wide)
    assert np.isclose(read["384 still improves faster than 48"][0], -.008) and read["holds beyond 256 steps"].startswith("no sign")
    ok = {"verified": True}
    y = Z.with_selection(dict(read), {"48": ok, "384": x})
    assert y["holds beyond 256 steps"].startswith("OPEN") and y["384 still improves faster than 48"] == "OPEN" and y["before this check, growth"]["384 still improves faster than 48"] == read["384 still improves faster than 48"]
    z = Z.with_selection(dict(read), {"48": ok, "384": ok, "192": x})
    assert z["holds beyond 256 steps"] == read["holds beyond 256 steps"] and z["width 48"]["within 0.005"] == "OPEN"

