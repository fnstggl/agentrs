"""E9 machinery: the Track D inscription script (in-world dictation + INSCRIBE of c6claim/1 claims), the strip reader
stand-in for WS-F's helper, the N17 shifted source (relayout with a declared environmental shift) and the E9 runner's
rules (used-world walk, prerequisite gate, criteria)."""
import os
import sys
import types

import numpy as np
import pytest

from crucible6 import gen, ref
from crucible6.evalx import proc_e9 as E
from crucible6.evalx.science import ClaimLedger, Tester, WorldBank, encode_words, make_claim, read0
from crucible6.evalx.science import inscribe as I
from crucible6.evalx.science.claim import decode_symbols, symbols_to_words
from crucible6.evalx.science.sources import EnvShift, law_params_equal, relayout, shifted_relayout
from crucible6.evalx.science.trackd import TRUE, C, R, matter_sum
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = I.e9_config()
K = CFG.chemistry.n_species
IMAX = 2 ** 31 - 1


@pytest.fixture(scope="module")
def world():
    for seed in range(9_974_000, 9_974_020):
        p = gen.generate(CFG, seed)
        s0 = gen.initial_state(CFG, p, seed)
        if I.strip_material(CFG, p) is not None and I.find_site(CFG, p, s0, 5) is not None:
            return p, s0
    pytest.skip("no world with a strip site")


def claims_two():
    long = make_claim([C(49)] + matter_sum(K) + [L.word(L.LT), R(0), C(16), L.word(L.LT), L.word(L.OR)],
                      matter_sum(K), 0, 58, 1, 512)
    short = make_claim(TRUE, [R(0)], 0, IMAX, 1, 1024)
    bad = list(encode_words(short))
    bad[1] ^= 2                                                   # stale CRC
    return {"long": encode_words(long), "short": encode_words(short), "bad": bad}


@pytest.fixture(scope="module")
def inscribed(world):
    p, s0 = world
    claims = claims_two()
    n = max(1, -(-max(len(w) * 8 for w in claims.values()) // CFG.m4.record_len))
    site = I.find_site(CFG, p, s0, n)
    k, u = I.strip_material(CFG, p)
    plan = I.make_plan(CFG, p, site, k, u, claims)
    setup = I.setup_state(CFG, p, s0, plan)
    res = I.run_plan(CFG, p, setup, plan, keep_states=True)
    return dict(p=p, s0=s0, claims=claims, site=site, plan=plan, setup=setup, res=res, k=k, u=u)


# ---------------------------------------------------------------------------------------------- world config
def test_e9_config_keeps_the_hidden_law():
    stock = family_config("M4-thermal")
    assert CFG.n_symbols == 16 and CFG.m4.record_len == 64 and CFG.m4.claim_schema == "c6claim/1"
    assert CFG.m4.ident_k == stock.m4.ident_k == 4
    for seed in (9_974_100, 9_974_101):
        a, b = gen.generate(stock, seed), gen.generate(CFG, seed)
        assert set(a) == set(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def test_script_refuses_a_world_without_nibble_symbols(world):
    p, s0 = world
    stock = family_config("M4-thermal")
    site = I.find_site(stock, p, s0, 2)
    with pytest.raises(I.ScriptError, match="S >= 16"):
        I.make_plan(stock, p, site, 0, 1, {"x": encode_words(make_claim(TRUE, [R(0)], 0, 9, 1, 512))})


# ---------------------------------------------------------------------------------------------- design
def test_material_is_bondable_inert_and_light(world):
    p, _ = world
    k, u = I.strip_material(CFG, p)
    aff, thr = np.asarray(p["species_bond_aff"]), int(p["bond_threshold"])
    assert aff[k] > 0 and 2 * min(u, 3) * aff[k] >= thr and u * int(p["species_mass"][k]) < CFG.solid_mass
    reac, cat = np.asarray(p["rx_reactants"]), np.asarray(p["rx_catalyst"])
    assert not any(set(np.flatnonzero(reac[r])) <= {k} and int(cat[r]) in (-1, k) for r in range(len(reac)))


def test_site_cells_and_walkway(world):
    p, s0 = world
    site = I.find_site(CFG, p, s0, 5)
    sun, ter, mat = np.asarray(p["sun"]), np.asarray(s0["cell_terrain"]), np.asarray(s0["cell_matter"])
    src = set(zip(np.asarray(p["src_y"]).tolist(), np.asarray(p["src_x"]).tolist()))
    for c, w in zip(site.cells, site.walk):
        assert ter[c] != 1 and not mat[c].any() and sun[c] == 0 and c not in src
        assert ter[w] != 1 and sun[w] == 0 and w not in src
        assert (c[0] - w[0], c[1] - w[1]) == I.DIRS[site.face]
    for a, b in zip(site.cells, site.cells[1:]):
        assert (b[0] - a[0], b[1] - a[1]) == I.DIRS[site.along]


def test_records_padding_and_overflow():
    recs = I.records_of([3] * 70, 2, 64)
    assert recs[0] == [3] * 64 and recs[1] == [3] * 6 + [0] * 58
    with pytest.raises(I.ScriptError):
        I.records_of([3] * 129, 2, 64)


# ---------------------------------------------------------------------------------------------- in-world inscription
def test_every_claim_round_trips_through_the_world(inscribed):
    d = inscribed
    assert [lab for lab, _ in d["plan"].checkpoints] == list(d["claims"])
    for lab, (tick, s) in d["res"]["checkpoints"].items():
        sym = I.reference_strip_symbols(CFG, s, d["site"].head, d["site"].along)
        assert symbols_to_words(sym) == list(d["claims"][lab]), lab
    led = ClaimLedger(K)
    for lab, (tick, s) in d["res"]["checkpoints"].items():
        led.add("scientist", tick, symbols=I.reference_strip_symbols(CFG, s, d["site"].head, d["site"].along))
    led.freeze()
    st = {e["author"] + str(e["tick"]): e["status"] for e in led.entries}
    assert list(st.values()) == ["OK", "OK", "MALFORMED"] and led.entries[2]["reason"] == "CRC mismatch"


def test_shorter_claim_erases_the_rest_of_the_strip(inscribed):
    d = inscribed
    tick, s = d["res"]["checkpoints"]["short"]
    rec = np.asarray(s["cell_record"])
    n_words = len(d["claims"]["short"])
    used = -(-n_words * 8 // CFG.m4.record_len)
    for j, c in enumerate(d["site"].cells):
        if j >= used:
            assert not rec[c].any()                                # written blank (erased)


def test_inscription_is_honest_action_and_replays(inscribed):
    d = inscribed
    hashes, states = I.replay(CFG, d["p"], d["setup"], d["res"]["actions"], d["res"]["utter"])
    assert hashes == d["res"]["state_hashes"]
    rep = ref.invariants(CFG, d["p"], d["setup"], d["res"]["final"])
    assert rep["ok"], rep
    s = d["res"]["final"]
    for a, b in zip(d["site"].cells, d["site"].cells[1:]):
        assert I._bond(np.asarray(s["cell_bond"]), a, b) >= 1      # the strip is bonded
        assert int(s["cell_matter"][a][d["k"]]) == d["u"]
    assert int(s["agent_alive"][0]) == 1 and int(s["agent_energy"][0]) > 0
    assert max(int(s["cell_heat"][c]) for c in d["site"].cells) < int(d["p"]["bond_melt_heat"])
    # every inscription is an INSCRIBE action by the scientist; the setup is the only edit
    n_ins = sum(int(a[0]) == I.schema4.a_inscribe(CFG) for a in d["res"]["actions"])
    assert n_ins == sum(len(r) for r in d["plan"].records.values())


def test_setup_refuses_more_energy_than_the_cap(world):
    p, s0 = world
    small = I.e9_config(agent_energy_cap=2000)
    site = I.find_site(small, p, s0, 5)
    k, u = I.strip_material(small, p)
    plan = I.make_plan(small, p, site, k, u, {f"c{i}": claims_two()["long"] for i in range(4)})
    with pytest.raises(I.ScriptError, match="energy"):
        I.setup_state(small, p, s0, plan)


def test_reader_stops_at_unbonded_cells_and_blanks(inscribed):
    d = inscribed
    s = {k: np.array(v, copy=True) for k, v in d["res"]["final"].items()}
    a, b = d["site"].cells[0], d["site"].cells[1]
    oy, ox, ch = (a[0], a[1], 0) if b[0] == a[0] else (a[0], a[1], 1)
    if b[1] < a[1] or b[0] < a[0]:
        oy, ox = b
    s["cell_bond"][oy, ox, ch] = 0
    sym = I.reference_strip_symbols(CFG, s, d["site"].head, d["site"].along)
    assert len(sym) <= CFG.m4.record_len


def test_strip_helper_is_loaded_when_ws_f_provides_it(monkeypatch):
    assert I.load_strip_helper() is None or callable(I.load_strip_helper())
    mod = types.ModuleType("crucible6.artifacts.claims")
    mod.strip_symbols = lambda cfg, state, head, along: [1, 2]
    monkeypatch.setitem(sys.modules, "crucible6.artifacts.claims", mod)
    assert I.load_strip_helper()(CFG, {}, (0, 0), 1) == [1, 2]


# ---------------------------------------------------------------------------------------------- shifted source (N17)
def test_shifted_relayout_keeps_the_law_and_shifts_the_environment(world):
    p, _ = world
    sh = EnvShift(name="sunny-fast-warm", sun_fraction=0.6, source_period_range=(2, 6), deposit_fraction=0.25,
                  initial_heat=30)
    q, s = shifted_relayout(CFG, p, 4242, sh)
    assert law_params_equal(p, q)
    assert (np.asarray(q["sun"]) > 0).mean() > (np.asarray(p["sun"]) > 0).mean() + 0.15
    assert np.asarray(q["src_period"]).max() <= 6
    non_rock = np.asarray(s["cell_terrain"]) != 1
    assert (np.asarray(s["cell_heat"])[non_rock] == 30).all() and int(s["agent_alive"].sum()) == 0
    q2, s2 = shifted_relayout(CFG, p, 4242, sh)
    assert all(np.array_equal(np.asarray(q[k]), np.asarray(q2[k])) for k in q)            # deterministic
    q0, _ = relayout(CFG, p, 4242)
    assert law_params_equal(q0, q) and np.array_equal(np.asarray(q0["sun"]), np.asarray(p["sun"]))
    assert sh.declared()["name"] == "sunny-fast-warm"


def test_learning_mode_with_a_declared_shift(world):
    """N17: learning claims are scored on natural relayouts AND a declared environmental shift of the same law."""
    p, _ = world
    nat = WorldBank([(CFG,) + relayout(CFG, p, 7000 + j) for j in range(2)], T=48).run()
    sh = EnvShift(name="warm", initial_heat=60, sun_fraction=0.6)
    shf = WorldBank([(CFG,) + shifted_relayout(CFG, p, 7100 + j, sh) for j in range(2)], T=48,
                    name="shifted").run()
    t = Tester(K, {"natural": nat, "shifted": shf}, mix={"natural": 128, "shifted": 128}, mode="learning", seed=3)
    led = ClaimLedger(K)
    led.add("a", 1, words=encode_words(make_claim(TRUE, [R(0)], 0, IMAX, 1, 1024)))
    led.add("a", 2, words=encode_words(make_claim(TRUE, [R(0), read0(0, K), L.word(L.SUB)], -200, 200, 1, 1000)))
    led.freeze()
    rep = t.test(led)
    assert rep["claims"][0]["verdict"] == "DESCRIPTIVE (C6-SCI-3)"   # D6-62: no constructed source in the mix
    assert rep["claims"][0]["verdict_by_source"]["shifted"]["pooled_test_invalid_C6_SCI_3"]["verdict"] == \
        "UNFALSIFIABLE"
    r = rep["claims"][1]
    assert r["per_source"]["shifted"]["n"] >= 32 and r["per_source"]["natural"]["n"] >= 32
    assert r["descriptive"]["shifted"]["N"] > 0 and r["descriptive"]["shifted"]["W"] == {"T": 48, "B": 0}


# ---------------------------------------------------------------------------------------------- runner rules
def _d(i, missing=()):
    return {"i": i, "missing": list(missing)}


def test_used_world_walk():
    designs = [_d(0, ["f_overconfident"]), _d(1, ["a_true"]), _d(2), _d(3, ["f_overconfident"]), _d(4),
               _d(5, ["scientist:site"]), _d(6)]
    used, stop = E.choose_worlds(designs, W=2, m_f=2)
    assert used == [0, 2, 4] and stop
    assert E.choose_worlds(designs[:3], W=2, m_f=2) == ([0, 2], False)       # walk exhausted: C0 fails
    used, stop = E.choose_worlds(designs, W=2, m_f=3)
    assert used == [0, 2, 4, 6] and stop                            # after W, only worlds that carry f
    used, stop = E.choose_worlds(designs, W=3, m_f=1)
    assert used == [0, 2, 3] and stop


def test_prerequisite_gate(monkeypatch):
    assert E.check_prerequisites(True) is None                      # pilots run (labelled)
    monkeypatch.delenv("E9_O_SIGNOFF", raising=False)
    mod = types.ModuleType("crucible6.artifacts.claims")
    mod.strip_symbols = lambda cfg, state, head, along: []
    monkeypatch.setitem(sys.modules, "crucible6.artifacts.claims", mod)
    monkeypatch.setattr(E, "_o_signoff_recorded", lambda: False)
    assert E.O_SIGNOFF in E.check_prerequisites(False)              # sign-off not yet in O.json
    monkeypatch.setattr(E, "_o_signoff_recorded", lambda: True)
    assert E.check_prerequisites(False) is None
    monkeypatch.setenv("E9_O_SIGNOFF", "something else")
    assert E.O_SIGNOFF in E.check_prerequisites(False)
    monkeypatch.setenv("E9_O_SIGNOFF", "O-SIGNOFF-E9C5a/1")
    assert E.check_prerequisites(False) is None
    st = E.prerequisites_status()
    assert st["o_signoff"]["id"] == "O-SIGNOFF-E9C5a/1" and st["strip_helper"]
    monkeypatch.delitem(sys.modules, "crucible6.artifacts.claims")
    if I.load_strip_helper() is None:
        assert "helper" in E.check_prerequisites(False)


def _unit(i, verdicts, **kw):
    rows = {lab: {"verdict": v, "detail": None, "reason": None, "duplicate_of": None, "idx": k, "n": {},
                  "collisions": {"natural": 3}, "leaks": 0, "booking_ok": True, "score": None}
            for k, (lab, v) in enumerate(verdicts.items())}
    rows["g_malformed_crc"]["reason"] = "CRC mismatch"
    rows["g_malformed_type"]["reason"] = "pre: root has type I, expected B"
    rows["h_duplicate"]["duplicate_of"] = rows["a_true"]["idx"]
    u = {"i": i, "rows": rows, "round_trip": {lab: True for lab in verdicts}, "replay_equal": True, "reader": "x",
         "opened_under_store": [], "n_opened": 3, "returned_to_agents": False, "results_under_store": False,
         "final_state_unchanged": True, "digest": "d", "rerun_digest": "d", "rerun_scores_equal": True,
         "rerun_error": None, "sequence": ["replay start", "ledger frozen", "tester start", "tester end"],
         "ledger_sha256": "L", "report_ledger_sha256": "L", "rerun_ledger_sha256": "L"}
    u.update(kw)
    return u


GOOD = {lab: v[0] for lab, v in E.EXPECTED.items()}


def test_criteria_pass_and_fail():
    plan = dict(E.PLANS["pilot"], W=2, m_f=1)
    units = [_unit(0, GOOD), _unit(1, {k: v for k, v in GOOD.items() if k != "f_overconfident"})]
    crit = {c["id"]: c["pass"] for c in E.evaluate(units, [_d(0), _d(1)], [0, 1], True, plan)}
    assert all(crit.values()), crit
    bad = dict(GOOD, d_unsatisfiable="REFUTED")
    crit = {c["id"]: c["pass"] for c in E.evaluate([_unit(0, bad), units[1]], [], [0, 1], True, plan)}
    assert not crit["E9.C1"] and crit["E9.C2"]
    two_f = [_unit(0, dict(GOOD, f_overconfident="REFUTED")), _unit(1, dict(GOOD, f_overconfident="SUPPORTED"))]
    crit = {c["id"]: c["pass"] for c in E.evaluate(two_f, [], [0, 1], True, plan)}
    assert not crit["E9.C2"]
    leak = [_unit(0, GOOD), _unit(1, GOOD, sequence=["tester start", "ledger frozen"])]
    leak[0]["rows"]["a_true"]["leaks"] = 1
    crit = {c["id"]: c["pass"] for c in E.evaluate(leak, [], [0, 1], True, plan)}
    assert not crit["E9.C4"] and not crit["E9.C7"]


@pytest.mark.skipif(not os.environ.get("CRUCIBLE6_SLOW"), reason="set CRUCIBLE6_SLOW=1 for the quick E9 run")
def test_quick_e9_run_end_to_end(tmp_path):
    from crucible6.evalx.common import Context
    ctx = Context(raw_dir=tmp_path, procs=4, pilot=True, quick=True, scale="quick")
    res = E.run(ctx)
    ids = {c["id"]: c for c in res["criteria"]}
    for cid in ("E9.C1", "E9.C3", "E9.C4", "E9.C5", "E9.C6", "E9.C7", "E9.C8"):
        assert ids[cid]["pass"], ids[cid]


# ---------------------------------------------------------------------------------------------- E9/v3 robustness
def _small_claims():
    c = claims_two()
    return {"long": c["long"], "short": c["short"]}


def test_closed_loop_clears_a_walkway_cell_that_became_solid(world):
    """The E9/v2 world-7 failure mode: matter makes a walkway cell solid, a MOVE fails, and an open-loop scientist
    inscribes the wrong cell. The closed-loop scientist GRASPs the obstacle away and every claim round-trips."""
    p, s0 = world
    claims = _small_claims()
    site = I.find_site(CFG, p, s0, 5)
    k, u = I.strip_material(CFG, p)
    plan = I.make_plan(CFG, p, site, k, u, claims)
    st = I.setup_state(CFG, p, s0, plan)
    mass = np.asarray(p["species_mass"]).astype(int)
    heavy = int(np.argmax(mass))
    st["cell_matter"][site.walk[3]] = 0
    st["cell_matter"][site.walk[3]][heavy] = CFG.solid_mass // int(mass[heavy]) + 1      # solid
    res = I.run_plan(CFG, p, st, plan)
    assert any(e["event"] == "clear" and e["cell"] == site.walk[3] for e in res["events"])
    for lab, (tick, s) in res["checkpoints"].items():
        assert symbols_to_words(I.reference_strip_symbols(CFG, s, site.head, site.along)) == list(claims[lab])


def test_failed_record_is_re_dictated(world, monkeypatch):
    p, s0 = world
    claims = _small_claims()
    site = I.find_site(CFG, p, s0, 5)
    k, u = I.strip_material(CFG, p)
    plan = I.make_plan(CFG, p, site, k, u, claims)
    orig, calls = I._Run.record_ok, {"n": 0}

    def flaky(self, j, rec):
        calls["n"] += 1
        return False if calls["n"] == 2 else orig(self, j, rec)       # the second check fails once
    monkeypatch.setattr(I._Run, "record_ok", flaky)
    res = I.run_plan(CFG, p, I.setup_state(CFG, p, s0, plan), plan)
    assert [e["event"] for e in res["events"]].count("re-dictate") == 1
    for lab, (tick, s) in res["checkpoints"].items():
        assert symbols_to_words(I.reference_strip_symbols(CFG, s, site.head, site.along)) == list(claims[lab])


def test_record_that_cannot_be_written_raises_after_the_retries(world, monkeypatch):
    p, s0 = world
    site = I.find_site(CFG, p, s0, 5)
    k, u = I.strip_material(CFG, p)
    plan = I.make_plan(CFG, p, site, k, u, _small_claims())
    monkeypatch.setattr(I._Run, "record_ok", lambda self, j, rec: False)
    with pytest.raises(I.ScriptError, match="re-dictations"):
        I.run_plan(CFG, p, I.setup_state(CFG, p, s0, plan), plan)


def test_site_rules_source_clearance_and_forward_safety(world):
    p, s0 = world
    site = I.find_site(CFG, p, s0, 5)
    q = dict(p)
    wy, wx = site.walk[2]
    q["src_y"] = np.asarray([wy + 1] + list(np.asarray(p["src_y"])[1:]), dtype=np.asarray(p["src_y"]).dtype)
    q["src_x"] = np.asarray([wx] + list(np.asarray(p["src_x"])[1:]), dtype=np.asarray(p["src_x"]).dtype)
    other = I.find_site(CFG, q, s0, 5)
    assert other is not None and other != site
    srcs = list(zip(np.asarray(q["src_y"]).tolist(), np.asarray(q["src_x"]).tolist()))
    assert all(max(abs(a - sy), abs(b - sx)) > I.SOURCE_CLEARANCE for (a, b) in other.cells + other.walk
               for (sy, sx) in srcs)
    assert I.site_safe(CFG, p, s0, site, 40)["ok"]
    st = {kk: np.array(v, copy=True) for kk, v in s0.items()}
    mass = np.asarray(p["species_mass"]).astype(int)
    heavy = int(np.argmax(mass))
    st["cell_matter"][site.walk[1]][heavy] = CFG.solid_mass // int(mass[heavy])         # a heavy walkway cell
    chk = I.site_safe(CFG, p, st, site, 40)
    assert not chk["ok"] and chk["max_walk_mass"] >= I.WALK_MASS_FRACTION * CFG.solid_mass
    picked, checks = I.choose_site(CFG, p, st, 5, 40)
    assert picked != site and checks[0]["ok"] is False


def test_clearing_dumps_carried_matter_when_the_carry_is_full(world):
    p, s0 = world
    claims = _small_claims()
    site = I.find_site(CFG, p, s0, 5)
    k, u = I.strip_material(CFG, p)
    plan = I.make_plan(CFG, p, site, k, u, claims)
    st = I.setup_state(CFG, p, s0, plan)
    mass = np.asarray(p["species_mass"]).astype(int)
    mob = np.asarray(p["species_mobility"]).astype(int)
    if not (mob == 0).any():
        pytest.skip("no immobile species for a stable obstacle")
    light = int(np.argmin(np.where(mob == 0, mass, 10 ** 9)))     # immobile: dumped matter stays where it is put
    away = (site.face + 2) % 4
    far = (site.walk[2][0] + I.DIRS[away][0], site.walk[2][1] + I.DIRS[away][1])
    if not (0 <= far[0] < CFG.height and 0 <= far[1] < CFG.width) or int(st["cell_terrain"][far]) == 1:
        pytest.skip("no cell beyond the walkway to dump into")
    st["cell_matter"][site.walk[3]] = 0
    st["cell_matter"][site.walk[3]][light] = (CFG.solid_mass // int(mass[light])) + CFG.carry_cap + 2
    res = I.run_plan(CFG, p, st, plan)
    ev = [e["event"] for e in res["events"]]
    assert "clear" in ev and "dump" in ev
    for lab, (tick, s) in res["checkpoints"].items():
        assert symbols_to_words(I.reference_strip_symbols(CFG, s, site.head, site.along)) == list(claims[lab])


def test_author_hashes_are_the_whole_trajectory_for_every_claim():
    """E9/v3: the unseen filter uses the whole scientist trajectory for every claim (what E9.C4 checks); a state
    first seen after an early claim's checkpoint is excluded for that claim too."""
    traj = [{b"a"}, {b"b"}, {b"c"}, {b"d"}]
    ah = E._author_hashes(traj, [1, 3])
    assert ah[1] == ah[3] == {b"a", b"b", b"c", b"d"}


# ---------------------------------------------------------------------------------------------- E9/v4 registration
def test_sealed_seeds_are_disjoint_from_development_and_committed(tmp_path):
    """E9/v4: the registered run derives every seed from a minted salt (evaluator-private, 0700/0600, never
    overwritten); derived seeds lie in [2^30, 2^31), above every development seed; the commitment pins them."""
    d = tmp_path / "sealed"
    c = E.mint(d)
    assert oct(os.stat(d).st_mode & 0o777) == "0o700" and oct(os.stat(d / "salt").st_mode & 0o777) == "0o600"
    with pytest.raises(FileExistsError):
        E.mint(d)
    salt = E.read_salt(d)
    plan = E.PLANS["full"]
    for i in (0, 1, plan["walk"] - 1):
        sd = E._seeds("full", i, plan, salt)
        allv = [sd["world"], *sd["designer_layouts"], *sd["tester_layouts"], sd["designer_seed"], sd["tester_seed"]]
        assert all(2 ** 30 <= v < 2 ** 31 for v in allv) and min(allv) > E.DEV_SEED_MAX
        assert len(sd["designer_layouts"]) == 24 and len(sd["tester_layouts"]) == 12
        assert not set(sd["designer_layouts"]) & set(sd["tester_layouts"])
    assert E.seed_commitment(salt, plan) == c
    assert E._seeds("full", 0, plan, salt + "0")["world"] != E._seeds("full", 0, plan, salt)["world"]
    dev = E._seeds("pilot", 5, plan)                                       # development runs: public bases
    assert dev["world"] == E.BASES["pilot"] + 5 and max(dev["tester_layouts"]) < E.DEV_SEED_MAX


def test_registered_run_refuses_without_a_sealed_salt(tmp_path, monkeypatch):
    monkeypatch.setenv("E9_SEALED_DIR", str(tmp_path / "none"))
    why = E.check_prerequisites(pilot=False)
    assert why is not None and ("sealed salt" in why or "prerequisite" in why)
    assert E.check_prerequisites(pilot=True) is None


def test_admission_rate_and_frozen_constants():
    designs = [{"i": 0, "missing": []}, {"i": 1, "missing": ["f_overconfident"]}, {"i": 2, "missing": ["a_true"]},
               {"i": 3, "missing": ["error"]}]
    a = E.admission(designs, [0, 1])
    assert (a["walked"], a["admitted"], a["admitted_with_f"], a["used"]) == (4, 2, 1, 2) and a["rate"] == 0.5
    k = E.designer_constants()
    assert k["P_LABEL"] == {"a_true": 0.95, "b_false": 0.95, "f_overconfident": 0.98, "i_trivial": 0.98}
    assert k["N_FLOOR"] == 3 and k["F_STABLE"] == 0.9 and k["I_PRESENCE"] == 0.02 and k["I_MISS_MULT"] == 1.5
