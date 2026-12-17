"""GML-CRU: worlds (sealed test split refused, fixed design, public records only), sandboxed programs (only
`import math`, timers), metrics, schema admission / grounding / checkpoints, the agent loop with a $0 scripted model
(no look-ahead, identical data across arms, identical framing for the control library), and the statistics.

    PYTHONPATH=src /home/user/carc/venv/bin/python -m pytest -q tests/swm2/gml_cru
"""
from __future__ import annotations

import ast
import inspect
import math
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")

from swm2.gml_cru import agent as A  # noqa: E402
from swm2.gml_cru import metrics as M  # noqa: E402
from swm2.gml_cru import prompts as PR  # noqa: E402
from swm2.gml_cru import schemas as SC  # noqa: E402
from swm2.gml_cru import stats as ST  # noqa: E402
from swm2.gml_cru import worlds as W  # noqa: E402
from swm2.gml_cru.llm import ScriptedLLM  # noqa: E402
from swm2.gml_cru.sandbox import run_job  # noqa: E402

PKG = Path(A.__file__).resolve().parent

# a re-fittable mechanism: every target moves by a fitted gain times the change of every lever (in unit scale)
STEP = '''
def fit(history):
    if len(history) < 5:
        return None
    P = {}
    for k in TARGETS:
        X, y = [], []
        for i in range(1, len(history)):
            r, q = history[i], history[i - 1]
            X.append([unit(l, r["settings"][l]) - unit(l, q["settings"][l]) for l in LEVERS])
            y.append(value(r, k) - value(q, k))
        P[k] = lstsq(X, y, ridge=1.0)
    return P

def predict(history, settings, params):
    if params is None:
        return persist(history)
    q = history[-1]
    return {k: value(q, k) + dot(params[k], [unit(l, settings[l]) - unit(l, q["settings"][l]) for l in LEVERS])
            for k in TARGETS}
'''

# a mechanism with a fitted DELAY: gauge(t) = a + b * u(lever, t - lag), lever and lag bound from data
DELAY = '''
def fit(history):
    n = len(history)
    if n < 8:
        return None
    best = {}
    for g in TARGETS:
        cand = None
        for l in LEVERS:
            for lag in range(0, 5):
                X, y = [], []
                for i in range(lag, n):
                    X.append([1.0, unit(l, history[i - lag]["settings"][l])])
                    y.append(value(history[i], g))
                if len(X) < 4:
                    continue
                b = lstsq(X, y, ridge=1e-6)
                sse = sum((dot(b, x) - yy) ** 2 for x, yy in zip(X, y)) / len(X)
                if cand is None or sse < cand[0]:
                    cand = (sse, l, lag, b)
        best[g] = cand[1:]
    return best

def predict(history, settings, params):
    if params is None:
        return persist(history)
    out = {}
    for g, (l, lag, b) in params.items():
        src = settings if lag == 0 else (history[-lag]["settings"] if len(history) >= lag else settings)
        out[g] = dot(b, [1.0, unit(l, src[l])])
    return out
'''


def synth_spec(levers=("aa11", "bb22"), gauges=("cc33",)) -> dict:
    return {"levers": [{"name": n, "min": 0.0, "max": 10.0, "default": 0.0, "integer": False} for n in levers],
            "gauges": list(gauges), "targets": list(gauges) + ["revenue", "cost"], "brief": "test"}


def synth_hist(spec: dict, n: int = 36, lag: int = 2, seed: int = 0) -> list[dict]:
    """The first lever acts on the first gauge after `lag` ticks; revenue follows the gauge; cost follows lever 2."""
    import numpy as np
    xs = W.design(spec, seed, n)
    rng = np.random.default_rng(seed)
    l1, l2 = spec["levers"][0]["name"], spec["levers"][1]["name"]
    out = []
    for t, x in enumerate(xs):
        src = xs[max(0, t - lag)]
        g = 5.0 + 3.0 * src[l1] + 0.05 * rng.standard_normal()
        out.append({"t": t, "settings": dict(x), "readings": {spec["gauges"][0]: g},
                    "revenue": 10.0 * g, "cost": 2.0 * x[l2]})
    return out


# ====================================================================== worlds
def test_sealed_and_split_rules():
    from crucible.mechanisms.base import mech_families
    for fam in mech_families(split="test"):
        with pytest.raises(W.SealedFamilyError):
            W.check_family(fam, "experience")
        with pytest.raises(W.SealedFamilyError):
            W.check_family(fam, "evaluation")
    with pytest.raises(W.SealedFamilyError):
        W.check_family("scm_invu", "experience")          # val family is not experience
    with pytest.raises(W.SealedFamilyError):
        W.check_family("scm_delay", "evaluation")         # train family is not evaluation
    with pytest.raises(ValueError):
        W.eval_world("scm_invu", 123)                     # val worlds only from the validation seed range
    with pytest.raises(ValueError):
        W.train_world("scm_delay", 2_000_000)              # train worlds only from the training range
    for fam in W.TRAIN_FAMILIES:
        assert W.check_family(fam, "experience").split == "train"
    for fam in W.EVAL_FAMILIES:
        assert W.check_family(fam, "evaluation").split == "val"


def test_design_is_fixed_public_and_in_range():
    w = W.train_world("scm_gate", 11)
    spec = w.public_spec()
    d1 = W.design(spec, 5, 36)
    assert d1 == W.design(spec, 5, 36) and d1 != W.design(spec, 6, 36)
    dflt = {lv["name"]: lv["default"] for lv in spec["levers"]}
    assert d1[0] == dflt and d1[1] == dflt
    for x in d1:
        for lv in spec["levers"]:
            assert lv["min"] <= x[lv["name"]] <= lv["max"]
            if lv["integer"]:
                assert x[lv["name"]] == round(x[lv["name"]])
    h = W.collect(w, d1)
    assert len(h) == 36 and set(h[0]) == {"t", "settings", "readings", "revenue", "cost"}
    assert set(h[0]["readings"]) == set(spec["gauges"])
    assert h == W.collect(w, d1)                          # bit-identical data for every arm
    dec = W.decouple(h, W.design(spec, 99, 36))
    assert [r["readings"] for r in dec] == [r["readings"] for r in h]
    assert [r["settings"] for r in dec] != [r["settings"] for r in h]


# ====================================================================== sandbox
def test_sandbox_contract_imports_and_timers():
    spec = synth_spec()
    hist = synth_hist(spec)
    bad_import = "import os\ndef fit(h):\n    return None\ndef predict(h, s, p):\n    return persist(h)\n"
    slow = "def fit(h):\n    while True:\n        pass\ndef predict(h, s, p):\n    return persist(h)\n"
    ok = "import math\ndef fit(h):\n    return None\ndef predict(h, s, p):\n    return persist(h)\n"
    res = run_job([bad_import, slow, ok, STEP], spec, {"main": hist},
                  [{"op": "preq", "hist": "main", "from": 30, "to": 32}], fit_s=0.5)
    assert "only `import math`" in res[0]["load"]
    assert res[1]["load"] is None and all(r.get("err") == "timeout" for r in res[1]["ops"][0])
    assert all("p" in r for r in res[2]["ops"][0])
    assert res[2]["ops"][0][0]["p"]["cc33"] == hist[29]["readings"]["cc33"]
    assert all("p" in r for r in res[3]["ops"][0])


def test_helpers_lstsq_and_library_callables():
    spec = synth_spec()
    hist = synth_hist(spec)
    prog = ('def fit(h):\n    b = lstsq([[1.0, 2.0], [1.0, 3.0], [1.0, 5.0]], [5.0, 7.0, 11.0])\n'
            '    return [b, M01_fit(h)]\n'
            'def predict(h, s, p):\n    out = M01_predict(h, s, p[1])\n    out["cost"] = p[0][1]\n    return out\n')
    res = run_job([prog], spec, {"main": hist}, [{"op": "preq", "hist": "main", "from": 20, "to": 21}],
                  library=[("M01", STEP)])
    p = res[0]["ops"][0][0]["p"]
    assert abs(p["cost"] - 2.0) < 1e-6 and p["cc33"] is not None


# ====================================================================== metrics
def test_metrics_persistence_and_perfect():
    spec = synth_spec()
    hist = synth_hist(spec)
    sc = M.scales(hist, spec["targets"])
    ticks = list(range(5, 36))
    pers = [M.persistence(hist, t, spec["targets"]) for t in ticks]
    m, b, r = M.heldout_ratio([{"p": p} for p in pers], hist, ticks, sc)
    assert abs(r - 1.0) < 1e-12
    perfect = [{k: M.value(hist[t], k) for k in spec["targets"]} for t in ticks]
    assert M.mean(M.series_errors(perfect, hist, ticks, sc)) == 0.0
    wild = [{k: 1e12 for k in spec["targets"]} for _ in ticks]
    assert M.mean(M.series_errors(wild, hist, ticks, sc)) == M.CLIP
    assert M.mean(M.series_errors([None] * len(ticks), hist, ticks, sc)) == b      # failed -> persistence


# ====================================================================== schemas
def test_admission_needs_origin_and_sibling():
    spec = synth_spec()
    spec2 = synth_spec(levers=("dd44", "ee55", "ff66"), gauges=("gg77",))
    h1, h2 = synth_hist(spec, lag=2, seed=1), synth_hist(spec2, lag=3, seed=2)
    v = SC.verify(DELAY, [("origin", spec, h1), ("sibling", spec2, h2)])
    assert v["admitted"], v
    pers = "def fit(h):\n    return None\ndef predict(h, s, p):\n    return persist(h)\n"
    assert not SC.verify(pers, [("origin", spec, h1), ("sibling", spec2, h2)])["admitted"]
    # works on its origin only: hard-wired to the origin's first lever name -> fails on the sibling
    wired = DELAY.replace("for l in LEVERS:", "for l in ['aa11']:")
    assert SC.hardcoded_names(wired, spec) == ["aa11"]
    assert not SC.verify(wired, [("origin", spec, h1), ("sibling", spec2, h2)])["admitted"]


def test_grounding_ranks_and_checkpoints():
    spec = synth_spec()
    hist = synth_hist(spec, lag=2, seed=3)
    noise = "def fit(h):\n    return None\ndef predict(h, s, p):\n    return {k: 0.0 for k in TARGETS}\n"
    lib = SC.Library("exp", [SC.Schema("M01", "zero", "r", noise, "o1", 1, {"origin_ratio": 0.9, "sibling_ratio": 0.9}),
                             SC.Schema("M02", "delay", "r", DELAY, "o2", 3, {"origin_ratio": 0.5, "sibling_ratio": 0.6},
                                       [{"world_index": 4, "ratio": 0.7}, {"world_index": 9, "ratio": 0.8}])])
    g = SC.ground(lib, spec, hist[:28])
    assert [r["id"] for r in g["ranking"]] == ["M02", "M01"]
    assert g["ranking"][0]["ratio"] < 1.0 < g["ranking"][1]["ratio"]
    assert len(lib.upto(2)) == 1 and len(lib.upto(3)) == 2
    assert lib.upto(5).get("M02").transfers == [{"world_index": 4, "ratio": 0.7}]


# ====================================================================== agent loop
def _scripted(record: list):
    def reply(msgs, purpose):
        record.append((purpose, msgs[-1]["content"]))
        if purpose.startswith("consolidate"):
            return "NAME: step_response\nROLES: gauges move by a gain times the change of each lever.\n```python\n" \
                   + STEP + "```"
        return "A step-response model.\n```python\n" + STEP + "```"
    return ScriptedLLM(reply)


def test_episode_no_lookahead_and_identical_framing():
    spec = synth_spec()
    hist = synth_hist(spec, lag=1, seed=4)
    cfg = A.EpisodeConfig(ticks=36, calls=(6, 12, 20, 28))
    seen: list = []
    ep = A.run_episode(A.Facility(spec, hist), _scripted(seen), None, cfg)
    assert [c["tick"] for c in ep.calls] == [6, 12, 20, 28] and all(c["accepted"] for c in ep.calls)
    for (purpose, user), c in zip(seen, (6, 12, 20, 28)):
        table = user.split("DATA:")[1].split("\n\n")[0]
        rows = [ln for ln in table.splitlines()[2:] if re.match(r"^\d+ \|", ln)]
        assert len(rows) == c and rows[-1].startswith(f"{c - 1} |")          # never a tick beyond now
        assert "MECHANISM SCHEMAS" not in user
    assert sorted(ep.preds) == list(range(1, 36))
    # an experienced and a control library get the same framing; only the schema content differs
    lib_e = SC.Library("exp", [SC.Schema("M01", "step_response", "roles e", STEP, "o", 1,
                                         {"origin_ratio": 0.8, "sibling_ratio": 0.9})])
    lib_c = SC.Library("ctrl", [SC.Schema("M01", "level_drift", "roles c", STEP.replace("ridge=1.0", "ridge=2.0"), "o",
                                          1, {"origin_ratio": 0.8, "sibling_ratio": 0.9})])
    se, sc_ = [], []
    A.run_episode(A.Facility(spec, hist), _scripted(se), lib_e, cfg)
    A.run_episode(A.Facility(spec, hist), _scripted(sc_), lib_c, cfg)
    for (_, ue), (_, uc) in zip(se, sc_):
        assert "MECHANISM SCHEMAS FROM YOUR EARLIER EXPERIENCE" in ue and "MECHANISM SCHEMAS FROM YOUR EARLIER EXPERIENCE" in uc
        strip = lambda u: re.sub(r"```python.*?```", "", u, flags=re.S).replace("step_response", "N") \
            .replace("level_drift", "N").replace("roles e", "R").replace("roles c", "R")
        assert re.sub(r"ratio here: [0-9.]+", "", strip(ue)) == re.sub(r"ratio here: [0-9.]+", "", strip(uc))


def test_training_step_and_eval_with_scripted_llm():
    from swm2.gml_cru import runner as R
    lib = SC.Library("exp")
    seen: list = []
    llm = _scripted(seen)
    w, sib = W.train_world("scm_additive", 21), W.train_world("scm_additive", 22)
    rec = R.train_step(1, w, sib, llm, lib)
    assert rec["cost"]["n_calls"] >= 4 and rec["library_after"] == len(lib)
    assert lib.log and lib.log[-1]["world_index"] == 1
    ev = R.run_world(W.eval_world("scm_invu", W.VAL_SEED0 + 9001), llm, lib.upto(1), "exp1")
    assert set(ev["probe"]) == {"6", "12", "20", "28", "36"}
    assert ev["ticks_to_threshold"] in (6, 12, 20, 28, 36, 48)
    assert ev["control"]["score"] is not None and math.isfinite(ev["control"]["score"])
    for _, user in seen:                                        # nothing private reaches the model
        assert "scm_" not in user and "abm_" not in user and "truth" not in user.lower()


def test_agent_code_never_reads_private_state():
    for mod in ("agent.py", "prompts.py", "schemas.py", "sandbox.py", "metrics.py"):
        src = (PKG / mod).read_text()
        tree = ast.parse(src)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
                {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        imports = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert not any("evaluator" in i or "experimenter" in i for i in imports), (mod, imports)
        assert not {"truth", "info", "_mech", "_task"} & names, (mod, {"truth", "info", "_mech", "_task"} & names)
    assert "_mech" not in inspect.getsource(A)


# ====================================================================== statistics
def test_paired_stats():
    s = ST.paired([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 5.0])
    assert s["n"] == 4 and abs(s["mean"] - 0.5) < 1e-12 and s["wins"] == 3 and s["losses"] == 1
    assert abs(ST.sign_test(3, 1) - 0.625) < 1e-12 and ST.sign_test(8, 0) < 0.01
    assert ST.paired([None], [1.0])["n"] == 0


def test_length_matched_control_fill_rule():
    ok = SC.Schema("M01", "a", "r", STEP, "w1", 1, {"origin_ratio": 0.9, "sibling_ratio": 0.9})
    log = [{"origin": "w2", "world_index": 2, "calls": [
        {"attempt": 1, "verdict": "rejected", "name": "b", "roles": "rb", "code": "B",
         "verify": {"per_world": {"origin": {"ratio": 1.2}, "unseen sibling": {"ratio": 1.01}}}},
        {"attempt": 2, "verdict": "no schema program in the reply"}]},
        {"origin": "w3", "world_index": 3, "calls": [
            {"attempt": 1, "verdict": "rejected", "name": "c", "roles": "rc", "code": "C",
             "verify": {"per_world": {"origin": {"ratio": 1.05}, "unseen sibling": {"ratio": 1.1}}}},
            {"attempt": 2, "verdict": "rejected", "name": "d", "roles": "rd", "code": "D",
             "verify": {"per_world": {"origin": {"ratio": None}, "unseen sibling": {"ratio": 0.5}}}}]}]
    lib = SC.Library("ctrl", [ok], log)
    m = SC.length_matched(lib, 3)
    assert [s.code for s in m.schemas] == [STEP, "C", "B"]           # admitted first, then max-ratio 1.1 < 1.2
    assert [s.id for s in m.schemas] == ["M01", "M02", "M03"]
    assert m.schemas[1].evidence["admitted"] is False and m.schemas[1].evidence["sibling_ratio"] == 1.1
    assert len(SC.length_matched(lib, 1)) == 1 and len(SC.length_matched(lib, 9)) == 3
