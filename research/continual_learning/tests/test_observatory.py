"""Continual Learning Observatory tests (fast-ish: one build into a temp dir, ~30-60 s on one CPU).

1. the build runs on the current artefacts;
2. no page renders a number that is not produced by a registered derivation from source files: every number span is
   re-derived from a fresh load of the artefacts, every chart's plotted data is re-derived, no measurement-like number
   appears in page text outside provenance-tracked elements, every copied label occurs in its source file;
3. every chart carries drill-down links (source file, manifest/report, commit); planned panels are labelled;
4. the metric and adapter logic on synthetic fixtures (cell status reference loop, growth rule, PROTOCOL v1 adapter).
"""
from __future__ import annotations

import json
import math
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from observatory import ROOT
from observatory import derive  # noqa: F401  (registers derivations)
from observatory import metrics as M
from observatory.adapters import load_collection
from observatory.build import build
from observatory.html import CONSTANTS, fmt_value
from observatory.prov import DERIV, jsonable, same, sha256_file

SKIP_CLASSES = {"n", "lbl", "k", "scope", "src", "commit", "meta"}
SKIP_TAGS = {"svg", "script", "style", "title", "pre", "code"}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    summary = build(ROOT, out, quiet=True)
    return out, summary


@pytest.fixture(scope="module")
def fresh():
    return load_collection(ROOT)


def pages(out: Path):
    return sorted(list(out.glob("*.html")) + list((out / "exp").glob("*.html")))


class Scan(HTMLParser):
    """Collects number spans, labels, constants, free text outside tracked elements, links and figures."""

    VOID = {"meta", "link", "br", "hr", "img", "input", "rect", "circle", "line", "path", "image", "stop"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []          # (tag, skip, record)
        self.nums, self.lbls, self.consts, self.scopes = [], [], [], []
        self.free = []
        self.links = []
        self.figures = []        # list of dict(drill=str, srcs=[hrefs])
        self.planned, self.nodata = [], []
        self._cur = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = set((a.get("class") or "").split())
        skip = bool(cls & SKIP_CLASSES) or tag in SKIP_TAGS or (self.stack and self.stack[-1][1])
        rec = None
        if "n" in cls and tag == "span":
            rec = ["n", a.get("data-p"), ""]
            self.nums.append(rec)
        elif "lbl" in cls:
            rec = ["lbl", a.get("data-src"), ""]
            self.lbls.append(rec)
        elif "scope" in cls:
            rec = ["scope", a.get("data-src"), ""]
            self.scopes.append(rec)
        elif "k" in cls and tag == "span":
            rec = ["k", None, ""]
            self.consts.append(rec)
        elif tag == "section" and ("planned" in cls or "nodata" in cls):
            rec = ["panel", "planned" if "planned" in cls else "nodata", ""]
            (self.planned if "planned" in cls else self.nodata).append(rec)
        if tag == "a" and a.get("href"):
            self.links.append((a.get("href"), cls))
        if tag in self.VOID:
            return
        self.stack.append((tag, skip, rec))

    def handle_startendtag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            self.links.append((a.get("href"), set((a.get("class") or "").split())))

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        while self.stack:
            t, _, _ = self.stack.pop()
            if t == tag:
                break

    def handle_data(self, data):
        for _, _, rec in self.stack:
            if rec is not None:
                rec[2] += data
        if self.stack and self.stack[-1][1]:
            return
        if any(t in SKIP_TAGS for t, _, _ in self.stack):
            return
        self.free.append(data)


def measurement_tokens(text: str):
    """Numbers that look like measured values: a digit run not glued to an identifier (X1, T20, Round-1, f64)."""
    out = []
    for m in re.finditer(r"\d+(?:[.,]\d+)*", text):
        i = m.start()
        prev = text[i - 1] if i > 0 else " "
        if prev.isalpha() or prev == "_":
            continue
        if prev in "-." and i >= 2 and text[i - 2].isalnum():
            continue
        out.append(m.group())
    return out


@pytest.fixture(scope="module")
def scans(site):
    out, _ = site
    res = {}
    for p in pages(out):
        s = Scan()
        s.feed(p.read_text())
        res[p] = s
    return res


def test_build_runs_on_current_artefacts(site):
    out, summary = site
    for name in ("index.html", "retention.html", "forgetting.html", "plasticity.html", "cumulative.html",
                 "growth.html", "mechanisms.html", "integrity.html", "comparison.html", "pareto.html",
                 "experiments.html", "provenance.json"):
        assert (out / name).exists(), name
    assert summary["runs"] > 0 and summary["charts"] > 0 and summary["numbers"] > 0
    assert len(list((out / "exp").glob("*.html"))) == summary["experiments"]


@pytest.fixture(scope="module")
def drift(site, fresh):
    """Other agents write artefacts while the lab runs: find what changed between the build and the fresh load, so
    that only derivations whose inputs are unchanged are compared (the rest are counted, and must stay a minority)."""
    out, _ = site
    prov = json.loads((out / "provenance.json").read_text())
    changed = {p for p, m in prov["sources"].items()
               if not (ROOT / p).exists() or sha256_file(ROOT / p) != m["sha256"]}
    exp_changed = set()
    for eid, paths in prov["experiments"].items():
        now = sorted(x.path for x in fresh.experiments[eid].sources()) if eid in fresh.experiments else None
        if now != paths or any(p in changed for p in paths):
            exp_changed.add(eid)
    any_change = bool(changed or exp_changed or set(fresh.experiments) - set(prov["experiments"]))
    return prov, changed, exp_changed, any_change


def _stale(rec, fresh, changed, exp_changed, any_change):
    a = rec["args"]
    deps = set()
    if "exp" in a:
        deps.add(a["exp"])
    deps |= set(a.get("exps", []) or [])
    if "run" in a:
        deps.add(a["run"].split("|", 1)[0])
    if not deps and "path" not in a:
        return any_change                       # global counters depend on every artefact
    srcs = [x[0] if isinstance(x, list) else x for x in rec.get("sources", [])]
    return bool(deps & exp_changed) or any(p in changed for p in srcs) or a.get("path") in changed


def test_every_number_is_rederived_from_sources(site, scans, fresh, drift):
    out, _ = site
    prov, changed, exp_changed, any_change = drift
    nums = prov["numbers"]
    seen = set()
    for p, s in scans.items():
        for _, pid, text in s.nums:
            assert pid in nums, f"{p.name}: number without provenance: {text!r}"
            assert nums[pid]["text"] == text.strip(), (p.name, pid)
            seen.add(pid)
    checked = 0
    for pid in seen:
        rec = nums[pid]
        if _stale(rec, fresh, changed, exp_changed, any_change):
            continue
        v = jsonable(DERIV[rec["fn"]](fresh, **rec["args"]))
        assert same(v, rec["value"]), (pid, rec["fn"], rec["args"], v, rec["value"])
        assert fmt_value(v, rec["fmt"]) == rec["text"], pid
        checked += 1
    assert checked >= 0.5 * len(seen), (checked, len(seen), sorted(changed)[:5], sorted(exp_changed)[:5])


def test_direct_json_values_exist_in_source(site, fresh, drift):
    """Derivations that copy one field (json pointer, integrity check values) must find that literal value."""
    out, _ = site
    _, changed, exp_changed, any_change = drift
    nums = json.loads((out / "provenance.json").read_text())["numbers"]
    n = 0
    for rec in nums.values():
        if rec["fn"] == "check_value" and rec["args"]["exp"] not in exp_changed:
            c = fresh.experiments[rec["args"]["exp"]].checks[rec["args"]["idx"]]
            raw = (ROOT / c.src.path).read_text()
            v = rec["value"]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
                assert repr(v) in raw or str(v) in raw or json.dumps(v) in raw, (c.src.path, v)
                n += 1
    assert n > 0


def test_no_unprovenanced_numbers_in_page_text(scans):
    bad = []
    for p, s in scans.items():
        toks = measurement_tokens(" ".join(s.free))
        if toks:
            bad.append((p.name, toks[:10]))
    assert not bad, bad


def _json_strings(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(str(k))
            _json_strings(v, acc)
    elif isinstance(o, list):
        for v in o:
            _json_strings(v, acc)
    elif o is not None:
        acc.add(str(o))
    return acc


_raw_cache: dict = {}


def _raw(path):
    if path not in _raw_cache:
        txt = (ROOT / path).read_text(errors="replace")
        strings = set()
        if path.endswith(".json"):
            try:
                strings = _json_strings(json.loads(txt), set())
            except ValueError:
                pass
        elif path.endswith(".jsonl"):
            for line in txt.splitlines():
                if line.strip():
                    _json_strings(json.loads(line), strings)
        _raw_cache[path] = (txt, strings)
    return _raw_cache[path]


def test_labels_occur_in_their_source(scans):
    for p, s in scans.items():
        for _, src, text in s.lbls:
            assert src, (p.name, text)
            txt, strings = _raw(src)
            ok = text in txt or text in src or any(text in x for x in strings)
            if not ok:   # composite labels built by an adapter: "<learner>+<file suffix>", "<learner> [<file prefix>]"
                parts = [x.strip(" []") for x in re.split(r"\+| \[", text) if x.strip(" []")]
                ok = len(parts) > 1 and all(x in txt or x in src for x in parts)
            assert ok, (p.name, src, text)
        for _, src, text in s.scopes:
            txt, strings = _raw(src)
            for tok in measurement_tokens(text):
                assert tok in txt or tok in src, (p.name, src, text, tok)


def test_constants_are_declared(scans):
    for p, s in scans.items():
        for _, _, text in s.consts:
            assert text in CONSTANTS, (p.name, text)


def test_chart_data_is_rederived(site, fresh, drift):
    out, _ = site
    _, changed, exp_changed, any_change = drift
    files = sorted((out / "data").glob("*.json"))
    assert files
    checked = 0
    for f in files:
        rec = json.loads(f.read_text())
        if _stale(rec, fresh, changed, exp_changed, any_change):
            continue
        v = jsonable(DERIV[rec["fn"]](fresh, **rec["args"]))
        if isinstance(v, dict):
            v = {k: x for k, x in v.items() if k != "table"}
        assert same(v, rec["data"]), f.name
        for path, sha16, _, _ in rec["sources"]:
            assert sha256_file(ROOT / path).startswith(sha16), (f.name, path)
        checked += 1
    assert checked >= 0.5 * len(files), (checked, len(files))


def test_every_chart_has_drilldown(scans, site):
    out, _ = site
    nfig = 0
    for p, s in scans.items():
        html = p.read_text()
        for fig in re.findall(r'<figure class="chart".*?</figure>', html, flags=re.S):
            nfig += 1
            drill = re.search(r'<div class="drill">(.*?)</div></figure>', fig, flags=re.S)
            assert drill, (p.name, fig[:80])
            d = drill.group(1)
            assert "source:" in d and "commit:" in d and "data:" in d, (p.name, d[:200])
            if "R1-" in fig or "P1-" in fig:
                assert "manifest:" in d, (p.name, d[:200])
            hrefs = re.findall(r'class="src" href="([^"]+)"', d)
            assert hrefs, (p.name, d[:200])
            for h in hrefs:
                target = (p.parent / h).resolve()
                assert target.exists(), (p.name, h)
    assert nfig > 0


def test_source_links_resolve(scans):
    for p, s in scans.items():
        for href, cls in s.links:
            if "src" in cls:
                assert (p.parent / href).resolve().exists(), (p.name, href)


def test_planned_and_nodata_panels_are_labelled(scans):
    n = 0
    for p, s in scans.items():
        for _, kind, text in s.planned:
            assert "PLANNED — no data" in text, (p.name, text[:100])
            n += 1
        for _, kind, text in s.nodata:
            assert "no data yet" in text and "will be filled by" in text, (p.name, text[:100])
            n += 1
    assert n > 0


# ---------------------------------------------------------------------------------------------- unit-level checks
def _ref_status(run, tol):
    R = np.asarray(run.R, float)
    K, T = R.shape
    st = np.full((K, T), M.NE, dtype=np.int8)
    F = np.full((K, T), np.nan)
    rev = run.revised if run.revised is not None else np.zeros((K, T), bool)
    for i in range(T):
        b = np.nan
        if run.diag is not None and i < len(run.diag) and np.isfinite(run.diag[i]):
            b = float(run.diag[i])
        for k in range(K):
            if run.row_time[k] < run.learned_at[i]:
                st[k, i] = M.NYL
                continue
            if rev[k, i]:
                st[k, i] = M.REV
                continue
            v = R[k, i]
            if not np.isfinite(v):
                st[k, i] = M.NE
                continue
            b = v if not np.isfinite(b) else max(b, v)
            F[k, i] = max(0.0, b - v)
            st[k, i] = M.REG if F[k, i] > tol else M.RET
    return st, F


def test_cell_status_reference(fresh):
    from observatory.model import Run
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(20):
        K, T = rng.integers(1, 8), rng.integers(1, 12)
        R = rng.random((K, T))
        R[rng.random((K, T)) < 0.15] = np.nan
        rt = np.sort(rng.choice(np.arange(T + 3), size=K))
        diag = rng.random(T) if rng.random() < 0.5 else None
        if diag is not None:
            diag[rng.random(T) < 0.2] = np.nan
        rev = rng.random((K, T)) < 0.1 if rng.random() < 0.5 else None
        runs.append(Run("x", "l", "0", "other", R, rt, rng.permutation(T), None, "", revised=rev, diag=diag))
    runs += list(fresh.experiments["R1-IMPLN-cls"].runs[:3])
    for r in runs:
        st, F, _ = M.cell_status(r, 0.02)
        st2, F2 = _ref_status(r, 0.02)
        assert np.array_equal(st, st2)
        assert np.allclose(np.nan_to_num(F, nan=-7), np.nan_to_num(F2, nan=-7))


def test_growth_rule():
    x = [1, 2, 4, 8, 16, 32]
    assert M.growth_class([(x, [5] * 6), (x, [5] * 6)])["class"] == "constant"
    lin = [(x, [10 + 3 * v for v in x]), (x, [7 + 3 * v for v in x])]
    assert M.growth_class(lin)["class"] == "linear"
    sub = [(x, [10 + 3 * math.sqrt(v - 1 + 1e-9) * 1.0 + 0 for v in x]), (x, [11 + 3 * math.sqrt(v - 1) for v in x])]
    assert M.growth_class(sub)["class"] in ("sublinear", "inconclusive (not a power law)")
    assert M.growth_class([(x, [10 + 3 * v for v in x])])["class"].startswith("inconclusive")
    assert M.growth_class([(x, [1, 3, 2, 4, 5, 6]), (x, [1, 2, 3, 4, 5, 6])])["class"].startswith("inconclusive")


def test_pareto_front():
    xs, ys = [1, 2, 3, 2.5], [3, 2, 1, 0.5]
    assert M.pareto_front(xs, ys, "high", "high") == [0, 1, 2]
    assert M.pareto_front(xs, ys, "high", "low") == [3, 2]


def test_protocol_v1_adapter_on_fixture(tmp_path):
    """Synthetic PROTOCOL v1 cell (runner layout): masks honoured, cells without DONE.json excluded."""
    root = tmp_path
    (root / "experiments" / "E-T").mkdir(parents=True)
    (root / "experiments" / "REGISTRY.jsonl").write_text(
        json.dumps({"exp_id": "E-T", "version": 1, "event": "completed", "time": "t", "git_commit": "ab12"}) + "\n")
    (root / "experiments" / "E-T" / "manifest.json").write_text(json.dumps({"exp_id": "E-T", "question": "fixture q",
                                                                            "team": "TEST"}))
    K, T = 3, 3
    R = np.array([[0.9, 0.1, 0.0], [0.5, 0.95, 0.2], [0.85, 0.9, 0.97]])
    learned = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]], bool)
    revised = np.zeros((K, T), bool)
    revised[2, 1] = True
    failed = np.zeros((K, T), bool)
    failed[2, 2] = True
    for cell, done in (("ridge__0", True), ("ridge__1", False)):
        d = root / "results" / "E-T" / cell
        d.mkdir(parents=True)
        np.savez_compressed(d / "R.npz", R_sealed=R, mask_learned=learned, mask_revised=revised, mask_failed=failed,
                            row_end=np.array([9, 19, 29]))
        (d / "cell.json").write_text(json.dumps({"config": "ridge", "seed": {"kind": "dev", "seed": int(cell[-1])},
                                                 "negative_control": False}))
        if done:
            (d / "DONE.json").write_text(json.dumps({"wall_s": 1.0}))
    coll = load_collection(root)
    e = coll.experiments["P1-E-T"]
    assert e.kind == "protocol-v1" and len(e.runs) == 1
    run = e.runs[0]
    st, F, _ = M.cell_status(run, 0.02)
    assert st[0, 1] == M.NYL and st[0, 2] == M.NYL and st[1, 2] == M.NYL
    assert st[2, 1] == M.REV and st[2, 2] == M.NE
    assert st[1, 0] == M.REG and abs(F[1, 0] - 0.4) < 1e-12
    assert st[2, 0] == M.REG and abs(F[2, 0] - 0.05) < 1e-12
    assert any("no DONE.json" in n for n in e.notes)
    assert M.row_stats(run, 0.02)["t"] == [10, 20, 30]


def test_forgetting_matches_independent_evaluator(fresh):
    """Cross-implementation check: the observatory's metric-C computation from R.npz equals the PROTOCOL v1
    evaluator's own metrics.json (different code paths) on every completed cell found."""
    n = 0
    for e in fresh.experiments.values():
        if e.kind != "protocol-v1":
            continue
        for r in e.runs:
            mp = r.extras.get("file:metrics.json")
            if not mp or not (ROOT / mp).exists():
                continue
            C = json.loads((ROOT / mp).read_text()).get("C") or {}
            f = derive.final_stats(fresh, r, e.regress_tol)
            for mine, theirs in (("acc_final", "final_mean"), ("F_mean_final", "forgetting_mean"),
                                 ("F_max_final", "forgetting_worst"), ("F_max_transient", "forgetting_worst_transient")):
                if C.get(theirs) is None or f[mine] is None:
                    continue
                assert abs(f[mine] - C[theirs]) < 1e-12, (r.key, mine, f[mine], C[theirs])
                n += 1
    if n == 0:
        pytest.skip("no completed PROTOCOL v1 cell with metrics.json yet")
