"""ACCEL-COCOA (docs/ACCELERATION.md section 8): statistically valid held-out evidence for unit-level providers.

COCOA's and RUDDER's held-out loss on a chunk is a function of the chunk's credit units, not of its records. Live
runs 7-10: COCOA's guard sample was 2 records of one segment, so its 2 chunks were one measurement counted twice
(paired SE exactly 0, tolerance at the 1e-4 floor). Research switches (all off by default):

* slow_guard_unit_chunks (feat/cam-accel): chunks hold whole units, at most one chunk per unit;
* slow_guard_paired_draws: a held-out cell's random draws (COCOA's max_pairs subsample) are the same before and after;
* slow_guard_evidence: the verdict records how independent the evidence is and what a veto rests on
  ("demonstrated_degradation" / "rise_not_significant" / "insufficient_independent_evidence") - record only.

Losses with a known adapter effect per credit unit (UnitEffect, as the Linear probes of test_dx_slow_r2) make the
statistics exact; the real COCOA checks the draws and the held-out / training separation.
"""
import math
import statistics
import zlib

import numpy as np
import pytest
import torch

from cam_live.config import CamLiveConfig
from cam_live.credit.learner import LearnerSettings, _t_critical
from cam_live.learning_api import TIMESCALE_FREQUENT, UpdatePlan
from cam_live.nn.api import GROUP_ADAPTERS

RESEARCH = ("slow_guard_unit_chunks", "slow_guard_paired_draws", "slow_guard_evidence")


class UnitEffect:
    """Judged records-only loss: the mean over the chunk's distinct units (at most 8, as COCOA) of base_u + s_u x,
    x = the adapters' summed change / sqrt(n); s_u ~ N(mu, 1) drawn per (population, unit)."""
    timescale = TIMESCALE_FREQUENT
    adapter_grad = False
    needs_latents = False
    uses_batch = False
    weight = 1.0

    def __init__(self, model, allowed, name="unit_effect", mu=0.0):
        self.name, self.allowed, self.mu, self.pop = name, set(allowed), mu, 0
        self.p0 = [p.detach().clone() for p in model.param_groups()[GROUP_ADAPTERS]]
        self.n = sum(p.numel() for p in self.p0)

    def loss_unit_of(self, record):
        return record.objective_id

    def eligible(self, record):
        return record.exp_id in self.allowed

    def loss(self, model, batch, store):
        units = list(dict.fromkeys(r.objective_id for r in batch.records))[:8]
        if not units:
            return None, {}
        ps = model.param_groups()[GROUP_ADAPTERS]
        x = sum(float((p.detach() - q).double().sum()) for p, q in zip(ps, self.p0)) / math.sqrt(self.n)
        vals = []
        for u in units:
            g = np.random.default_rng([self.pop, zlib.crc32(u.encode())])
            base, s = 1.0 + 0.1 * g.standard_normal(), self.mu + g.standard_normal()
            vals.append(base + s * x)
        return torch.tensor(sum(vals) / len(vals), dtype=torch.float64), {}


def _unit_lab(lab_factory, **settings):
    cfg = CamLiveConfig.debug()
    st = dict(slow_guard=True, val_split="objective", val_fraction=0.4, val_batch=32, slow_guard_chunks=8,
              warmup_steps=0)
    st.update(settings)
    torch.manual_seed(0)
    lab = lab_factory(n_worlds=30, n_decisions=16, cfg=cfg, world=False, policy=False, credit=False,
                      settings=LearnerSettings.from_cfg(cfg, **st))
    held = {}
    for r in lab.store.iter_records(since_seq=0):
        if r.objective_id and lab.learner.is_validation(r):
            held.setdefault(r.objective_id, []).append(r)
    objs = sorted(held, key=lambda o: zlib.crc32(o.encode()))
    return lab, held, objs


def _provider(lab, held, objs, sizes, mu=0.0):
    allowed = [r.exp_id for o, k in zip(objs, sizes) for r in sorted(held[o], key=lambda r: r.seq)[:k]]
    L = lab.learner
    L.providers = []
    p = L.register(UnitEffect(lab.model, allowed, mu=mu))
    L.refresh_eligibility(full=True)
    return p


def _perturb(model, eps):
    ps = model.param_groups()[GROUP_ADAPTERS]
    n = sum(p.numel() for p in ps)
    with torch.no_grad():
        for p in ps:
            p.add_(eps / math.sqrt(n))


def _restore(model, saved):
    with torch.no_grad():
        for p, w in zip(model.param_groups()[GROUP_ADAPTERS], saved):
            p.copy_(w)


def _judge(L, name, eps=1e-3):
    saved = [p.detach().clone() for p in L.model.param_groups()[GROUP_ADAPTERS]]
    before = L._validation_cells()
    _perturb(L.model, eps)
    after = L._validation_cells()
    _restore(L.model, saved)
    return L._guard_verdict(before, after)["by_provider"][name]


def test_the_research_switches_are_off_by_default_and_in_every_canonical_config():
    import glob
    import os
    d = LearnerSettings()
    assert all(getattr(d, k) is False for k in RESEARCH) and d.slow_reader_fallback is False
    root = os.path.join(os.path.dirname(__file__), "..", "..", "configs")
    for path in glob.glob(os.path.join(root, "cam_live*.yaml")):
        ls = LearnerSettings.from_cfg(CamLiveConfig.load(path))
        assert all(getattr(ls, k) is False for k in RESEARCH), path


def test_t_critical_matches_the_guards_level():
    assert _t_critical(2.0, 0) == math.inf
    assert abs(_t_critical(2.0, 1) - 13.97) < 0.01 and abs(_t_critical(2.0, 7) - 2.43) < 0.01
    assert abs(_t_critical(2.0, 10_000) - 2.0) < 1e-3


def test_one_unit_counted_several_times_is_insufficient_evidence_under_either_chunking(lab_factory):
    """Live COCOA (runs 7-10): 2 held-out records of one segment. Record chunks: n chunks that are copies (SE 0);
    unit chunks: one chunk. Same paired change, same tolerance (the floor: nothing relaxed), same verdict; the
    record says the veto rests on insufficient independent evidence, not on a demonstrated degradation."""
    lab, held, objs = _unit_lab(lab_factory, slow_guard_evidence=True)
    L = lab.learner
    p = _provider(lab, held, objs, [4], mu=1.0)
    p.pop = 3
    rec = _judge(L, p.name)
    L.settings.slow_guard_unit_chunks = True
    uni = _judge(L, p.name)
    assert rec["n_chunks"] == 4 and rec["paired_se"] == 0.0 and uni["n_chunks"] == 1
    assert abs(rec["paired_change"] - uni["paired_change"]) < 1e-12 and rec["paired_change"] != 0.0
    assert rec["tolerance"] == uni["tolerance"] == rec["min_tolerance"] and rec["accepted"] == uni["accepted"]
    assert rec["evidence"]["noise_estimate"] == "correlated" and uni["evidence"]["noise_estimate"] == "none"
    assert rec["evidence"]["units"] == uni["evidence"]["units"] == 1
    assert rec["evidence"]["chunks_share_units"] and rec["evidence"]["distinct_chunk_unit_sets"] == 1
    for v in (rec, uni):
        assert not v["evidence"]["significant"]
        if not v["accepted"]:
            assert v["evidence"]["veto_basis"] == "insufficient_independent_evidence"


def test_shared_units_understate_the_noise_and_unit_chunks_do_not(lab_factory):
    """3 held-out units x 6 records (the live pools held 1-3 units). Unit effects redrawn in every replication with
    mean 0: the spread of the paired change over replications is the real uncertainty about new units. Record chunks
    report an SE ~3x too small (and, at z = 2, vetoed ~28 % of these no-degradation steps in the 400-replication
    study); unit chunks are calibrated and the t-based label stays near its nominal level."""
    lab, held, objs = _unit_lab(lab_factory, slow_guard_evidence=True)
    L = lab.learner
    p = _provider(lab, held, objs, [6, 6, 6], mu=0.0)
    out = {}
    for unit in (False, True):
        L.settings.slow_guard_unit_chunks = unit
        rows = []
        for rep in range(60):
            p.pop = rep
            rows.append(_judge(L, p.name))
        sd = statistics.pstdev(v["paired_change"] for v in rows)
        rms = math.sqrt(statistics.mean(v["paired_se"] ** 2 for v in rows))
        out[unit] = (rms / sd, sum(v["evidence"]["significant"] for v in rows), rows)
    assert out[False][0] < 0.5 and 0.7 < out[True][0] < 1.4, (out[False][0], out[True][0])
    assert all(v["n_chunks"] == 3 and v["evidence"]["noise_estimate"] == "independent" for v in out[True][2])
    assert all(v["evidence"]["noise_estimate"] == "correlated" for v in out[False][2])
    assert out[False][1] == 0 and out[True][1] <= 6                  # never "significant" from correlated chunks


def test_a_real_degradation_over_independent_units_is_still_vetoed_and_shown(lab_factory):
    """8 held-out units x 2 records, every unit harmed on average (mu = +3 sd): vetoed with either chunking; only
    unit chunks (disjoint units) give a significant t-test, labelled demonstrated_degradation."""
    lab, held, objs = _unit_lab(lab_factory, slow_guard_evidence=True)
    L = lab.learner
    p = _provider(lab, held, objs, [2] * 8, mu=3.0)
    for unit in (False, True):
        L.settings.slow_guard_unit_chunks = unit
        basis = []
        for rep in range(20):
            p.pop = rep
            v = _judge(L, p.name)
            assert not v["accepted"] and v["paired_change"] > v["tolerance"]
            basis.append(v["evidence"]["veto_basis"])
        if unit:
            assert basis.count("demonstrated_degradation") >= 18, basis
        else:
            assert set(basis) == {"insufficient_independent_evidence"}
    g = L._guard_verdict(L._validation_cells(), L._validation_cells())        # no change: nothing to explain
    assert g["accepted"] and g["veto_basis"] == {} and g["degradation_demonstrated"] is False


def test_the_evidence_record_changes_no_tolerance_and_no_verdict(lab_factory):
    lab, held, objs = _unit_lab(lab_factory)
    L = lab.learner
    p = _provider(lab, held, objs, [2, 16, 1, 1], mu=0.5)
    saved = [x.detach().clone() for x in L.model.param_groups()[GROUP_ADAPTERS]]
    for rep in range(10):
        p.pop = rep
        before = L._validation_cells()
        _perturb(L.model, 1e-3)
        after = L._validation_cells()
        _restore(L.model, saved)
        L.settings.slow_guard_evidence = False
        off = L._guard_verdict(before, after)
        L.settings.slow_guard_evidence = True
        L._validation_cells()                                       # the sample's unit structure
        on = L._guard_verdict(before, after)
        assert "evidence" not in off["by_provider"][p.name] and "veto_basis" not in off
        ev = on["by_provider"][p.name].pop("evidence")
        on.pop("veto_basis"), on.pop("degradation_demonstrated")
        assert on == off and ev["units"] == 4


def test_unit_chunks_keep_the_same_held_out_records_and_no_training_record(lab_factory):
    """The chunking changes how the held-out sample is grouped, never which records are in it; every one is held out
    for every provider and none is a training record (the separation the guard relies on)."""
    lab, held, objs = _unit_lab(lab_factory)
    L = lab.learner
    p = _provider(lab, held, objs, [2, 16, 3], mu=0.0)
    seen = {}
    orig = p.loss

    def spy(model, batch, store, _k=None):
        seen.setdefault(L.settings.slow_guard_unit_chunks, []).append([r.exp_id for r in batch.records])
        return orig(model, batch, store)
    p.loss = spy
    for unit in (False, True):
        L.settings.slow_guard_unit_chunks = unit
        L._validation_cells()
    flat = {u: sorted(e for c in seen[u] for e in c) for u in seen}
    assert flat[False] == flat[True] and len(flat[True]) == 21 and len(set(flat[True])) == 21
    unit_sets = [{lab.store.get(e).objective_id for e in c} for c in seen[True]]
    assert len(unit_sets) == 3 and all(len(s) == 1 for s in unit_sets)          # one chunk per unit, disjoint
    for e in flat[True]:
        r = lab.store.get(e)
        assert L.is_validation(r) and not r.eligible.get(p.name) and r.eligible.get("val:" + p.name)


def _cocoa_lab(lab_factory, **st):
    cfg = CamLiveConfig.debug()
    cfg.optim.lr_adapters = 1e-3
    cfg.backbone.embed_cache_dedup = False
    cfg.backbone.embed_grad_only_in_grad_mode = False
    s = dict(slow_guard=True, val_split="objective", val_fraction=0.3, slow_batch_size=4, warmup_steps=0,
             val_batch=32, slow_guard_chunks=8)
    s.update(st)
    torch.manual_seed(0)
    lab = lab_factory(n_worlds=16, n_decisions=6, cfg=cfg, world=True, policy=False, credit=True, bridge=True,
                      settings=LearnerSettings.from_cfg(cfg, **s))
    lab.learner.refresh_eligibility(full=True)
    torch.manual_seed(1)
    for _ in range(2):
        lab.learner.learn(UpdatePlan(trigger="test", timescales=(TIMESCALE_FREQUENT,), max_steps=2))
    return lab


def test_paired_draws_make_cocoas_subsampled_cells_paired_and_leave_the_global_rng(lab_factory):
    """COCOA draws max_pairs of a unit's pairs with the global generator (a closed live lifetime: 2014 pairs > 512).
    Two validation passes of unchanged weights then differ - a 'change' that is only the draw - and consume the RNG.
    With slow_guard_paired_draws both passes evaluate the same pairs: paired change exactly 0, RNG untouched."""
    lab = _cocoa_lab(lab_factory, slow_guard_evidence=True)
    L = lab.learner
    lab.cocoa.max_pairs = 8
    torch.manual_seed(5)
    a, b = L._validation_cells(), L._validation_cells()
    ka = [k for k in a if k[0] == "cocoa"]
    assert ka and any(a[k] != b[k] for k in ka)
    L.settings.slow_guard_paired_draws = True
    for unit in (False, True):
        L.settings.slow_guard_unit_chunks = unit
        rng = torch.get_rng_state()
        a, b = L._validation_cells(), L._validation_cells()
        assert torch.equal(rng, torch.get_rng_state())
        assert a == b and any(k[0] == "cocoa" for k in a)
        v = L._guard_verdict(a, b)["by_provider"]["cocoa"]
        assert v["paired_change"] == 0.0 and v["accepted"]
    lab.cocoa.max_pairs = 512                       # below the pair count nothing is drawn: the switch changes nothing
    L.settings.slow_guard_paired_draws = False
    ref = L._validation_cells()
    L.settings.slow_guard_paired_draws = True
    assert L._validation_cells() == ref


def test_cocoas_held_out_units_are_disjoint_from_its_training_units_under_the_objective_split(lab_factory):
    """The evidence record counts held-out units the provider itself trained on (live: the record-split first
    segment seg00000 was COCOA's only held-out unit and a training unit of COCOA). Under the objective split there are
    none; under the record split the held-out records sit in units COCOA trains on."""
    for split in ("objective", "record"):
        lab = _cocoa_lab(lab_factory, val_split=split, slow_guard_evidence=True, slow_guard_unit_chunks=True)
        L, cocoa = lab.learner, lab.cocoa
        cells = L._validation_cells()
        info = L._guard_sample_info["cocoa"]
        v = L._guard_verdict(cells, cells)["by_provider"]["cocoa"]["evidence"]
        assert v["units"] == info["units"] >= 2 and not v["chunks_share_units"]
        recs = L.store.sample(L.settings.val_batch, loss="val:cocoa", seed=L.settings.seed, strata={"family": 1.0})
        units = {cocoa.loss_unit_of(r) for r in recs}
        assert v["units_trained_on"] == len(units & set(cocoa.trained_objectives))
        if split == "objective":
            assert v["units_trained_on"] == 0
        else:
            assert v["units_trained_on"] >= 1


def test_the_offline_comparison_overrides_give_what_the_switches_give(lab_factory):
    """scripts/accel_profile.py --guard-alt evaluates another chunking on the same adapters in one process."""
    lab, held, objs = _unit_lab(lab_factory)
    L = lab.learner
    _provider(lab, held, objs, [2, 16, 3])
    info = {}
    alt = L._validation_cells(unit_chunks=True, paired_draws=True, info_out=info)
    L.settings.slow_guard_unit_chunks = L.settings.slow_guard_paired_draws = True
    assert alt == L._validation_cells() and info["unit_effect"]["units"] == 3
    assert not info["unit_effect"]["chunks_share_units"] and L._guard_sample_info == {}     # evidence off: untouched


@pytest.mark.parametrize("split", ["objective"])
def test_the_reader_fallback_protects_cocoa_on_training_units_when_the_batch_has_no_matured_unit(lab_factory, split):
    """slow_reader_fallback with a batch of real immature lifetimes (no protection signal of its own): COCOA is
    protected on its newest matured training units (never a held-out record), and the applied update is first-order
    non-increasing for it."""
    import json
    from cam_live.credit.labkit import collect_family
    from cam_live.diagnostics.world import LabConfig
    from cam_live.learning_api import TIMESCALE_SLOW
    lab = _cocoa_lab(lab_factory, val_split=split, slow_micro_batch=1, slow_reader_fallback=True)
    L = lab.learner
    collect_family(lab.store, lab.linker, LabConfig(n_channels=4, family="lab/base"), 3, 6, seed=77, clock=lab.clock,
                   mature=False, close=False)
    L.refresh_eligibility(full=True)
    imm = [r for r in lab.store.iter_records(since_seq=0)
           if "_7700" in r.objective_id and not L.is_validation(r)][:4]
    assert len(imm) == 4 and not any(r.eligible.get("cocoa") for r in imm)
    L._sample = lambda providers, n, fresh_ids=(): (list(imm), {"controlled": 4})
    torch.manual_seed(3)
    rec = L.learn(UpdatePlan(trigger="t", timescales=(TIMESCALE_SLOW,)))[-1]
    notes = json.loads(rec.notes)
    fb = notes["reader_fallback"]["cocoa"]
    assert fb and "cocoa" in notes["protected_readers"]
    for e in fb:
        r = lab.store.get(e)
        assert r.eligible.get("cocoa") and not L.is_validation(r)
    up = notes["update_projection"]
    assert up["first_order_change_after"]["cocoa"] <= 1e-9 * max(1.0, abs(up["first_order_change_before"]["cocoa"]))


def test_the_profile_tools_guard_alternatives_judge_the_same_update_and_leave_the_step_untouched(lab_factory):
    """scripts/accel_profile.py --guard-alt (the GPU replay of section 8): the alternative verdicts are those of the
    switches on the same pre- / post-step adapters; adapters, settings and RNG are as before afterwards."""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "accel_profile.py")
    spec = importlib.util.spec_from_file_location("accel_profile_under_test", path)
    ap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ap)
    lab, held, objs = _unit_lab(lab_factory)
    L, m = lab.learner, lab.model
    p = _provider(lab, held, objs, [2, 16, 3], mu=1.0)
    p.pop = 4
    params = m.param_groups()[GROUP_ADAPTERS]
    w_before = [x.detach().float().cpu().clone() for x in params]
    pre_cache = m.backbone.cache_state()
    before = L._validation_cells()
    _perturb(m, 1e-3)
    post = [x.detach().clone() for x in params]
    after = L._validation_cells()
    settings = dict(vars(L.settings))
    rng = torch.get_rng_state()
    out = ap.guard_alternatives(L, L._guard_verdict, params, w_before, pre_cache, (), ap.GUARD_ALTS)
    assert torch.equal(rng, torch.get_rng_state()) and dict(vars(L.settings)) == settings
    assert all(torch.equal(x, y) for x, y in zip(params, post))
    assert out["evidence"]["by_provider"][p.name]["d"] == L._guard_verdict(before, after)["by_provider"][p.name][
        "paired_change"]
    _restore(m, w_before)
    L.settings.slow_guard_unit_chunks = L.settings.slow_guard_evidence = True
    b = L._validation_cells()
    _restore(m, post)
    a = L._validation_cells()
    ref = L._guard_verdict(b, a)["by_provider"][p.name]
    got = out["unit"]["by_provider"][p.name]
    assert got["d"] == ref["paired_change"] and got["n"] == ref["n_chunks"] == 3 and got["evidence"] == ref["evidence"]
    assert out["evidence"]["by_provider"][p.name]["evidence"]["noise_estimate"] == "correlated"
