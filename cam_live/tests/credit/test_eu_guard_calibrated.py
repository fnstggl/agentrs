"""EU guard calibration (docs/EU.md section 10): the per-provider slow-step tolerance under
``slow_guard_rule="calibrated"`` - a veto needs a degradation that is significant (> z paired SE) AND material
(> slow_guard_material_rel of the provider's held-out loss), or larger than slow_guard_max_rel of it however noisy;
with one validation chunk materiality alone decides; no absolute cap. The legacy rule is the default and unchanged."""
import pytest

from cam_live.config import CamLiveConfig
from cam_live.credit.learner import LearnerSettings


def _learner(lab_factory, **settings):
    cfg = CamLiveConfig.debug()
    st = dict(slow_guard=True, val_fraction=0.4, val_batch=32, slow_batch_size=4, warmup_steps=0)
    st.update(settings)
    lab = lab_factory(n_worlds=4, n_decisions=4, cfg=cfg, world=False, policy=False, credit=False,
                      settings=LearnerSettings.from_cfg(cfg, **st))
    return lab.learner


def _cells(loss, changes):
    before = {j: loss for j in range(len(changes))}
    after = {j: loss + c for j, c in enumerate(changes)}
    return before, after


def test_the_legacy_rule_is_the_default_and_unchanged(lab_factory):
    assert LearnerSettings().slow_guard_rule == "legacy"
    L = _learner(lab_factory)
    b, a = _cells(2.5, [0.0017])                                 # OC's fast_prior veto: one chunk, +6.8e-4 relative
    v = L._provider_verdict("fast_prior", b, a)
    assert not v["accepted"] and abs(v["tolerance"] - 2.5e-4) < 1e-12 and v["rule"] == "legacy"


@pytest.mark.parametrize("loss,changes,accepted,why", [
    # a consistent micro-rise (significant, 1.4e-4 relative): not material
    (1.09, [1.5e-4 + 1e-6 * (j % 2) for j in range(8)], True, "significant but immaterial"),
    # bridge grounding at ~10 nats: +0.0113 with paired SE 0.0098 (EU_R4): material but not significant
    (11.5, [0.0113 + x for x in (-0.03, 0.03, -0.02, 0.02, -0.01, 0.01, 0.0, 0.0)], True, "material, not significant"),
    # a significant and material rise: +0.3 % with small SE
    (2.0, [0.006 + 1e-5 * (j % 3) for j in range(8)], False, "significant and material"),
    # a large rise is a veto however noisy (> 1 % of the loss)
    (2.0, [0.03 + x for x in (-0.2, 0.2, -0.1, 0.1, 0.0, 0.0, 0.05, -0.05)], False, "above the hard bound"),
    # one chunk (no noise estimate): materiality alone
    (2.5, [0.0017], True, "one chunk, immaterial (OC fast_prior)"),
    (3.09, [0.0037], False, "one chunk, material (OC world_model, +1.2e-3)"),
])
def test_the_calibrated_rule(lab_factory, loss, changes, accepted, why):
    L = _learner(lab_factory, slow_guard_rule="calibrated")
    v = L._provider_verdict("p", *_cells(loss, changes))
    assert v["accepted"] is accepted, (why, v)
    assert v["rule"] == "calibrated"


def test_the_calibrated_rule_keeps_the_drift_bound(lab_factory):
    L = _learner(lab_factory, slow_guard_rule="calibrated")
    L.slow_guard_state["drift_by_provider"] = {"p": 0.0399}
    v = L._provider_verdict("p", *_cells(2.0, [0.0015] * 8))     # 7.5e-4 relative: immaterial, but over the drift bound
    assert not v["accepted"] and any("summed change" in r for r in v["reasons"])


def test_an_unknown_rule_is_refused(lab_factory):
    L = _learner(lab_factory, slow_guard_rule="lenient")
    with pytest.raises(ValueError):
        L._provider_verdict("p", *_cells(1.0, [0.0, 0.0]))
