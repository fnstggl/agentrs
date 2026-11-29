"""CB: rule ``backbone_prior`` — the pretrained backbone's preference is the prior policy; CAM's learned score is a
residual whose weight only verified evidence earns (operator redirection 2026-11-28b, section 2)."""
from __future__ import annotations

import math

import pytest
import torch

from cam_live.predict.policy import (LAMBDA_MAX, PriorResidualCalibration, prior_residual_probs, _std_over)


def _mask(n):
    return torch.ones(1, n, dtype=torch.bool)


def test_weight_zero_gives_exactly_the_backbone_preference_whatever_cam_says():
    g = torch.Generator().manual_seed(0)
    prior = torch.tensor([[-1.0, -3.0, -0.5, -7.0, -2.0]], dtype=torch.float64)
    cam = torch.randn(64, 1, 5, generator=g, dtype=torch.float64) * 10.0          # wild, untrained scores
    p, info = prior_residual_probs(prior, cam, _mask(5), 0.0)
    ref = torch.softmax(prior, -1)
    assert torch.allclose(p, ref, atol=1e-12)
    assert torch.allclose(info["prior_only"], ref, atol=1e-12)


def test_infeasible_candidates_get_no_mass_and_rows_sum_to_one():
    prior = torch.tensor([[-1.0, -2.0, -0.1]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False]])
    cam = torch.randn(8, 1, 3, dtype=torch.float64)
    p, _ = prior_residual_probs(prior, cam, mask, 2.0)
    assert float(p[0, 2]) == 0.0 and abs(float(p.sum()) - 1.0) < 1e-12


def test_a_positive_weight_moves_mass_toward_what_cam_prefers_in_units_of_the_prior_spread():
    prior = torch.tensor([[0.0, -1.0, -2.0]], dtype=torch.float64)
    cam = torch.tensor([[[-1.0, 0.0, 1.0]]], dtype=torch.float64)               # CAM prefers candidate 2
    p0, _ = prior_residual_probs(prior, cam, _mask(3), 0.0)
    p1, info = prior_residual_probs(prior, cam, _mask(3), 1.0)
    assert float(p1[0, 2]) > float(p0[0, 2]) and float(p1[0, 0]) < float(p0[0, 0])
    zc, _ = _std_over(cam, _mask(3))
    sd = info["prior_spread"]
    ref = torch.softmax(prior + sd * zc[0], -1)                                    # hand computation
    assert torch.allclose(p1, ref, atol=1e-12)


def test_calibration_without_verified_evidence_gives_cam_no_weight():
    cal = PriorResidualCalibration()
    w = cal.residual_weight()
    assert w["weight"] == 0.0 and w["n"] == 0 and w["beta_bb"] == 1.0 and w["beta_cam"] == 0.0


def _feed(cal, rng, n, beta_bb, beta_cam, noise=0.3):
    for i in range(n):
        z, c = rng.gauss(0, 1), rng.gauss(0, 1)
        cal.observe(f"d{i}", z, c, beta_bb * z + beta_cam * c + rng.gauss(0, noise))


def test_weight_grows_only_when_cams_score_predicts_verified_progress_beyond_the_backbone():
    import random
    rng = random.Random(0)
    useless = PriorResidualCalibration()
    _feed(useless, rng, 200, 1.0, 0.0)                     # CAM's score carries nothing beyond the prior
    assert useless.residual_weight()["weight"] < 0.05
    useful = PriorResidualCalibration()
    _feed(useful, rng, 200, 1.0, 1.0)                      # it predicts as much as the prior does
    w = useful.residual_weight()
    assert w["beta_cam_lcb"] > 0 and 0.3 < w["weight"] <= LAMBDA_MAX
    takeover = PriorResidualCalibration()
    _feed(takeover, rng, 200, 0.0, 1.0)                    # only CAM predicts progress
    assert takeover.residual_weight()["weight"] > w["weight"]


def test_few_observations_keep_the_lower_confidence_bound_at_zero():
    import random
    rng = random.Random(1)
    cal = PriorResidualCalibration()
    _feed(cal, rng, 4, 1.0, 1.0, noise=1.0)
    assert cal.residual_weight()["weight"] == 0.0


def test_calibration_state_round_trips():
    import random
    cal = PriorResidualCalibration(kappa=1.5)
    _feed(cal, random.Random(2), 30, 1.0, 0.5)
    other = PriorResidualCalibration()
    other.load_state_dict(cal.state_dict())
    assert other.kappa == 1.5 and other.residual_weight() == cal.residual_weight()


def test_features_read_the_recorded_decision_time_numbers():
    class D:
        diagnostics = {"selection": {"prior_residual": {"z_bb_chosen": 1.25, "z_cam_chosen": -9.0}}}
    assert PriorResidualCalibration.features(D()) == (1.25, -4.0)                  # winsorised like the others
    class E:
        diagnostics = {"selection": {"rule": "thompson_policy"}}
    assert PriorResidualCalibration.features(E()) is None


def test_action_prior_scores_equal_the_backbones_own_log_likelihoods_on_the_tiny_model():
    from cam_live.config import CamLiveConfig
    from cam_live.contracts import ActionSpec
    from cam_live.nn.model import build_model
    from cam_live.predict.candidates import action_prior_scores, prior_pieces
    cfg = CamLiveConfig.debug(seed=0)
    cfg.backbone.tiny_vocab = 4096
    model = build_model(cfg)
    acts = [ActionSpec(action_id="a1", operation="sandbox.write_file", arguments={"path": "x.py", "content": "y=1"}),
            ActionSpec(action_id="a2", operation="wait", arguments={"seconds": 5})]
    prompt = "Write candidate actions.\nCandidate actions (JSON Lines):\n"
    sc = action_prior_scores(model, prompt, acts)
    for a, s in zip(acts, sc):
        prefix, head, tail = prior_pieces(a)
        assert prefix == '{"operation": "' and head.endswith('"arguments":') and tail.startswith(" {")
        with torch.no_grad():
            lp = model.generation_logprob([prompt] * 3, [prefix, prefix + head, prefix + head + tail]).double()
        assert abs(s["prefix_lp"] - float(lp[0])) < 1e-4
        assert abs(s["head_lp"] - float(lp[1] - lp[0])) < 1e-4
        assert abs(s["tail_lp"] - float(lp[2] - lp[1])) < 1e-4
        assert abs(s["prior"] - (s["head_lp"] + s["tail_lp"] / max(1, s["n_tail"]))) < 1e-9


def test_a_sequence_is_scored_by_its_first_operation_not_by_the_format_choice():
    from cam_live.contracts import ActionSpec
    from cam_live.predict.candidates import prior_pieces
    prog = ActionSpec(action_id="p", operation="program", steps=[
        ActionSpec(action_id="s1", operation="sandbox.write_file", arguments={"path": "a.py"}),
        ActionSpec(action_id="s2", operation="sandbox.run", arguments={"argv": ["python", "a.py"]})])
    one = ActionSpec(action_id="o", operation="sandbox.write_file", arguments={"path": "a.py"})
    pp, hp, tp = prior_pieces(prog)
    po, ho, to = prior_pieces(one)
    assert pp == '{"steps": [{"operation": "' and po == '{"operation": "'
    assert hp == ho == 'sandbox.write_file", "arguments":'                 # the same choice of what to do first
    assert tp.startswith(' {"path": "a.py"}}, {"operation": "sandbox.run"') and to == ' {"path": "a.py"}'


@pytest.mark.gpu
def test_cached_scores_equal_full_forward_log_likelihoods_on_the_real_backbone(gpu_heavy):
    """The prefix-cached path (one prompt forward, one short forward per candidate) gives the same numbers as the
    backbone's full-forward ``generation_logprob`` of head and head + tail (bf16 tolerance). Measured on Qwen3-4B:
    pinned to its configuration (configs/qwen3_4b.yaml; the default is Ornith since 2026-11-29d, whose hybrid
    prefix cache tests/nn/test_bb_qwen35.py checks)."""
    import os
    from cam_live.config import PROJECT_ROOT, CamLiveConfig
    from cam_live.contracts import ActionSpec
    from cam_live.nn.model import build_model
    from cam_live.predict.candidates import action_prior_scores, prior_pieces
    cfg = CamLiveConfig.load(os.path.join(PROJECT_ROOT, "configs", "qwen3_4b.yaml"))
    cfg.device = "cuda"
    model = build_model(cfg)
    bb = model.backbone
    prompt = bb.chat_prompt("List one next action as JSON with keys operation and arguments.", thinking=False)
    acts = [ActionSpec(action_id="a1", operation="browser.navigate", arguments={"url": "http://127.0.0.1:18472/"}),
            ActionSpec(action_id="a2", operation="internal.note", arguments={"text": "first observation: blank"}),
            ActionSpec(action_id="a3", operation="wait", arguments={"seconds": 60})]
    sc = action_prior_scores(model, prompt, acts)
    dh, dt = [], []
    for a, s in zip(acts, sc):
        prefix, head, tail = prior_pieces(a)
        with torch.no_grad():
            lp = model.generation_logprob([prompt] * 3, [prefix, prefix + head, prefix + head + tail]).double().cpu()
        dh.append(s["head_lp"] - float(lp[1] - lp[0]))
        dt.append(s["prefix_lp"] + s["head_lp"] + s["tail_lp"] - float(lp[2]))
    # bf16: the split (cached prompt + continuation) and the single forward differ by up to ~1 nat per sequence on a
    # 6 k-token prompt (measured: docs/evidence/CB/prior_check.json), almost the same for every candidate; what the
    # rule uses are differences between candidates
    assert max(dh) - min(dh) < 1.0 and max(dt) - min(dt) < 1.5, (dh, dt)
    assert max(abs(x) for x in dh) < 2.0, dh


def test_content_stand_in_links_pages_and_searches_without_objective_content():
    from cam_live.eval.competence import DOC_PAGES, doc_web_page
    st, html, links = doc_web_page("/", {})
    assert st == 200 and len(links) == len(DOC_PAGES)
    st, html, links = doc_web_page("/doc/sorting", {})
    assert st == 200 and links and all(l.startswith("/doc/") for l in links)
    st, html, hits = doc_web_page("/search", {"q": ["prime"]})
    assert st == 200 and "/doc/primes" in hits
    assert doc_web_page("/nowhere", {})[0] == 404
    text = " ".join(t + " " + x for t, x, _ in DOC_PAGES.values()).lower()
    for w in ("discord", "communit", "member", "growth", "audience", "marketing", "invite", "promot", "followers"):
        assert w not in text
