"""EU (D-EU-1): the binary fast layer with the world head's logit as an offset.

Before EU the binary fast posterior was fitted to the outcomes alone while the prediction added its shift to the
head's logit: with a head that already predicts the right probability the combination counts the base rate twice.
"""
import math

import torch

from cam_live.contracts import OutcomeKind
from cam_live.nn.fast import F64, FastBeliefState, FastPrior, glm_update, nll_glm, online_nll, predict_glm

K = OutcomeKind


def _unit(n=8, i=-1):
    phi = torch.zeros(n, dtype=F64)
    phi[i] = 1.0
    return phi


def test_zero_offset_is_the_plain_update():
    mu, cov = torch.randn(6, dtype=F64) * 0.3, torch.eye(6, dtype=F64) * 0.7
    phi = torch.randn(6, dtype=F64)
    for y in (0.0, 1.0):
        a = glm_update(mu, cov, phi, y, K.BINARY)
        b = glm_update(mu, cov, phi, y, K.BINARY, offset=0.0)
        assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[1], b[1], atol=1e-12)
        assert torch.allclose(a[2]["surprise"], b[2]["surprise"], atol=1e-12)


def test_offset_equals_a_shifted_prior_mean():
    """eta = o + phi^T w with prior N(mu, S) is the plain update with the prior mean moved by o along S phi / s."""
    torch.manual_seed(0)
    mu, cov = torch.randn(5, dtype=F64) * 0.2, torch.eye(5, dtype=F64) * 0.5 + 0.1
    phi = torch.randn(5, dtype=F64)
    o = 1.3
    s = float(phi @ cov @ phi)
    mu_shift = mu + cov @ phi * (o / s)                    # phi^T mu_shift = phi^T mu + o
    for y in (0.0, 1.0):
        a_mu, a_cov, a_info = glm_update(mu, cov, phi, y, K.BINARY, offset=o)
        b_mu, b_cov, b_info = glm_update(mu_shift, cov, phi, y, K.BINARY)
        assert torch.allclose(a_mu, b_mu - cov @ phi * (o / s), atol=1e-10)
        assert torch.allclose(a_cov, b_cov, atol=1e-10)
        assert abs(float(a_info["surprise"]) - float(b_info["surprise"])) < 1e-10
        n_off = float(nll_glm(mu, cov, phi, y, K.BINARY, offset=o))
        assert abs(n_off - float(nll_glm(mu_shift, cov, phi, y, K.BINARY))) < 1e-9


def test_predictive_probability_includes_the_offset():
    mu, cov, phi = torch.zeros(4, dtype=F64), torch.eye(4, dtype=F64) * 1e-12, _unit(4)
    p, _, _ = predict_glm(mu, cov, phi, K.BINARY, offset=2.0)
    assert abs(float(p) - 1 / (1 + math.exp(-2.0))) < 1e-6


def test_online_nll_offset_gradient_matches_finite_differences():
    torch.manual_seed(1)
    T, Fd = 5, 4
    prior = {"mu": torch.zeros(Fd, dtype=F64), "cov": torch.eye(Fd, dtype=F64)}
    phi = torch.randn(T, Fd, dtype=F64, requires_grad=True)
    off = torch.randn(T, dtype=F64, requires_grad=True)
    y = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0], dtype=F64)

    def f(ph, of):
        return online_nll(prior, ph, y, K.BINARY, offset=of).sum()
    assert torch.autograd.gradcheck(f, (phi, off), eps=1e-6, atol=1e-5)


def test_fast_state_rejects_an_offset_for_real_outcomes():
    fs = FastBeliefState(FastPrior(8))
    try:
        fs.update(_unit(), 0.3, K.REAL, offset=1.0)
    except ValueError:
        return
    raise AssertionError("an offset for a real outcome must raise")


def test_without_offset_the_base_rate_is_counted_twice():
    """Head logit = logit(0.8), outcomes ~ Bernoulli(0.8), the combination of Predictor._means: head + fast shift.
    Without the offset the combined probability drifts to ~sigmoid(2 logit 0.8) = 0.94; with it, it stays at 0.8."""
    g = torch.Generator().manual_seed(0)
    head = math.log(0.8 / 0.2)
    phi = _unit(16)
    res = {}
    for mode in ("plain", "offset"):
        fs = FastBeliefState(FastPrior(16), forgetting=1.0)
        ref = fs.clone()
        ref.reset()
        ys = (torch.rand(300, generator=g) < 0.8).double()
        for y in ys:
            fs.update(phi, float(y), K.BINARY, offset=head if mode == "offset" else None)
        lin = float(fs.linear(phi, K.BINARY)[0])
        shift = lin - float(ref.linear(phi, K.BINARY)[0]) if mode == "plain" else lin
        res[mode] = 1 / (1 + math.exp(-(head + shift)))
    assert res["plain"] > 0.9, res
    assert abs(res["offset"] - 0.8) < 0.05, res


def test_the_configured_default_fits_the_binary_fast_layer_with_the_head_offset():
    """D-EU-1 is the configured default (configs/cam_live.yaml section predict); the code default stays False."""
    from cam_live.config import CamLiveConfig
    from cam_live.predict.heads import PredictConfig
    assert PredictConfig.from_cfg(CamLiveConfig.load()).fast_binary_offset is True
    assert PredictConfig().fast_binary_offset is False


def test_belief_centering_is_off_by_default_and_centres_when_on():
    """EU 3A: representation.center_belief subtracts a running mean of the beliefs before the trunk."""
    from cam_live.nn.decision import DecisionTrunk
    torch.manual_seed(0)
    tr = DecisionTrunk(16, 16)
    b = torch.randn(8, 16) * 0.05 + 3.0                      # collapsed beliefs: one shared direction + small spread
    e_a, e_g = torch.randn(8, 3, 16), torch.randn(8, 16)
    z0 = tr(b, e_a, e_g)
    assert int(tr.b_mean_n) == 0                              # off: nothing tracked, the computation unchanged
    tr.center_belief = True
    tr.train()
    tr(b, e_a, e_g)
    assert torch.allclose(tr.b_mean, b.mean(0), atol=1e-6) and int(tr.b_mean_n) == 1
    tr.eval()
    z1 = tr(b, e_a, e_g)
    # centred, the situation spreads with the beliefs' deviations: z differs much more across the batch
    spread = lambda z: float((z - z.mean(0, keepdim=True)).norm() / z.norm())          # noqa: E731
    assert spread(z1) > spread(z0)
