"""2026-11-30 targeted integrations of LCL (essential checks only):

1. the meta-learned reward's inner update and meta-gradient act on the deployed LCL policy (Ornith's prior and LCL's
   utility fixed, the policy head as the learned-reward residual), and an update changes that policy;
2. imagined continuations (transition ensemble + LCL's own values) reveal preparation actions, and they, like the
   reward residual, reach the ordinary policy only with their own evidence;
3. persistent unexpected consequences reduce learned influence without touching weights, and it recovers.
"""
import dataclasses
import math
import random
from types import SimpleNamespace as NS

import torch

from cam_live.predict import lcl as L
from cam_live.reward import diagnose as dg
from cam_live.reward.integrity import params_hash


# ------------------------------------------------------------------------------------------------ 1. reward -> LCL
def _annotate_lcl(store, beta=1.0, seed=0):
    """Give every stored decision the fields rule lcl logs (its full-authority log-policy, the residual's scale and
    centring weights), as if it had been taken under rule lcl."""
    g = torch.Generator().manual_seed(seed)
    for r in list(store.all()):
        d = r.decision
        if d is None or not d.candidates:
            continue
        n = len(d.candidates)
        p = torch.rand(n, generator=g) + 0.05
        p = p / p.sum()
        sp = torch.rand(n, generator=g)
        w = p * sp
        w = w / w.sum()
        diag = dict(d.diagnostics or {})
        sel = dict(diag.get("selection") or {})
        sel["lcl"] = {"log_pi_l": [math.log(float(x)) for x in p], "res_scale": [beta * float(x) for x in sp],
                      "res_w": [float(x) for x in w]}
        diag["selection"] = sel
        r.decision = dataclasses.replace(d, diagnostics=diag)
        store.update(r)


def test_meta_gradient_and_inner_update_act_on_the_deployed_lcl_policy():
    ec = dg.ExperimentConfig(min_independent=3)
    auth = dg.LabMeasurementAuth()
    model, store, clock, ml = dg.make_stack(0, ec, mix=1.0, check_measurement=auth, estimator="pooled_first_order")
    ec.lab.update(horizon_s=10 * 86400.0, budget=300.0)
    dg.lab_lifetime(ml, store, clock, ec, seed=11, n_decisions=18, update_every=6, auth=auth)
    _annotate_lcl(store)
    ml.inner.lcl_policy = True
    for ev in ml.events:
        ev.ib = None                               # support batches are rebuilt with the logged LCL policies
    recs = [r for r in store.all() if r.decision is not None and r.decision.candidates]
    ib = ml.inner.build_batch(store, recs, policy_only=True)
    assert ib.offset is not None
    theta = ml.subset.snapshot()
    # the policy differentiated is exactly the deployed one: log_softmax(log pi_L + scale * (head - centre))
    raw = ml.subset.policy(ml.subset.trunk(ib.b, ib.e_a, ib.e_g) if ml.subset.trunk is not None else ib.z,
                           ib.a_mask, ib.b).raw_logits
    centre = (ib.off_w * raw).sum(-1, keepdim=True)
    want = torch.log_softmax((ib.offset + ib.off_scale * (raw - centre)).masked_fill(~ib.a_mask, float("-inf")), -1)
    got = ml.inner.logp(theta, ib)
    assert torch.allclose(got, want.gather(-1, ib.chosen.view(-1, 1)).squeeze(-1), atol=1e-5)
    bare = torch.log_softmax(raw.masked_fill(~ib.a_mask, float("-inf")), -1).gather(-1, ib.chosen.view(-1, 1))
    assert not torch.allclose(got, bare.squeeze(-1), atol=1e-3)
    # the meta-gradient reaches psi through the inner update of that policy, and only psi moves
    h_psi, h_theta = params_hash(ml.reward), params_hash(ml.subset.live())
    rec = ml.meta_update()
    assert rec.applied and rec.meta_grad_norm > 0, rec.skipped_reason
    assert params_hash(ml.reward) != h_psi and params_hash(ml.subset.live()) == h_theta
    # a reward-conditioned inner update changes the deployed LCL policy of the same decisions
    p0 = ml.inner.probs(ml.subset.snapshot(), ib).detach().clone()
    up = ml.policy_update(recs[-8:], steps=2, inner_lr=0.5)
    assert up is not None
    p1 = ml.inner.probs(ml.subset.snapshot(), ib).detach()
    assert float((p1 - p0).abs().max()) > 1e-4


# ------------------------------------------------------------------------------------------------ 2. imagination
def _earn(st, name):
    for _ in range(200):                                 # consistently positive betting increments
        if st.level(name) >= 1.0:
            return
        st.tests[name].update(0.9)
    assert st.level(name) >= 1.0

class _Trans:
    """Deterministic two-member transition: action 0 ('prepare') moves the belief to where action 1 succeeds."""
    n_members = 2

    def __call__(self, z, dt, b):
        nxt = b.clone()
        nxt[..., 0] = nxt[..., 0] + z[..., 1]           # z[..., 1] = 1 only for the preparation action
        return NS(member_mean=torch.stack([nxt, nxt + 0.01]))


class _Value(torch.nn.Module):
    """Q(b, a): high for action 1 once the belief is prepared (b[0] > 0.5), low otherwise."""
    def forward(self, z):
        q = 6.0 * z[..., 2] * (z[..., 0] - 0.5)          # z[..., 2] = 1 only for action 1
        return torch.stack([q - 3.0, q - 3.0], -1)


def test_imagined_lcl_values_reveal_a_preparation_action():
    d = 4
    e_a = torch.zeros(1, 3, d)
    e_a[0, 0, 1] = 1.0                                   # action 0: prepare
    e_a[0, 1, 2] = 1.0                                   # action 1: succeeds when prepared
    model = NS(decision_latent=lambda b, ea, eg: ea + b[:, None, :] * torch.tensor([1.0, 0, 0, 0]))
    heads = {"lcl_value": _Value()}
    b = torch.zeros(1, d)
    q_now = torch.sigmoid(heads["lcl_value"](model.decision_latent(b, e_a, None))).mean(-1)[0]
    v = L.imagined_values(model, heads, _Trans(), b, e_a, torch.zeros(1, d), 0.0, torch.arange(3),
                          torch.ones(3, dtype=torch.bool), torch.ones(3), depth=1, gamma=0.9).mean(-1)
    plan = L.imagined_values(model, heads, _Trans(), b, e_a, torch.zeros(1, d), 0.0, torch.arange(3),
                             torch.ones(3, dtype=torch.bool), torch.ones(3), depth=1, gamma=0.9)
    adv = L.plan_advantage(plan, q_now, torch.ones(3, dtype=torch.bool), 0.9)
    assert int(adv.argmax()) == 0 and float(adv[0]) > 0.3       # the preparation action gains
    assert abs(float(adv[1])) < 0.02 and abs(float(adv[2])) < 0.02   # no foreseen change: no planning term
    assert float(q_now[0]) < 0.2                                 # though its own direct value is low
    # an uninformative model (no change foreseen) adds nothing anywhere: it cannot invert LCL's ranking
    still = L.plan_advantage(0.9 * torch.stack([torch.cat([q_now[:i], q_now[i + 1:]]).max().expand(2)
                                                 for i in range(3)]), q_now, torch.ones(3, dtype=torch.bool), 0.9)
    assert float(still.abs().max()) < 1e-6


def test_components_reach_the_ordinary_policy_only_with_their_evidence():
    c = L.LCLConfig()
    st = L.LCLState(c, seed=0)
    pb = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    U = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    A = torch.tensor([0.0, 0.0, 0.3, 0.0], dtype=torch.float64)      # imagination favours candidate 2
    R = torch.tensor([0.0, 0.0, 0.0, 2.0], dtype=torch.float64)      # the reward residual favours candidate 3
    feas = torch.ones(4, dtype=torch.bool)
    pols = L.lcl_policies(pb, U, A, R, st, 0.3, feas)
    assert torch.allclose(pols["ordinary"], pb)                      # no evidence: no influence
    assert float(pols["plan"][2]) > float(pb[2]) and float(pols["reward"][3]) > float(pb[3])
    assert float(pols["probe"][2]) > float(pb[2])                    # probes execute the components (evidence)
    _earn(st, "plan")                                                # planning has earned full evidence
    pols = L.lcl_policies(pb, U, A, R, st, 0.3, feas)
    assert float(pols["ordinary"][2]) > float(pb[2]) + 0.05
    assert float(pols["ordinary"][3]) < float(pb[3]) + 1e-9          # the reward residual still has no authority
    # the components' tests are fed by the evidence of their own targets against the learned policy
    info = {"a": 2, "mu": pols["probe"].tolist(), "p_base": pb.tolist(), "pi_l": pols["learned"].tolist(),
            "pi_lp": pols["plan"].tolist(), "pi_lr": pols["reward"].tolist(), "mode": "probe"}
    st.pending["d1"] = info
    row = st.mature("d1", L.Step(exp_id="e", r_obj=1.0, achieved=[], new=True, has_verifiable=True, asked=[]))
    assert row["x_plan"] > 0 and row["x_reward"] < 0


# ------------------------------------------------------------------------------------------------ 3. adaptation
def test_persistent_surprise_reduces_learned_influence_and_it_recovers():
    c = L.LCLConfig()
    st = L.LCLState(c, seed=0)
    _earn(st, "ordinary")
    rng = random.Random(0)
    for _ in range(60):                                  # a familiar environment: predictions as good as usual
        st.note_surprise(0.3 + 0.05 * rng.random())
    assert st.reliab == 1.0 and abs(st.alpha() - c.alpha_max) < 1e-9
    changed = [st.note_surprise(2.5 + 0.1 * rng.random()) for _ in range(6)]   # the mechanics changed
    assert any(changed) and st.reliab == c.adapt_floor and st.alpha() <= c.alpha_max * c.adapt_floor + 1e-9
    assert st.counts["changes_detected"] >= 1
    for _ in range(60):                                  # predictions become reliable again (after relearning)
        st.note_surprise(0.2 + 0.05 * rng.random())
    assert st.reliab > 0.95
    d = st.state_dict()
    st2 = L.LCLState(c, seed=1)
    st2.load_state_dict(d)
    assert st2.reliab == st.reliab and st2.ad_n == st.ad_n and "plan" in st2.tests and "reward" in st2.tests


# ------------------------------------------------------------------------------------------------ live regression
def test_the_current_objective_is_always_sampled_and_matured():
    """A lifetime continued on the same objective id restores the task without ``begin_objective``."""
    from cam_live.lcl_agent import LCLController
    ctl = LCLController.__new__(LCLController)
    ctl.c, ctl.objectives = L.LCLConfig(), []
    ctl.a = NS(task=NS(objective_id="discord-100-live"), n_decisions=0, store=NS(trajectory=lambda oid: []))
    assert ctl._trajectories() == [] and ctl.objectives == ["discord-100-live"]


# ------------------------------------------------------------------------------------------------ repetition
def test_repeated_results_are_detected_and_recovery_explores_unused_operations():
    from cam_live.agent import CamLiveAgent, REDUNDANT_SHARE
    from cam_live.lcl_agent import LCLController
    ag = NS(_seen_shingles=set())
    res = lambda txt: NS(observations=[NS(text=txt)])                     # noqa: E731
    first = CamLiveAgent._information_novelty(ag, res("guild stats: members 2, channels 21, checked at 00:01:13 " * 3))
    again = CamLiveAgent._information_novelty(ag, res("guild stats: members 2, channels 21, checked at 00:07:42 " * 3))
    other = CamLiveAgent._information_novelty(ag, res("search results: ten pages about building communities " * 3))
    assert first == 1.0 and again < REDUNDANT_SHARE and other > 0.8      # a changed clock is not new information
    ctl = LCLController.__new__(LCLController)
    ctl.c = L.LCLConfig()
    ops = [{"operation": "internal.inspect", "status": "ok"}] * 4 + [{"operation": "discord.get_guild_stats", "status": "ok"}]
    ctl.a = NS(redundant_streak=1, internal_read_streak=0, objective_ops=ops)
    ev = lambda op, nov=None: NS(action=NS(operation=op), extras={} if nov is None else {"hcpc_novelty": nov})  # noqa
    evals = [ev("internal.inspect"), ev("discord.get_guild_stats"), ev("browser.navigate", 0.9), ev("sandbox.run", 0.1)]
    feas = torch.ones(4, dtype=torch.bool)
    pb = torch.tensor([0.9, 0.06, 0.02, 0.02], dtype=torch.float64)
    assert ctl._recovery(evals, feas, pb)[0] == 0.0                         # not stuck: no recovery
    ctl.a.redundant_streak = 5
    rate, w, info = ctl._recovery(evals, feas, pb)
    assert 0 < rate <= ctl.c.recovery_rate_max and info["candidates"] == 2
    assert float(w[0]) == 0.0 and float(w[1]) == 0.0 and abs(float(w.sum()) - 1.0) < 1e-9
    assert float(w[2]) > float(w[3])                                       # more expected new content, more weight
    ctl.a.redundant_streak, ctl.a.internal_read_streak = 0, 4               # reassessment: reading own records
    assert ctl._recovery(evals, feas, pb)[0] > 0
