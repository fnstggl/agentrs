"""EU (amendment 2026-11-29c §1): multi-horizon, action-conditioned content prediction (predict.horizon).
Level (a): targets / horizons / elapsed time from the objective's own record order, the anti-collapse terms and their
gradients (finite differences) and the provider on the real debug-scale path. The baselines (history-free, action-free,
shuffled history) are measured at full size on CAM's stores (docs/evidence/EU/scripts/eu_horizon.py)."""
import torch

from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, ExperienceItem,
                                ExperienceRecord, ItemKind, ResultStatus)
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.predict import horizon as H
from cam_live.predict.content import content_target_for, returned_items


def _chain(n=8, ops=None, rng=None, t0=1.0e9, gap=30.0):
    """n executed decisions of one objective; decision i's action returns one item; ops[i] picks what it returns."""
    st = MemoryStore()
    recs = []
    window = [ExperienceItem(kind=ItemKind.GOAL, text="find out what the tools return", ts=t0, ref="g")]
    st.put_item(window[0])
    for i in range(n):
        op = ops[i] if ops else "probe.read"
        act = ActionSpec(f"a{i}", op, arguments={"i": i % 3}, modality="api")
        ts = t0 + gap * (i + 1)
        said = "cold north wind and snow" if op.endswith("north") else "warm southern sun over the sea"
        ret = ExperienceItem(kind=ItemKind.OBSERVATION, text=f"{said} {rng.choice(['one', 'two', 'three']) if rng else i}",
                             ts=ts + 1, ref=f"o{i}")
        st.put_item(ret)
        ctx = [it.ref for it in window]
        dec = Decision(decision_id=f"d{i}", ts=ts, objective_id="o", chosen=act,
                       candidates=[CandidateEvaluation(action=act)], probabilities=[1.0])
        rec = ExperienceRecord(exp_id=f"e{i}", objective_id="o", decision=dec,
                               result=ActionResult(action_id=act.action_id, status=ResultStatus.OK),
                               context_item_refs=ctx, post_item_refs=ctx + [ret.ref], goal_text=window[0].text,
                               provenance="diagnostic", seq=i)
        st.append(rec)
        recs.append(rec)
        window = (window + [ret])[-12:] if len(window) < 12 else [window[0]] + (window[1:] + [ret])[-11:]
    return st, recs


def test_rows_targets_and_elapsed_time_follow_the_objectives_order():
    from cam_live.predict import labdata as L
    model, _ = L.build(0)
    st, recs = _chain(8)
    cfg = H.HorizonConfig(enabled=True, horizons=(1, 4))
    tl = H.Timeline()
    hr = H.horizon_rows(model, st, recs, cfg, tl)
    # k=1 exists for records 0..6 (record t+1 must exist), k=4 for 0..3
    pairs = sorted((int(i), cfg.horizons[int(k)]) for i, k in zip(hr["rec"], hr["k"]))
    assert pairs == sorted([(i, 1) for i in range(7)] + [(i, 4) for i in range(4)])
    def row(i, k):
        return next(j for j in range(hr["n"]) if int(hr["rec"][j]) == i and cfg.horizons[int(hr["k"][j])] == k)
    for k, sl in ((1, slice(2, 3)), (4, slice(2, 6))):
        want, _ = content_target_for(model)(model, [[it for x in recs[sl] for it in returned_items(st, x)]])
        assert torch.allclose(hr["y"][row(2, k)].cpu(), want[0].to(hr["y"].dtype))
    m = row(2, 4)
    assert abs(float(hr["dt"][m]) - 4 * 30.0) < 1e-6 and bool(hr["has_a"][m])
    assert not bool(hr["has_a"][row(2, 1)])                 # k = 1: no later actions


def test_anti_collapse_terms_and_gradients():
    torch.manual_seed(0)
    b = torch.randn(32, 6, dtype=torch.float64)
    l, m = H.anti_collapse(b, gamma=1.0)
    x = b - b.mean(0)
    std = torch.sqrt(x.var(0) + 1e-4)
    cov = x.T @ x / 31
    want = torch.relu(1.0 - std).mean() + (cov - torch.diag(torch.diag(cov))).pow(2).sum() / 6
    assert abs(float(l) - float(want)) < 1e-5
    collapsed, _ = H.anti_collapse(torch.ones(32, 6) + 1e-3 * torch.randn(32, 6), 1.0)
    assert float(collapsed) > 0.9                          # all dimensions far below the target spread
    bb = b.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: H.anti_collapse(t.double(), 1.0)[0].double(), (bb,), eps=1e-6, atol=1e-4)


def test_provider_on_the_debug_path_trains_head_and_core():
    from cam_live.learning_api import encode_decisions
    from cam_live.predict import labdata as L
    model, heads = L.build(0)
    st, recs = _chain(10)
    cfg = H.HorizonConfig(enabled=True, horizons=(1, 4), collapse_weight=0.1, hidden=32, n_members=2)
    lp = H.HorizonLoss(heads, cfg)
    batch = encode_decisions(model, st, recs[:8], grad=True)
    loss, m = lp.loss(model, batch, st)
    assert loss is not None and torch.isfinite(loss) and m["horizon_n"] > 0 and "collapse_var" in m
    loss.backward()
    head = model.head(H.HEAD_HORIZON)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in head.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.exp.core.parameters())


def test_belief_inputs_read_the_actions_through_the_low_rank_path():
    from cam_live.learning_api import encode_decisions
    from cam_live.predict import labdata as L
    model, heads = L.build(0)
    st, recs = _chain(10)
    cfg = H.HorizonConfig(enabled=True, horizons=(1, 4), inputs="belief", action_rank=4, hidden=32, n_members=2)
    lp = H.HorizonLoss(heads, cfg)
    batch = encode_decisions(model, st, recs[:8], grad=True)
    loss, m = lp.loss(model, batch, st)
    head = model.head(H.HEAD_HORIZON)
    with torch.no_grad():
        head.cond.weight.normal_(0, 0.1)          # leave the zero initialisation so the bottleneck gets a gradient
    loss, m = lp.loss(model, batch, st)
    loss.backward()
    assert head.a_low is not None and float(head.a_low.weight.grad.abs().sum()) > 0
    rows = H.horizon_nll(model, st, recs[:6], cfg)
    assert rows and all(torch.isfinite(torch.tensor(r["nll"])) for r in rows)
