"""G4-ops docs check B: numerical re-evaluation of MATH_NOTES.md §15 formulas against the real functions in C.
Run: cd <out dir> && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<C>/src python -s num_checks.py
Every check prints: name, code value, direct (document-formula) value, max abs diff, PASS/FAIL."""
import hashlib
import math
import sys
from types import SimpleNamespace

import torch
from torch import nn

import cam_live
print("cam_live imported from", cam_live.__file__)
assert "/scratchpad/G4/ops/cam_live/src/" in cam_live.__file__, "not the archived copy C"

from cam_live.predict.policy import (prior_residual_probs, apply_floor, PriorResidualCalibration, policy_weight,
                                     imagination_weight, DecisionMaker, imagined_preference)
from cam_live.predict.heads import PredictConfig
from cam_live.reward.validity import BettingTest, ConfidenceSequence, ProspectiveValidity, mix_grid, pair_scores
from cam_live.reward.selfgoals import TransferEstimator
from cam_live.credit.select import pooled_unit_score, UnitContrast, PER_DECISION, PER_UNIT_CONTRAST
from cam_live.credit.simple import student_t_ppf
from cam_live.credit.segments import CreditUnits
from cam_live.agent import CamLiveAgent
from cam_live.contracts import ActionSpec, ActionResult, Observation, Quantity, ResultStatus

torch.manual_seed(0)
F64 = torch.float64
fails = []


def report(name, code, direct, tol=1e-12):
    try:
        c = torch.as_tensor(code, dtype=F64)
        d = torch.as_tensor(direct, dtype=F64)
        diff = float((c - d).abs().max())
    except Exception:
        diff = 0.0 if code == direct else float("inf")
    ok = diff <= tol
    if not ok:
        fails.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: code={code!r} direct={direct!r} maxdiff={diff:.3e}")


def softmax_masked(x, mask):
    x = [v for v, m in zip(x, mask) if m]
    mx = max(x)
    e = [math.exp(v - mx) for v in x]
    s = sum(e)
    it = iter(e)
    return [next(it) / s if m else 0.0 for m in mask]


def pop_std(xs):
    mu = sum(xs) / len(xs)
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


# ============================================================== 1. prior_residual_probs (15.1)
print("\n== 1. rule backbone_prior: prior_residual_probs ==")
mask = [True, True, False, True, True]
l = [-2.3, -0.4, -9.0, -1.1, -5.0]
S = 32
cam = torch.randn(S, 1, 5, dtype=F64) * 2.0 + 0.3
amask = torch.tensor([mask])
for T in (1.0, 1.7):
    p0, info = prior_residual_probs(torch.tensor([l], dtype=F64), cam, amask, 0.0, T)
    direct = softmax_masked([v / T for v in l], mask)
    report(f"w=0, T={T}: p == softmax_A(l/T)", p0[0].tolist(), direct, 1e-15)
    pf = apply_floor(p0, amask, 0.02)
    nA = sum(mask)
    report(f"w=0, T={T}: floored p == 0.98 softmax + 0.02/|A|", pf[0].tolist(),
           [0.98 * d + 0.02 / nA if m else 0.0 for d, m in zip(direct, mask)], 1e-15)
# w > 0: direct implementation of p_i = (1/S) sum_s softmax_A((l + w sd_A(l) zc_s)/T)
w, T = 0.7, 1.3
p, info = prior_residual_probs(torch.tensor([l], dtype=F64), cam, amask, w, T)
lf = [v for v, m in zip(l, mask) if m]
_, sdl = pop_std(lf)
acc = [0.0] * 5
for s in range(S):
    cs = [float(cam[s, 0, i]) for i in range(5)]
    mu, sd = pop_std([c for c, m in zip(cs, mask) if m])
    sd = sd if sd > 1e-9 else 1.0
    zc = [(c - mu) / sd if m else 0.0 for c, m in zip(cs, mask)]
    sm = softmax_masked([(li + w * sdl * z) / T for li, z in zip(l, zc)], mask)
    acc = [a + x / S for a, x in zip(acc, sm)]
report("w=0.7, T=1.3: p == mean_s softmax((l + w sd(l) zc_s)/T)", p[0].tolist(), acc, 1e-14)
report("prior_spread == population sd_A(l)", info["prior_spread"], sdl, 1e-15)
# share_tv as doc: 1/2 ||p - softmax(l/T)||_1 before the floor (computed by the caller from info["prior_only"])
report("prior_only == softmax_A(l/T)", info["prior_only"][0].tolist(), softmax_masked([v / T for v in l], mask), 1e-15)

# ============================================================== 2. DecisionMaker.backbone_prior end to end (15.1)
print("\n== 2. DecisionMaker.probabilities(mode=backbone_prior), fake heads, prior calibration at its prior ==")


def make_dm(seed=0):
    heads = SimpleNamespace(cfg=PredictConfig(), policy=nn.Module(), transition=nn.Module())
    return DecisionMaker(None, PredictConfig(), heads=heads, seed=seed)


def ev(i, prior=None, nov=None, feasible=True):
    ex = {"q_goal": 0.1 * i - 0.2, "q_goal_epistemic_std": 0.3, "net_cost": 0.0, "policy_logit": 0.05 * i}
    for s in range(32):
        ex[f"ts_{s}"] = ex["q_goal"] + 0.3 * math.sin(7 * s + i)
    if prior is not None:
        ex["prior_logp"] = prior
    if nov is not None:
        ex["novelty_logp"] = nov
    return SimpleNamespace(feasible=feasible, extras=ex, p_success=None, uncertainty=0.3, value=0.05 * i, voi=0.0,
                           predictions=[], action=SimpleNamespace(operation=f"op{i}"))


priors = [-3.0, None, -0.5, -1.2]          # candidate 1 has no prior -> gets min over known feasible = -3.0
evs = [ev(i, pr) for i, pr in enumerate(priors)]
dm = make_dm()
rw = dm.prior_calibration.residual_weight()
print("   residual_weight at the prior:", rw)
report("residual_weight at prior: w", rw["weight"], 0.0)
report("residual_weight at prior: beta_cam_sd", rw["beta_cam_sd"], 0.25, 1e-15)
report("residual_weight at prior: LCB", rw["beta_cam_lcb"], -0.25, 1e-15)
pvec, sc = dm.probabilities(evs, "backbone_prior")
filled = [-3.0, -3.0, -0.5, -1.2]
direct = [0.98 * x + 0.02 / 4 for x in softmax_masked(filled, [True] * 4)]
report("backbone_prior at w=0 == floored softmax(prior, missing->min)", pvec.tolist(), direct, 1e-15)
mu, sd = pop_std(filled)
report("z_bb == (l - mean l)/sd l", sc["prior_z"][0][0].tolist(), [(x - mu) / sd for x in filled], 1e-14)
# fallback: no prior at all -> thompson_policy probabilities (same generator seed)
evs0 = [ev(i, None) for i in range(4)]
pa, sca = make_dm(5).probabilities(evs0, "backbone_prior")
pb, _ = make_dm(5).probabilities(evs0, "thompson_policy")
report("no prior in A: backbone_prior == thompson_policy", pa.tolist(), pb.tolist(), 0.0)
print("   fallback recorded:", sca["selection"]["prior_residual"])

# ============================================================== 3. PriorResidualCalibration.residual_weight (15.2)
print("\n== 3. PriorResidualCalibration: posterior and residual weight vs a direct Bayesian regression ==")


def direct_weight(obs, sd_bb=0.5, sd_cam=0.25, forget=0.99, nu=2.0, kappa=1.0):
    n = len(obs)
    wv = torch.tensor([forget ** (n - 1 - k) for k in range(n)], dtype=F64)
    y = torch.tensor([o[2] for o in obs], dtype=F64)
    s = float(torch.sqrt((wv * y ** 2).sum() / wv.sum()))
    X = torch.tensor([[1.0, max(-4, min(4, o[0])), max(-4, min(4, o[1]))] for o in obs], dtype=F64)
    m0 = torch.tensor([0.0, 1.0, 0.0], dtype=F64)
    P0 = torch.diag(torch.tensor([1.0, sd_bb ** -2, sd_cam ** -2], dtype=F64))
    nv = 1.0
    for _ in range(3):
        A = P0 + X.T @ torch.diag(wv) @ X / nv
        cov = torch.linalg.inv(A)
        mean = cov @ (P0 @ m0 + X.T @ (wv * (y / s)) / nv)
        r = y / s - X @ mean
        nv = max(1e-6, float((nu + (wv * r ** 2).sum()) / (nu + wv.sum())))
    lcb = float(mean[2]) - kappa * math.sqrt(float(cov[2, 2]))
    wgt = 0.0 if lcb <= 0 else min(10.0, lcb / max(float(mean[1]), 0.05))
    return wgt, lcb, mean.tolist()


g = torch.Generator().manual_seed(3)
for label, b_bb, b_cam, n in (("CAM predictive", 0.2, 1.0, 60), ("CAM not predictive", 1.0, 0.0, 60),
                              ("few obs", 0.5, 0.5, 6)):
    cal = PriorResidualCalibration()
    obs = []
    for k in range(n):
        zb, zc = float(torch.randn(1, generator=g)), float(torch.randn(1, generator=g))
        y = b_bb * zb + b_cam * zc + 0.3 * float(torch.randn(1, generator=g))
        obs.append((zb, zc, y))
        cal.observe(f"k{k}", zb, zc, y)
    got = cal.residual_weight()
    dw, dl, dm_ = direct_weight(obs)
    report(f"{label}: weight", got["weight"], dw, 1e-10)
    report(f"{label}: LCB", got["beta_cam_lcb"], dl, 1e-10)
cal = PriorResidualCalibration()
cal.observe("a", 1.0, 1.0, 0.0)
cal.observe("b", -1.0, 2.0, 0.0)
report("2 observations, all y = 0: posterior = prior (w=0, LCB -0.25)", [cal.residual_weight()["weight"],
       cal.residual_weight()["beta_cam_lcb"]], [0.0, -0.25], 1e-15)
dec = SimpleNamespace(diagnostics={"selection": {"prior_residual": {"z_bb_chosen": 5.5, "z_cam_chosen": -7.0}}})
report("features winsorised at +-4", list(PriorResidualCalibration.features(dec)), [4.0, -4.0], 0.0)

# ============================================================== 4. novelty factor (15.3)
print("\n== 4. outcome novelty: CamLiveAgent._novelty_logp / _note_novelty on a fake agent ==")


class FakeAgent:
    _novelty_logp = CamLiveAgent._novelty_logp
    _novelty_prior = CamLiveAgent._novelty_prior
    _note_novelty = CamLiveAgent._note_novelty
    _novelty_p_op = CamLiveAgent._novelty_p_op
    _novelty_key = CamLiveAgent.__dict__["_novelty_key"]
    _op_key = CamLiveAgent.__dict__["_op_key"]
    result_signature = CamLiveAgent.__dict__["result_signature"]

    def __init__(self, k=2.0):
        self.novelty_hist, self.novelty_pool = {}, [0.0, 0.0]
        self.settings = SimpleNamespace(novelty_strength=k)


def act(op, args):
    return ActionSpec(action_id=f"a_{op}_{args}", operation=op, arguments={"v": args})


def res(text, ts="2026-11-29T10:00:00Z"):
    return ActionResult(action_id="x", status=ResultStatus.OK,
                        observations=[Observation(obs_id="o", ts=0.0, kind="tool_result", text=f"{text} at {ts}",
                                                  quantities=[Quantity(name="n", value=1.0)])])


fa = FakeAgent()
A, B, D, Cy = act("x", 1), act("x", 2), act("x", 3), act("y", 1)
report("fresh agent: nu = 0 (no history)", fa._novelty_logp(A), 0.0, 0.0)
fa._note_novelty(A, res("r1"))
report("one execution of op x: nu(new args of x) = log m = log 1/2", fa._novelty_logp(D), math.log(0.5), 1e-15)
fa._note_novelty(A, res("r1", ts="2026-11-29T11:22:33Z"))     # same result, only a volatile time differs
fa._note_novelty(A, res("r2"))
fa._note_novelty(B, res("r3"))
N, R = fa.novelty_pool
print("   pool [N, R] =", fa.novelty_pool, " H_op(x) =", fa.novelty_hist["op:x"])
k = 2.0
m = (1 + N) / (2 + R)
Hop = fa.novelty_hist["op:x"]
m_op = (k * m + len(set(Hop)) - 1) / (k + len(Hop) - 1)


def P_a(H):
    return (k * m_op + len(set(H)) - 1) / (k + len(H) - 1)


report("pool counts (N, R) after r1, r1(volatile ts), r2 on A", [N, R], [1.0, 2.0], 0.0)
report("nu(A) = log P_a, H_a=[r1,r1,r2]", fa._novelty_logp(A), math.log(P_a(fa.novelty_hist[CamLiveAgent._novelty_key(A)])), 1e-15)
report("nu(A) numeric value log 0.55", fa._novelty_logp(A), math.log(0.55), 1e-15)
report("nu(B) = log P_a with one execution (= log m_op = log 0.6)", fa._novelty_logp(B), math.log(0.6), 1e-15)
report("nu(D) new args of executed op = log m_op", fa._novelty_logp(D), math.log(m_op), 1e-15)
report("nu(C) op never executed in objective = 0", fa._novelty_logp(Cy), 0.0, 0.0)
report("_novelty_p_op(x) == m_op (evidence digest)", fa._novelty_p_op("x"), m_op, 1e-15)
# floor 1e-6: an action repeated many times with the same result under a pool that saw no novelty
fb = FakeAgent()
for _ in range(200):
    fb._note_novelty(A, res("same"))
H = fb.novelty_hist[CamLiveAgent._novelty_key(A)]
Nn, Rr = fb.novelty_pool
mm = (1 + Nn) / (2 + Rr)
mop = (k * mm + 0) / (k + len(H) - 1)
pa = (k * mop + 0) / (k + len(H) - 1)
report("200 identical repeats: nu = log max(1e-6, P_a)", fb._novelty_logp(A), math.log(max(1e-6, pa)), 1e-12)
print(f"   (200 repeats: m={mm:.3e}, m_op={mop:.3e}, P_a={pa:.3e}, nu={fb._novelty_logp(A):.3f})")

# ============================================================== 5. betting test (15.5)
print("\n== 5. BettingTest (aGRAPA) vs the document's formula ==")
xs = [1, 0, 1, -1, 1, 1, 0, 1, 1, -1, 1, 1, 1, 0, 1, 1, 1, 1, -1, 1] * 3
bt = BettingTest(0.025)
Ssum, SS, logw, t = 0.0, 0.0, 0.0, 0
first_rej_code = first_rej_direct = None
lams = []
for i, x in enumerate(xs, 1):
    # document: lambda_t = clip(mu_t/(v_t + mu_t^2), 0, 0.75), mu_t = S_{t-1}/t, v_t = (1/4 + SS_{t-1})/t
    mu = Ssum / i
    v = (0.25 + SS) / i
    lam = max(0.0, min(0.75, mu / (v + mu * mu)))
    lams.append(lam)
    logw += math.log1p(lam * x)
    Ssum += x
    SS += (x - Ssum / (i + 1)) ** 2        # SS: squared deviations from the shrunk running mean (code's definition)
    bt.update(x)
    if first_rej_code is None and bt.rejected:
        first_rej_code = i
    if first_rej_direct is None and logw >= math.log(1 / 0.025):
        first_rej_direct = i
report("log W_60 (code) vs direct", bt.log_w, logw, 1e-12)
report("first t with W >= 40 (alpha 0.025)", first_rej_code, first_rej_direct, 0)
# alternative reading of SS (sum of x^2, the class docstring's 'mean square'): how much does it differ?
Ssum2, SS2, logw2 = 0.0, 0.0, 0.0
for i, x in enumerate(xs, 1):
    mu = Ssum2 / i
    v = (0.25 + SS2) / i
    lam = max(0.0, min(0.75, mu / (v + mu * mu)))
    logw2 += math.log1p(lam * x)
    Ssum2 += x
    SS2 += x * x
print(f"   [info] SS read as sum x^2 instead: log W_60 = {logw2:.6f} vs code {bt.log_w:.6f} (doc leaves SS undefined)")
pv = ProspectiveValidity(step=0.25, alpha=0.05, n_placebo=20)
report("mix grid (step 0.25)", pv.grid, [1.0, 0.75, 0.5, 0.25, 0.0], 0.0)
report("up[k] threshold 1/alpha = 40", [1 / t_.alpha for t_ in pv.up], [40.0] * 5, 1e-9)
report("down[k] threshold 1/alpha = 160", [1 / t_.alpha for t_ in pv.down], [160.0] * 5, 1e-9)
report("placebo tests: 40 at 1/alpha = 40", [len(pv.pl_up) + len(pv.pl_upn)] + sorted({1 / t_.alpha for t_ in pv.pl_up + pv.pl_upn}),
       [40, 40.0], 1e-9)
report("bet caps (betting 0.75, CS 0.5)", [pv.up[0].cap, pv.cs_up[0].lam_max], [0.75, 0.5], 0.0)
# pair_scores vs c_m = sign(m db/s_b + (1-m) dl/s_l) sign(dy)
c = pair_scores((0.3, 0.1), (-0.2, 0.5), (1.0, 0.0), pv.grid, 0.4, 0.5)
dy = 1
direct_c = []
for mm_ in pv.grid:
    val = mm_ * (0.2 / 0.4) + (1 - mm_) * (-0.7 / 0.5)
    direct_c.append((1 if val > 1e-12 else -1 if val < -1e-12 else 0) * dy)
report("pair_scores c_m", c, direct_c, 0)

# ============================================================== 6. ProspectiveValidity.decide scenarios (15.5)
print("\n== 6. ProspectiveValidity.decide on synthetic units ==")


def run_validity(r_l_fn, r_b_fn, r_p_fn, n_units=400, seed=11, n_placebo=20, mix=1.0):
    gg = torch.Generator().manual_seed(seed)
    v = ProspectiveValidity(step=0.25, alpha=0.05, n_placebo=n_placebo)
    for u in range(n_units):
        y = float(torch.randn(1, generator=gg))
        v.note(f"e{u}", segment=0, group=f"g{u}", r_bootstrap=r_b_fn(y, gg), r_learned=r_l_fn(y, gg),
               version="psi-step-0", r_placebo=[r_p_fn(y, gg, j) for j in range(n_placebo)])
        v.resolve(f"e{u}", y)
    return v, v.decide(mix)


rand = lambda y, gg, *a: float(torch.randn(1, generator=gg))
v1, d1 = run_validity(lambda y, gg: y + 0.1 * float(torch.randn(1, generator=gg)), rand, rand)
print("   R_psi tracks y, bootstrap and placebos random:", d1.action, d1.reason, "pairs", d1.n_pairs,
      "e_up", round(d1.wealth_up, 1))
report("good R_psi at mix 1 -> lower to 0.75", [d1.action, d1.mix_after], ["lower", 0.75], 0)
# frozen R_psi == placebo 0 -> x_0 identically 0 -> never lowered
store = {}
v2, d2 = run_validity(lambda y, gg: store.setdefault("v", y + 0.1 * float(torch.randn(1, generator=gg))), rand,
                      lambda y, gg, j: store.pop("v") if j == 0 else float(torch.randn(1, generator=gg)))
report("frozen R_psi (== placebo 0): placebo-0 test log W stays 0", v2.pl_up[0].log_w, 0.0, 0.0)
report("frozen R_psi: decision hold", [d2.action, d2.reason], ["hold", "R_psi_not_shown_to_agree_better_than_every_unlearned_reward"], 0)
# bootstrap tied at reward time, at mix 0.75 -> D-RW2 reason
v3, d3 = run_validity(lambda y, gg: y, lambda y, gg: 1.0, rand, mix=0.75)
report("bootstrap constant, mix 0.75 -> reason mixture_and_R_psi_rank_alike", [d3.action, d3.reason],
       ["hold", "mixture_and_R_psi_rank_alike_at_reward_time"], 0)
# bootstrap good, R_psi bad, at mix 0.5 -> raise to 0.75
v4, d4 = run_validity(lambda y, gg: -y, lambda y, gg: y, rand, mix=0.5)
report("bootstrap good / R_psi anti at mix 0.5 -> raise to 0.75", [d4.action, d4.mix_after], ["raise", 0.75], 0)
report("no pairs -> hold no_scored_pairs", [ProspectiveValidity(n_placebo=20).decide(1.0).reason], ["no_scored_pairs"], 0)

# ============================================================== 7. confidence sequence (15.5)
print("\n== 7. ConfidenceSequence vs the document's formula ==")
cs = ConfidenceSequence(0.05)
alpha = 0.05
sy = ssq = slam = slamy = spen = 0.0
gg = torch.Generator().manual_seed(5)
xs2 = [max(-1.0, min(1.0, float(torch.randn(1, generator=gg)) * 0.5 + 0.2)) for _ in range(80)]
for t, x in enumerate(xs2, 1):
    y = (x + 1) / 2
    mu_prev = (0.5 + sy) / t          # mu_hat_{t-1} = (1/2 + sum_{<t} y)/t
    var_prev = (0.25 + ssq) / t       # sigma^2_{t-1}
    lam = min(math.sqrt(2 * math.log(2 / alpha) / (var_prev * t * math.log(1 + t))), 0.5)
    v = 4 * (y - mu_prev) ** 2
    psi = (-math.log(1 - lam) - lam) / 4
    slam += lam; slamy += lam * y; spen += v * psi
    sy += y
    ssq += (y - (0.5 + sy) / (t + 1)) ** 2
    cs.update(x)
cen = slamy / slam
hw = (math.log(2 / alpha) + spen) / slam
lo, hi = max(0.0, cen - hw), min(1.0, cen + hw)
report("CS bounds on [-1,1] after 80 obs", list(cs.bounds()), [2 * lo - 1, 2 * hi - 1], 1e-12)
report("CS centre", cs.center, 2 * cen - 1, 1e-12)

# ============================================================== 8. imagination / policy weights (6.1, 15.6)
print("\n== 8. policy_weight / imagination_weight / imagined_preference ==")
coef = torch.tensor([[0.02, 0.3], [1.5, 0.3], [0.5, -0.2], [0.01, 2.0]], dtype=F64)
report("policy_weight = clip(bp+/max(bq,0.05),0,10)", policy_weight(coef).tolist(),
       [min(10, max(0, b) / max(a, 0.05)) for a, b in coef.tolist()], 1e-15)
report("imagination_weight = clip(bi+/max(bq,1),0,10)", imagination_weight(coef).tolist(),
       [min(10, max(0, b) / max(a, 1.0)) for a, b in coef.tolist()], 1e-15)
qm = torch.tensor([[0.1, 0.5, -0.2, 0.0]], dtype=F64)
cont = torch.randn(8, 1, 4, dtype=F64) * 3
msamp, mmean = imagined_preference(cont, qm, torch.tensor([[True, True, True, False]]))
_, sdq = pop_std([0.1, 0.5, -0.2])
p0 = [float(x) for x in cont[0, 0, :3]]
mu0 = sum(p0) / 3
report("imagined_preference particle 0 = clip((C - mean C)/sd(q), -4, 4)", msamp[0, 0, :3].tolist(),
       [max(-4, min(4, (c_ - mu0) / sdq)) for c_ in p0], 1e-14)

# ============================================================== 9. transfer estimator (15.15)
print("\n== 9. TransferEstimator.estimate vs T = (2*0.5 + sum w s)/(2 + sum w) ==")
te = TransferEstimator()
pts = [("op|m", [1, 0, 0], 0.1), ("op|n", [0.8, 0.6, 0], -0.4), ("other|m", [0, 1, 0], 0.05), ("zz|q", [0, 0, 1], 1e-5)]
for key, phi, gain in pts:
    te.observe(key, phi, gain)
qkey, qphi = "op|m", [0.6, 0.8, 0.0]
num, den = 1.0, 2.0
for key, phi, gain in pts[:3]:                    # |gain| < 1e-4 dropped
    nphi = [x / math.sqrt(sum(y * y for y in phi)) for x in phi]
    cos = sum(a * b for a, b in zip(qphi, nphi))
    wv = math.exp((cos - 1) / 0.1)
    if key == qkey:
        wv = max(wv, 1.0)
    elif key.split("|")[0] == qkey.split("|")[0]:
        wv = max(wv, 0.5)
    s_ = (1 + max(-1, min(1, gain / 0.25))) / 2
    num += wv * s_; den += wv
report("TransferEstimator mean", te.estimate(qkey, qphi)["mean"], num / den, 1e-14)
report("points kept (|gain| < 1e-4 dropped)", len(te.points), 3, 0)

# ============================================================== 10. pooled unit score (15.10)
print("\n== 10. pooled_unit_score vs the document's formula ==")
gg = torch.Generator().manual_seed(9)
units = []
for i in range(12):
    arm = "T" if i % 3 else "C"
    pt = 0.3 + 0.04 * i
    y = float(torch.randn(1, generator=gg))
    e = y + 0.1 * float(torch.randn(1, generator=gg))
    units.append(UnitContrast(experiment_id=f"x{i // 4}", exp_id=f"d{i}", unit=f"u{i}", treatment="T", control="C",
                              arm=arm, p_treatment=pt, y=y, values={"est": e}, kinds={"est": PER_DECISION}))
ps = pooled_unit_score(units, "est")
n = len(units)
r = [u.values["est"] - u.y for u in units]
wv = [1 / u.p_treatment if u.arm == "T" else -1 / (1 - u.p_treatment) for u in units]
d = [(ri - (sum(r) - ri) / (n - 1)) * wi for ri, wi in zip(r, wv)]
mb = sum(d) / n
se = math.sqrt(sum((x - mb) ** 2 for x in d) / (n - 1) / n)
ys = [u.y for u in units]
my = sum(ys) / n
ysd = math.sqrt(sum((y - my) ** 2 for y in ys) / (n - 1))
tq = student_t_ppf(0.95, n - 1)
lo_, hi_ = mb - tq * se, mb + tq * se
passes = n >= 8 and se > 0 and 0.5 * ysd > 0 and -0.5 * ysd < lo_ and hi_ < 0.5 * ysd
report("pooled bias / se / CI", [ps.bias, ps.se, ps.ci_low, ps.ci_high], [mb, se, lo_, hi_], 1e-12)
report("pooled passes", ps.passes, passes, 0)
report("t_{0.95, 11} (known 1.795885)", student_t_ppf(0.95, 11), 1.7958848187, 1e-6)

# ============================================================== 11. held-out segment split (15.10)
print("\n== 11. CreditUnits.held_out_segment vs floor(u + (k+1) f) > floor(u + k f) ==")
cu = CreditUnits(store=None)
got, want = [], []
for k_ in range(40):
    got.append(cu.held_out_segment("obj_abc", k_, 0.15, 0))
    u = int(hashlib.sha1(b"0|segment-split|obj_abc").hexdigest()[:8], 16) / 2 ** 32
    want.append(math.floor(u + (k_ + 1) * 0.15) > math.floor(u + k_ * 0.15))
report("held-out segments k = 0..39", got, want, 0)
print("   held out:", [k_ for k_, h in enumerate(got) if h], "(6 of 40 = 0.15)")

print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
