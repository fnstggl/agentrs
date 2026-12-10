"""Team K critic of Team A: recompute load-bearing numbers from Team A's raw run JSONs and logs (read-only).
Run: taskset -c 103 /workspace/venvs/clr/bin/python -I K/A/audit_a.py   (from dni/teams)"""
import ast, json, math, re
import numpy as np

R = "A/runs/"


def parse_log(fn, tag):
    out, on = [], False
    for line in open(fn):
        if line.startswith("==="):
            on = f"--tag {tag} " in line + " "
            continue
        if on and line.startswith("t="):
            m = re.match(r"t=(\d+) (\(.*?\)) acq=([\d.]+) grown=(\w+) .*?gate_open=([\d.]+)", line)
            tr = ast.literal_eval(m.group(2))
            out.append({"t": int(m.group(1)), "kind": tr[0], "ang": tr[1], "acq": float(m.group(3)),
                        "grown": m.group(4) == "True", "gopen": float(m.group(5))})
    return out


def forg(A):
    T = len(A); fin = A[-1]
    return np.array([np.nanmax(A[t:T - 1, t]) - fin[t] if t < T - 1 else np.nan for t in range(T)])


print("## 1. mix-50 CRG-D v2 (df01f60ee9a3) by kind")
r = json.load(open(R + "mnist_mix_T50_s0_crgd_v2.json")); A = np.array(r["A"]); f = forg(A)
fresh = np.array(json.load(open(R + "mnist_mix_T50_s0_fresh_diag.json"))["fresh"])
ev = parse_log("A/logs/mix50_crgd_v2v3.log", "v2")
kinds = np.array([e["kind"] for e in ev])
for k in ("perm", "rot"):
    i = kinds == k
    print(f"  {k}: n={i.sum()} final={A[-1, i].mean():.4f} acq={np.diag(A)[i].mean():.4f} fresh={fresh[i].mean():.4f} "
          f"forg={np.nanmean(f[i]):.4f} grown={sum(e['grown'] for e, b in zip(ev, i) if b)} "
          f"gate_open_fit={np.mean([e['gopen'] for e, b in zip(ev, i) if b]):.3f}")
print(f"  all: final={A[-1].mean():.4f} forg={np.nanmean(f):.4f} worst={np.nanmax(f):.3f}")
# rotations: angular distance to the nearest EARLIER rotation vs acquisition
rot = [e for e in ev if e["kind"] == "rot"]
seen, rows = [], []
for e in rot:
    if seen:
        d = min(min(abs(e["ang"] - a) % 360, 360 - abs(e["ang"] - a) % 360) for a in seen)
        rows.append((d, e["acq"], e["gopen"], fresh[e["t"]]))
    seen.append(e["ang"])
rows = np.array(rows)
for lo, hi in ((0, 10), (10, 30), (30, 180)):
    s = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if s.any():
        print(f"  rot tasks with nearest earlier rotation in [{lo},{hi}) deg: n={s.sum()} acq={rows[s, 1].mean():.3f} "
              f"gate_open={rows[s, 2].mean():.3f} fresh={rows[s, 3].mean():.3f}")
print(f"  corr(nearest-angle gap, acq) = {np.corrcoef(rows[:, 0], rows[:, 1])[0, 1]:.2f}")

print("\n## 2. effective conformal level of the 'summable' schedule (alpha=0.01, 50 held-out old pts per old task)")
alpha, eff, nominal = 0.01, [], []
for T in (50, 100):
    hit_max = True
    tot_eff = tot_nom = 0.0
    for k in range(1, T):          # k-th discriminator, born at task k, k old tasks, m = 50k calibration points
        m = 50 * k
        a_k = alpha * 6 / (math.pi ** 2 * k ** 2)
        r_ = math.ceil((m + 1) * (1 - a_k))
        hit_max &= r_ > m          # conformal_upper falls back to max + 1e-6
        tot_eff += k / (m + 1)     # E[P(score > max of m exchangeable)] = 1/(m+1); k old tasks share it
        tot_nom += k * a_k
    J = T - 1
    print(f"  T={T}: tau = max(+1e-6) at EVERY birth: {hit_max}; implied avg-forgetting bound "
          f"(1/J) sum_k k/(m_k+1) = {tot_eff / J:.4f}  vs  nominal (1/J) sum_k k*alpha_k = {tot_nom / J:.5f}")
# v1 constant alpha: which births use the max
mx = [k for k in range(1, 50) if math.ceil((50 * k + 1) * 0.99) > 50 * k or math.ceil((50 * k + 1) * 0.99) == 50 * k]
print(f"  v1 (const 0.01): births whose threshold is the max of held-out scores: k = {mx}")

print("\n## 3. perm-100 (equal ACTIVE params): CRG-D v2 vs dense+replay; seed 1")
for fn, name in (("mnist_perm_T100_s0_crgd_v2.json", "CRG-D v2 s0"), ("mnist_perm_T100_s1_crgd_v2.json", "CRG-D v2 s1"),
                 ("mnist_perm_T100_s0_er_large_act.json", "dense w1000 s0"),
                 ("mnist_perm_T100_s0_er_large_act1450.json", "dense w1450 s0"),
                 ("mnist_perm_T100_s1_er_large_act.json", "dense w1000 s1"), ("mnist_perm_T100_s0_er_v1.json", "er 90k s0")):
    r = json.load(open(R + fn)); A = np.array(r["A"]); f = forg(A); ar = r["architecture"]
    print(f"  {name:16s} final={A[-1].mean():.4f} acq={np.diag(A).mean():.4f} forg={np.nanmean(f):.4f}/{np.nanmax(f):.3f} "
          f"tot={ar.get('total_params', 0) / 1e6:.2f}M act={(ar.get('active_params') or 0) / 1e6:.2f}M "
          f"epochs={r['config']['epochs']} rows={[i for i in range(len(A)) if np.isfinite(A[i, 0])]}")
r = json.load(open(R + "mnist_perm_T100_s0_crgd_v2.json"))
fr = np.array(json.load(open(R + "mnist_perm_T100_s0_fresh_diag.json"))["fresh"])
A = np.array(r["A"])
print(f"  fresh ORACLE s0 mean={fr.mean():.4f}; CRG final/fresh = {A[-1].mean() / fr.mean():.4f}; "
      f"per-task final - fresh: mean {np.mean(A[-1] - fr):+.4f}")
taus = [e["tau"] for e in r["extra"]["events"] if e["tau"] is not None]
print(f"  perm-100 tau (max old held-out logit): min {min(taus):.2f} max {max(taus):.2f}  -> gate fully open on "
      f"{np.mean([e['frac_fit_gate_open'] for e in r['extra']['events']]):.3f} of new-task fit inputs")
cov = r["extra"]["coverage_own_region"]
print(f"  protected fraction of old val inputs: mean {np.mean(cov[:-1]):.4f} min {np.min(cov[:-1]):.3f}; "
      f"1 - mean = {1 - np.mean(cov[:-1]):.4f} (vs avg forgetting 0.0021)")

print("\n## 4. integrity on v3 (claimed 0.0 in every run)")
r = json.load(open(R + "mnist_mix_T50_s0_crgd_v3.json"))
cov = np.array(r["extra"]["coverage_own_region"])
print(f"  v3 protected fraction: mean {cov.mean():.3f}, tasks with protected fraction < 0.5: {(cov < 0.5).sum()}, "
      f"== 0: {(cov == 0).sum()}")
