"""Checks for Prop. 1.4 (exact three-way split of output change for routed compositional models),
Prop. 1.5 (routing discontinuity, softmax-gate expansion changes old outputs although every old parameter
is frozen), Prop. 1.6 (optimizer state moves parameters with zero data gradient) and Prop. 1.7 (dead
ReLU units are absorbing under gradient descent)."""
import numpy as np
from common import check, info, finish, rng

R = rng(1)
d, h, K, k = 5, 8, 3, 2
X = R.normal(size=(200, d))


def make():
    return dict(W1=R.normal(size=(h, d)), b1=R.normal(size=h),
                heads=[R.normal(size=(k, h)) for _ in range(K)],
                G=R.normal(size=(K, h)))           # router reads the trunk representation


def trunk(p, x):
    return np.tanh(x @ p["W1"].T + p["b1"])


def gate(p, z):
    a = z @ p["G"].T
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def heads_out(p, z):  # (n,K,k)
    return np.stack([z @ H.T for H in p["heads"]], 1)


def f(p, x):
    z = trunk(p, x)
    return np.einsum("nk,nkj->nj", gate(p, z), heads_out(p, z))


p = make()
q = {key: (val + 0.3 * R.normal(size=val.shape) if not isinstance(val, list)
           else [v + 0.3 * R.normal(size=v.shape) for v in val]) for key, val in p.items()}
z, zq = trunk(p, X), trunk(q, X)
pi, piq = gate(p, z), gate(q, zq)
route = np.einsum("nk,nkj->nj", piq - pi, heads_out(q, zq))
head = np.einsum("nk,nkj->nj", pi, heads_out(q, z) - heads_out(p, z))
drift = np.einsum("nk,nkj->nj", pi, heads_out(q, zq) - heads_out(q, z))
total = f(q, X) - f(p, X)
err = np.abs(route + head + drift - total).max()
check("P1.4", "f'-f == routing + head-interference + representation-drift terms (exact identity)",
      float(err), "max abs err < 1e-12", err < 1e-12)
info(f"norms: total={np.linalg.norm(total):.3f} route={np.linalg.norm(route):.3f} "
     f"head={np.linalg.norm(head):.3f} drift={np.linalg.norm(drift):.3f}")

# --- Prop 1.5a: softmax gate expansion. Freeze ALL old params, add expert K+1 with arbitrary head.
p2 = dict(p); p2["heads"] = p["heads"] + [R.normal(size=(k, h))]
p2["G"] = np.vstack([p["G"], R.normal(size=(1, h))])
chg = np.abs(f(p2, X) - f(p, X)).max()
check("P1.5a", "adding a softmax-gated expert changes old outputs although every old parameter is frozen",
      float(chg), "> 1e-3 (counterexample)", chg > 1e-3)
# exact formula: f2 = (Z/(Z+e_new)) f + (e_new/(Z+e_new)) h_new
a = z @ p["G"].T; Z = np.exp(a).sum(1)
enew = np.exp(z @ p2["G"][-1]); hn = z @ p2["heads"][-1].T
pred = (Z / (Z + enew))[:, None] * f(p, X) + (enew / (Z + enew))[:, None] * hn
check("P1.5a'", "expansion formula f_new = Z/(Z+e) f_old + e/(Z+e) h_new", float(np.abs(pred - f(p2, X)).max()),
      "< 1e-12", np.abs(pred - f(p2, X)).max() < 1e-12)
# hard gate with a new key whose logit is provably below the old max on the old input set -> exact
p3 = dict(p2); p3["G"] = np.vstack([p["G"], np.zeros((1, h))])


def f_hard(pp, x, bias_new=None):
    zz = trunk(pp, x)
    a = zz @ pp["G"].T
    if bias_new is not None:
        a[:, -1] += bias_new
    sel = a.argmax(1)
    ho = heads_out(pp, zz)
    return ho[np.arange(len(x)), sel]


# margin: old logits are bounded below on the old set; choose bias so new logit < min old max-logit
base = f_hard(p, X)
old_max = (z @ p["G"].T).max(1).min()
same = np.array_equal(f_hard(p3, X, bias_new=old_max - 1.0), base)
check("P1.5b", "hard top-1 expansion with certified logit margin on old set: old outputs bitwise identical",
      same, "True", same)
flip = (~np.isclose(f_hard(p3, X, bias_new=1e3), base)).any(1).mean()
check("P1.5c", "hard top-1 expansion without margin: new expert captures old inputs", float(flip),
      "> 0 (fraction of old inputs whose selection changed)", flip > 0)
# routing discontinuity: infinitesimal change of a router weight changes output by O(1)
a = z @ p["G"].T
srt = np.sort(a, 1)
i = np.argmin(srt[:, -1] - srt[:, -2])  # input closest to a tie
gap = srt[i, -1] - srt[i, -2]
top, second = np.argsort(a[i])[-1], np.argsort(a[i])[-2]
pp = dict(p); G = p["G"].copy()
G[second] += (gap + 1e-9) * z[i] / (z[i] @ z[i])
pp["G"] = G
jump = np.abs(f_hard(pp, X[i:i + 1]) - f_hard(p, X[i:i + 1])).max()
dpar = np.linalg.norm(G - p["G"])
check("P1.5d", "hard routing: parameter change |dG| tiny, output jump O(1)", f"|dG|={dpar:.2e}, jump={jump:.3f}",
      "jump/|dG| > 10", jump / dpar > 10)

# --- Prop 1.6: optimizer state moves parameters with zero data gradient (linear model y = w.x)
w0 = R.normal(size=d); xs = R.normal(size=(50, d))
eta, lam, beta = 0.01, 0.1, 0.9
w = w0.copy()
for t in range(100):           # decoupled weight decay, zero gradient (task already fit / no data)
    w = w * (1 - eta * lam)
pred_ratio = (xs @ w) / (xs @ w0)
check("P1.6a", "zero gradient + decoupled weight decay: outputs scale by (1-eta*lam)^t",
      float(np.abs(pred_ratio - (1 - eta * lam) ** 100).max()), "< 1e-12",
      np.abs(pred_ratio - (1 - eta * lam) ** 100).max() < 1e-12)
m = R.normal(size=d)  # momentum buffer left over from previous task
w = w0.copy(); mm = m.copy()
for t in range(400):
    mm = beta * mm + 0.0     # gradient exactly zero
    w = w - eta * mm
check("P1.6b", "zero gradient + stale heavy-ball momentum: displacement == -eta*beta/(1-beta)*m (t->inf)",
      float(np.abs((w - w0) + eta * beta / (1 - beta) * m).max()), "< 1e-12",
      np.abs((w - w0) + eta * beta / (1 - beta) * m).max() < 1e-12)

# --- Prop 1.7: dead ReLU unit receives zero gradient forever (absorbing) on the data distribution
Xd = R.uniform(-1, 1, size=(500, 2))
W1 = R.normal(size=(6, 2)); b1 = R.normal(size=6)
W1[0] = [1.0, 1.0]; b1[0] = -2.5            # unit 0 has pre-activation <= -0.5 on [-1,1]^2: dead
a2 = R.normal(size=6); yd = np.sin(3 * Xd[:, 0])
for t in range(2000):
    pre = Xd @ W1.T + b1; hid = np.maximum(pre, 0); out = hid @ a2
    r = out - yd
    ga2 = hid.T @ r / len(Xd)
    gh = np.outer(r, a2) * (pre > 0)
    gW1 = gh.T @ Xd / len(Xd); gb1 = gh.mean(0)
    W1 -= 0.05 * gW1; b1 -= 0.05 * gb1; a2 -= 0.05 * ga2
still_dead = (Xd @ W1[0] + b1[0] <= 0).all() and np.allclose(W1[0], [1, 1]) and b1[0] == -2.5
check("P1.7", "dead ReLU unit: incoming weights never change under GD on the same distribution", bool(still_dead),
      "True", bool(still_dead))
finish()
