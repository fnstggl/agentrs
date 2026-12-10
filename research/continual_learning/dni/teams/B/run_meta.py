"""ES meta-training of the learned consolidation operator (LCO) on the META-TRAINING family only:
permuted MNIST, n_tasks ~ U{3,4,5}, 1000 train examples / task, 100 Adam-sized steps / task, batch 32, MLP 784-50-10.
Antithetic ES (pairs share stream, net init and batches), fitness = anytime average accuracy on the stream's
validation sets, per-iteration fitness differences normalised by their mean |.|, Adam outer optimiser.
Meta-validation every `ev` iterations on 4 fixed perm5 streams (seeds 9000-9003), in family.
Usage: python run_meta.py TAG ITERS PAIRS SIGMA OUTER_LR [log_eta0] [SCALAR_SCALE]
SCALAR_SCALE s > 1 makes ES search the 5 scalar knobs (a0, a1, c0, c1, log_eta) in units of s (phi = z * scale), so
sigma and the outer step are s times larger for them (es1 used s = 1: c0 moved < 0.03 / iteration)."""
import json, math, sys, time
import numpy as np
import blab

tag = sys.argv[1]
iters, pairs = int(sys.argv[2]), int(sys.argv[3])
sigma, olr = float(sys.argv[4]), float(sys.argv[5])
log_eta0 = float(sys.argv[6]) if len(sys.argv) > 6 else math.log(2e-3)
hidden, steps, ev = 50, 100, 10
S = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
KIND = sys.argv[8] if len(sys.argv) > 8 else "perm"   # meta-training family: perm (default) | rot (oracle control)
phi0 = blab.lco_init_phi(log_eta=log_eta0)
D = len(phi0)
scale = np.ones(D)
scale[D - 6:D - 1] = S
z = phi0 / scale
phi = z * scale
m, v = np.zeros(D), np.zeros(D)
rng = np.random.default_rng(12345)
val_streams = [blab._mnist_tasks(9000 + i, 5, KIND) for i in range(4)]


def meta_val(p):
    return float(np.mean([blab.anytime_acc(blab.run_stream(s, 784, 10, "lco", {}, phi=p, seed=90 + i, hidden=hidden,
                                                           steps=steps)["A"]) for i, s in enumerate(val_streams)]))


hist = []
t0 = time.process_time()
best = (meta_val(phi), phi.copy(), 0)
print(f"it 0 val {best[0]:.4f} cpu {time.process_time() - t0:.0f}", flush=True)
hist.append({"it": 0, "val": best[0], "phi": phi.tolist()})
for it in range(1, iters + 1):
    eps = rng.standard_normal((pairs, D))
    dif, fit = np.zeros(pairs), []
    for k in range(pairs):
        s = 10000 + it * 50 + k
        nt = int(rng.integers(3, 6))
        stream = blab._mnist_tasks(s, nt, KIND)
        fp = blab.anytime_acc(blab.run_stream(stream, 784, 10, "lco", {}, phi=(z + sigma * eps[k]) * scale, seed=s,
                                              hidden=hidden, steps=steps)["A"])
        fm = blab.anytime_acc(blab.run_stream(stream, 784, 10, "lco", {}, phi=(z - sigma * eps[k]) * scale, seed=s,
                                              hidden=hidden, steps=steps)["A"])
        dif[k] = fp - fm
        fit += [fp, fm]
    dscale = np.mean(np.abs(dif)) + 1e-8
    g = (dif / dscale) @ eps / pairs          # ascent direction
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    z = z + olr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    phi = z * scale
    rec = {"it": it, "fit_mean": float(np.mean(fit)), "absdif": float(dscale)}
    if it % ev == 0 or it == iters:
        rec["val"] = meta_val(phi)
        rec["phi"] = phi.tolist()
        if rec["val"] > best[0]:
            best = (rec["val"], phi.copy(), it)
    hist.append(rec)
    L = blab.lco_unpack(phi)
    print(f"it {it} fit {rec['fit_mean']:.4f} |d| {dscale:.4f} val {rec.get('val', float('nan')):.4f} "
          f"eta {L['eta']:.2e} a0 {L['a0']:.2f} a1 {L['a1']:.2f} c0 {L['c0']:.2f} c1 {L['c1']:.2f} "
          f"cpu {time.process_time() - t0:.0f}", flush=True)
    json.dump({"tag": tag, "hist": hist, "best_val": best[0], "best_it": best[2], "best_phi": best[1].tolist(),
               "final_phi": phi.tolist(), "cpu_s": time.process_time() - t0,
               "config": {"iters": iters, "pairs": pairs, "sigma": sigma, "outer_lr": olr, "log_eta0": log_eta0,
                          "hidden": hidden, "steps": steps, "family": f"{KIND} n_tasks U{{3,4,5}}", "H_OP": blab.H_OP, "scalar_scale": S,
                          "n_meta": D}}, open(f"runs/meta_{tag}.json", "w"))
