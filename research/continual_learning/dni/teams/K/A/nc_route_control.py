"""Team K simplest-explanation control (critic-run, NOT a Team A artefact, not recorded in LOG.jsonl).
NC-route = one fresh MLP column per task (same MLPColumn / optimiser / 10 epochs / 800 x_fit images as CRG-D) +
a nearest-centroid task router: each task stores ONE mean image of its 100 buffer images (x_cal[:100], the images
CRG-D keeps). Test input -> nearest stored centroid (L2, pixel space) -> that task's column. No task id at test.
Run from dni/teams:  taskset -c 103 timeout 120 /workspace/venvs/clr/bin/python -I K/A/nc_route_control.py <n_tasks> <kind> [seed]"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))   # research root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dni", "teams", "A"))
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1)
import alab                                    # Team A code, imported read-only
from dni.lab import streams


def run(n_tasks, kind, seed=0, epochs=10):
    t0 = time.time()
    tasks = alab.prep_tasks(streams.mnist_shift(seed=seed, n_tasks=n_tasks, kind=kind, per_task=1000), "mnist")
    print(f"data {time.time() - t0:.1f}s", flush=True)
    cols, cents = [], []
    for t in tasks:
        torch.manual_seed(seed * 1000 + t["id"])
        net = alab.MLPColumn(784, 100, 10, 0)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed * 1000 + t["id"])
        for _ in range(epochs):
            for b in alab.batches(len(t["y_fit"]), 64, gen):
                loss = F.cross_entropy(net.head(net.h1(t["x_fit"][b]), []), t["y_fit"][b])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        cols.append(net)
        cents.append(t["x_cal"][:100].flatten(1).mean(0))
    C = torch.stack(cents)
    acc, racc, own, kinds = [], [], [], []
    with torch.no_grad():
        for t in tasks:
            xv, yv = t["x_val"].flatten(1), t["y_val"]
            route = torch.cdist(xv, C).argmin(1)
            pred = torch.empty_like(yv)
            for j in route.unique().tolist():
                s = route == j
                pred[s] = cols[j].head(cols[j].h1(xv[s]), []).argmax(1)
            acc.append(float((pred == yv).float().mean()))
            racc.append(float((route == t["id"]).float().mean()))
            own.append(float((cols[t["id"]].head(cols[t["id"]].h1(xv), []).argmax(1) == yv).float().mean()))
            kinds.append(t["transform"][0])
    acc, racc, own, kinds = map(np.array, (acc, racc, own, kinds))
    print(f"{kind}-{n_tasks} seed {seed}: NC-route final {acc.mean():.4f} | routing acc {racc.mean():.4f} | "
          f"oracle (own column) {own.mean():.4f} | {time.time() - t0:.0f}s")
    for k in sorted(set(kinds)):
        i = kinds == k
        print(f"   {k}: final {acc[i].mean():.4f} routing {racc[i].mean():.4f} oracle {own[i].mean():.4f}")
    print(f"   state: {n_tasks} centroids x 784 floats = {n_tasks * 784 * 4 / 1e6:.2f} MB; total params "
          f"{n_tasks * alab.n_params(cols[0]) / 1e6:.2f}M; active {alab.n_params(cols[0]) / 1e6:.3f}M + router "
          f"{n_tasks * 784 / 1e6:.3f}M")


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], seed=int(sys.argv[3]) if len(sys.argv) > 3 else 0)
