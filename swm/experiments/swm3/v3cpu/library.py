"""The learner's own computations as plain arrays for another program (asked for by the GPU worker, R000100/F151): library.py BANK OUT.npz
Item i takes n[i] inputs u (column minus mean of the rows seen, by their deviation) and gives  v = tanh(tanh(u A + a) B + b) c ;  its number is the normal score of v among ``order`` (257 quantiles of v on the rows it was made from, linear between them,
rank kept within .004 and .996). Found in one problem of formula ``source`` with 1,024 labels, classes of varied size, inputs 1 to 5. ``family``: first formula of the list with the same ordering; leave out a family by it (a learner is not told)"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import formulas as FM, pins                                                  # noqa: E402


def number(z, i, u):
    """The reading of the arrays, with nothing of ours: u [rows, inputs] -> [rows]"""
    from scipy.stats import norm
    n = int(z["n"][i])
    v = (np.tanh(np.tanh(u @ z["A"][i, :n] + z["a"][i]) @ z["B"][i] + z["b"][i]) @ z["c"][i])[..., 0]
    o = z["order"][i]
    j = np.clip(np.searchsorted(o, v), 1, 256)
    return norm.ppf(np.clip((j - 1 + np.clip((v - o[j - 1]) / (o[j] - o[j - 1] + 1e-9), 0, 1)) / 256, .004, .996))


def export(bank):
    fam, own = FM.families(), torch.load(bank, weights_only=False)["own"]
    most, g = max(m for _, m in own.values()), lambda f, q: getattr(f, q).detach().numpy()
    return {"source": np.array(list(own)), "family": np.array([fam[n] for n in own]), "n": np.array([m for _, m in own.values()]), "A": np.stack([np.pad(g(f, "A"), ((0, most - m), (0, 0))) for f, m in own.values()]),
            **{q: np.stack([g(f, q) for f, _ in own.values()]) for q in ("a", "B", "b", "c", "order")}}


if __name__ == "__main__":
    pins.preflight()
    z = export(sys.argv[1])
    np.savez_compressed(sys.argv[2], **z)
    own, r = torch.load(sys.argv[1], weights_only=False)["own"], np.random.default_rng(0)
    U = r.uniform(-1.7, 1.7, (500, 9)).astype(np.float32)
    print({q: v.shape for q, v in z.items()}, "largest difference", max(float(np.abs(number(z, i, U[:, :m]) - f(torch.tensor(U[:, :m])).numpy()).max()) for i, (f, m) in enumerate(own.values())))
