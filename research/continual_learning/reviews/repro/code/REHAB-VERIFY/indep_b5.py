"""REHAB-VERIFY independent fresh-process check of CAM-REHAB-B5 (persistence). Run in its own interpreter.

Does NOT use REHAB-B's persistence / operator restore path. Reads the saved state with clr.verify.load_state (RET-G's
reader), builds a CamLearner with DIFFERENT initial values (seed + 4242) and an empty experience store, writes every
saved parameter and buffer into it by name with own code, restores CAM's FastBeliefState via its own load_state_dict,
recomputes the panel predictions with own forward code, and compares them byte-for-byte with process 1's predictions
(pred_process1.npz). Then: held-out world-head KL (own formula) of the restored parameters vs the run's initial
parameters, and with only the world head (resp. experiential group) reverted to initial values — on the panel
regenerated from the world seed (evaluator side). Also: the one-ulp control WITHOUT the file-level sidecar (per-array
digest only), which the builder's control does not isolate.
usage: python indep_b5.py <cell_dir> <seed> <out.json>
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "cam_rehab", "B"), os.path.join(ROOT, "src")]
torch.set_num_threads(1)


def kl(pt, p):
    pt = np.clip(pt, 1e-9, 1 - 1e-9)
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return float(np.mean(pt * np.log(pt / p) + (1 - pt) * np.log((1 - pt) / (1 - p))))


def main(cell, seed, out_path):
    from clr.verify import load_state
    from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig, panel_batch
    sd = load_state(os.path.join(cell, "state.npz"), verify=True)
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed + 4242)
    assert len(L.store) == 0
    P = dict(L.model.named_parameters())
    B = dict(L.model.named_buffers())
    n_p = n_b = 0
    with torch.no_grad():
        for k, v in sd["params"].items():
            if k.startswith("param:model."):
                t = torch.as_tensor(np.asarray(v)) if not torch.is_tensor(v) else v
                P[k[len("param:model."):]].copy_(t)
                n_p += 1
        for k, v in sd["buffers"].items():
            if k.startswith("buffer:model."):
                t = torch.as_tensor(np.asarray(v)) if not torch.is_tensor(v) else v
                B[k[len("buffer:model."):]].copy_(t)
                n_b += 1
    L.fast.load_state_dict(sd["aux"]["fast"])
    W = RehabWorld(wc, seed)
    panel = W.panel(seed, 24, (0, 1, 2, 3))
    pb = panel_batch(panel)

    @torch.no_grad()
    def preds(model, fast=None):
        was = model.training
        model.eval()
        enc = model.encode(pb)
        o = {"world_p": torch.sigmoid(model.world_logits(enc["z"])).numpy(),
             "value_q": torch.sigmoid(model.value_logits(enc["z"])).numpy(),
             "policy_logits": model.policy_logits(enc["z"]).numpy()}
        if fast is not None:
            o["fast_mean"] = fast.predict(enc["phi"].double(), "real")[0].numpy()
        model.train(was)
        return o
    mine = preds(L.model, L.fast)
    p1 = dict(np.load(os.path.join(cell, "pred_process1.npz")))
    byte_equal = {k: (mine[k].dtype == p1[k].dtype and mine[k].shape == p1[k].shape and
                      mine[k].tobytes() == p1[k].tobytes()) for k in mine}
    init = CamLearner(wc, cc, seed=seed)                    # the training run's initial values
    res = {"cell": cell, "seed": seed, "n_params_written": n_p, "n_buffers_written": n_b,
           "n_params_model": len(P), "n_buffers_model": len(B), "byte_equal_to_process1": byte_equal,
           "kl_restored": kl(panel["p_true"], mine["world_p"]),
           "kl_initial_parameters": kl(panel["p_true"], preds(init.model)["world_p"])}
    for name, sel in (("world_head_reverted", lambda m: m.world), ("experiential_reverted", None)):
        m = copy.deepcopy(L.model)
        with torch.no_grad():
            if sel is not None:
                sel(m).load_state_dict(sel(init.model).state_dict())
            else:
                for p, q in zip(m.experiential_params(), init.model.experiential_params()):
                    p.copy_(q)
        res[f"kl_{name}"] = kl(panel["p_true"], preds(m)["world_p"])
    res["kl_gain_over_initial"] = res["kl_initial_parameters"] - res["kl_restored"]
    res["kl_loss_world_head_reverted"] = res["kl_world_head_reverted"] - res["kl_restored"]
    # one-ulp control without the sidecar: does the per-array sha256 alone catch it?
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out_path)) as td:
        bad = os.path.join(td, "s.npz")
        z = dict(np.load(os.path.join(cell, "state.npz")))
        key = next(k for k in sorted(z) if k != "__meta__" and z[k].dtype == np.uint8 and z[k].size >= 4096)
        a = z[key].copy()
        f = a.view(np.float32)
        f[0] = np.nextafter(f[0], np.float32(np.inf))
        z[key] = f.view(np.uint8)
        np.savez(bad, **z)                                       # no .sha256 sidecar
        try:
            load_state(bad, verify=True)
            res["ulp_detected_without_sidecar"] = False
        except Exception as e:  # noqa: BLE001
            res["ulp_detected_without_sidecar"] = f"{type(e).__name__}: {str(e)[:120]}"
    json.dump(res, open(out_path + ".tmp", "w"), indent=1)
    os.replace(out_path + ".tmp", out_path)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
