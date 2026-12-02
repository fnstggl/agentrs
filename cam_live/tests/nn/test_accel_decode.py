"""ACCEL: the device-side reasoning decode loop (backbone option decode_sync_free) gives the reference loop's outputs:
the same reasoning and answer tokens, finished flags and step count for the same seed (debug backbone)."""
import torch

from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model


def _gen(m, prompt, **kw):
    return m.backbone.generate_think_act(prompt, **kw)


def test_device_side_decode_loop_is_the_reference_loop():
    cfg = CamLiveConfig.debug()
    torch.manual_seed(0)
    m = build_model(cfg)
    m.eval()
    bb = m.backbone

    class _Rows:                          # the tiny LM recomputes from the full sequence: give it a branchable cache
        def __init__(self, t):
            self.t = t

        def reorder_cache(self, idx):
            self.t = self.t.index_select(0, idx)

    orig = bb._step

    def step(ids, attn, cache):
        logits, full = orig(ids, attn, cache.t if isinstance(cache, _Rows) else cache)
        return logits, _Rows(full)
    bb._step = step
    latent = torch.randn(1, m.d_model)
    cases = [dict(n=4, think_tokens=12, act_tokens=6, temperature=0.9, seed=3),
             dict(n=3, think_tokens=5, act_tokens=9, temperature=1.3, seed=11, top_p=0.8),
             dict(n=2, think_tokens=40, act_tokens=3, temperature=0.0, seed=1),
             dict(n=5, think_tokens=3, act_tokens=2, temperature=2.0, seed=7, group=2)]
    for kw in cases:
        for every in (1, 4, 16):
            with torch.no_grad():
                bb.cfg.decode_sync_free = False
                ref = _gen(m, "objective: reach the target. think first", latent=latent, **kw)
                bb.cfg.decode_sync_free, bb.cfg.decode_sync_every = True, every
                got = _gen(m, "objective: reach the target. think first", latent=latent, **kw)
                bb.cfg.decode_sync_free = False
            assert got[0] == ref[0] and got[1] == ref[1] and got[2] == ref[2], (kw, every)
            assert got[3]["decode_steps"] == ref[3]["decode_steps"] and got[3]["think_tokens"] == ref[3]["think_tokens"]
            assert got[3]["act_tokens"] == ref[3]["act_tokens"]
