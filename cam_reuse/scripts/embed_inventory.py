"""Embed ServiceLab's text inventory with Ornith-1.5-9B through CAM Live's backbone (the same function and
configuration as cam_live/scripts/lc_embed.py). One GPU job; writes $CAM_REUSE_HOME/emb/servicelab_ornith.pt."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cam_reuse
from cam_reuse.embed import EmbeddingCache, ornith_backbone
from cam_reuse.envs.servicelab import text_inventory

out = Path(sys.argv[1]) if len(sys.argv) > 1 else cam_reuse.HOME / "emb" / "servicelab_ornith.pt"
t0 = time.time()
bb, cfg = ornith_backbone("cuda")
print("backbone", bb.info() if hasattr(bb, "info") else type(bb).__name__, round(time.time() - t0, 1), "s", flush=True)
emb = EmbeddingCache(out if out.exists() else None, bb)
inv = text_inventory()
t1 = time.time()
n = emb.ensure(inv)
print("embedded", n, "of", len(inv), "in", round(time.time() - t1, 1), "s; d =", emb.dim, flush=True)
emb.meta = {"backbone": cfg.backbone.name, "revision": getattr(cfg.backbone, "revision", ""),
            "fn": "cam_live.nn.backbone.build_backbone(...).embed (lc_cycle.yaml)", "d": emb.dim}
emb.save(out)
print("saved", out, flush=True)
