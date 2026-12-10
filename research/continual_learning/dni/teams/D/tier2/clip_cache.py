"""Embed every image of the fixed T2-TAPE mnist pool (2,400 images) once with frozen CLIP ViT-B/32 (read-only shared
cache, offline) and store {images, embeddings} in dni/teams/D/scratch/clip_mnist_pool.npz (gitignored).
Lookup by image bytes: tier2/clip_cache.ClipLookup."""
from __future__ import annotations

import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(HERE), "scratch", "clip_mnist_pool.npz")


def build():
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel
    from . import t2tape as T2
    torch.set_num_threads(1)
    ep = T2.make(T2.PRESETS["mnist"], 0)
    blocks = [b["x"] for b in ep.stream] + [c.test["x"] for c in ep.caps] + [c.val["x"] for c in ep.caps] + \
        [c.adapt["x"] for c in ep.heldout()]
    imgs = np.unique(np.concatenate([b.reshape(-1, 784) for b in blocks]), axis=0)
    d = glob.glob("/workspace/.hf_home/hub/models--openai--clip-vit-base-patch32/snapshots/*/")[0]
    m = CLIPModel.from_pretrained(d).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 64):
            x = torch.from_numpy(imgs[s:s + 64].astype(np.float32) / 255.0).view(-1, 1, 28, 28)
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1).repeat(1, 3, 1, 1)
            e = m.get_image_features(pixel_values=(x - mean) / std)
            out.append(F.normalize(e, dim=1).numpy().astype(np.float32))
            print(s, flush=True)
    np.savez(CACHE, images=imgs, emb=np.concatenate(out))
    print("saved", CACHE, len(imgs))


class ClipLookup:
    def __init__(self):
        z = np.load(CACHE)
        self.emb = z["emb"]
        self.index = {bytes(r): i for i, r in enumerate(z["images"])}

    def __deepcopy__(self, memo):           # shared, read-only
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(..., 784) uint8 -> (..., 512) float32"""
        flat = x.reshape(-1, 784)
        idx = np.fromiter((self.index[bytes(r)] for r in flat), np.int64, len(flat))
        return self.emb[idx].reshape(x.shape[:-1] + (512,))


if __name__ == "__main__":
    build()
