"""CLIP ViT-B/32 image features of CIFAR-100 for E-B15 (computed ONCE; read-only model; sharded 1-thread processes).

Usage (from research/continual_learning; one process per CPU, each single-threaded):

    for i in 0 1 2; do
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        PYTHONPATH=src taskset -c $((100+i)) python -m clr.bench.clip_features shard --index $i --of 3 &
    done; wait
    PYTHONPATH=src python -m clr.bench.clip_features merge --of 3      # -> data/clip_vitb32_cifar100.npz

Model: the shared Hugging Face cache snapshot of openai/clip-vit-base-patch32, loaded from its snapshot directory
(never by repo id) with HF_HUB_OFFLINE=1; nothing is written to the cache. Preprocessing is the model's own
CLIPImageProcessor (bicubic resize of the 32x32 image to 224, centre crop 224, CLIP mean/std); the feature is
``image_embeds`` (the 512-d projected embedding, NOT L2-normalised; E-B15 learners normalise themselves if they want).

Rows are aligned with the OFFICIAL array order of the cached CIFAR-100 arrays (data/cifar100.npz):
``f_train`` (50,000 official training images; the family derives the fixed train / validation split exactly as
``dni/lab/data.py``) and ``f_test`` (10,000 official test images: used only by sealed E-B15 episodes). No accuracy of
any kind is computed here; this module only maps pixels to features.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "clip_vitb32_cifar100.npz")
SHARD_DIR = os.path.join(DATA, "clip_shards")
MODEL_GLOB = "/workspace/.hf_home/hub/models--openai--clip-vit-base-patch32/snapshots/*/"


def _images() -> tuple[np.ndarray, np.ndarray]:
    """(official train (50000, 3072) uint8 CHW, official test (10000, 3072) uint8 CHW) from the md5-checked cache."""
    z = np.load(os.path.join(DATA, "cifar100.npz"))
    return z["x_train"], z["x_test"]


def shard(index: int, of: int, batch: int = 32) -> str:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    torch.set_num_threads(1)
    snap = sorted(glob.glob(MODEL_GLOB))[0]
    proc = CLIPImageProcessor.from_pretrained(snap, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(snap, local_files_only=True).eval()
    xtr, xte = _images()
    X = np.concatenate([xtr, xte])                       # 60,000 rows; shard by contiguous blocks
    lo, hi = (len(X) * index) // of, (len(X) * (index + 1)) // of
    out = np.zeros((hi - lo, 512), np.float32)
    os.makedirs(SHARD_DIR, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        for s in range(lo, hi, batch):
            imgs = [X[i].reshape(3, 32, 32).transpose(1, 2, 0) for i in range(s, min(s + batch, hi))]   # HWC uint8
            pix = proc(images=imgs, return_tensors="pt")["pixel_values"]
            out[s - lo:s - lo + len(imgs)] = model(pixel_values=pix).image_embeds.numpy()
            if ((s - lo) // batch) % 50 == 0:
                done = s - lo + len(imgs)
                print(f"shard {index}: {done}/{hi - lo} ({done / max(time.time() - t0, 1e-9):.1f} img/s)", flush=True)
    path = os.path.join(SHARD_DIR, f"shard_{index}_of_{of}.npz")
    np.savez(path, lo=np.int64(lo), hi=np.int64(hi), f=out)
    print(f"shard {index} done: rows [{lo}, {hi}) in {time.time() - t0:.0f} s -> {path}", flush=True)
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge(of: int) -> str:
    xtr, xte = _images()
    n = len(xtr) + len(xte)
    F = np.full((n, 512), np.nan, np.float32)
    for i in range(of):
        z = np.load(os.path.join(SHARD_DIR, f"shard_{i}_of_{of}.npz"))
        F[int(z["lo"]):int(z["hi"])] = z["f"]
    if not np.isfinite(F).all():
        raise RuntimeError("missing or non-finite rows after merging the shards")
    snap = sorted(glob.glob(MODEL_GLOB))[0]
    np.savez(OUT, f_train=F[:len(xtr)], f_test=F[len(xtr):],
             model_safetensors_sha256=np.bytes_(sha256_file(os.path.join(snap, "model.safetensors"))),
             cifar100_npz_sha256=np.bytes_(sha256_file(os.path.join(DATA, "cifar100.npz"))))
    print(OUT, sha256_file(OUT))
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("shard")
    a.add_argument("--index", type=int, required=True)
    a.add_argument("--of", type=int, required=True)
    a.add_argument("--batch", type=int, default=32)
    b = sub.add_parser("merge")
    b.add_argument("--of", type=int, required=True)
    args = ap.parse_args()
    if args.cmd == "shard":
        shard(args.index, args.of, args.batch)
    else:
        merge(args.of)
