import numpy as np, sys
Z = np.load(sys.argv[1]); rows = Z["rows"]; cells = Z["cells"]
ci, th, cal, inc = rows.T; ci = ci.astype(int); nc = len(cells)
cnt = np.bincount(ci, minlength=nc)
bar = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012
print("cells", nc, "reps per cell", cnt.min(), cnt.max())
print("no diagnostic: worst cell size", (np.bincount(ci, weights=cal, minlength=nc) / cnt).max())
best = None
for c in np.round(np.arange(0.05, 2.01, 0.05), 2):
    keep = (th <= c) & (th >= 0)
    size = np.bincount(ci, weights=cal * keep, minlength=nc) / cnt
    abst = 1 - np.bincount(ci, weights=keep.astype(float), minlength=nc) / cnt
    w = size.argmax()
    nb = [i for i, s in enumerate(cells) if s.startswith("(12,") or s.startswith("(24,")]
    print(f"c {c:.2f}: worst size {size.max():.4f} at {cells[w]}; mean abstention {abst.mean():.3f}; natural-bank-like (L 12/24) mean abstention {abst[nb].mean():.3f}")
    if size.max() <= bar: best = c
print("chosen c (largest with worst calibration-set size <= %.3f):" % bar, best)
