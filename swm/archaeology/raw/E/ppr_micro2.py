import sys, time, glob
import numpy as np, igraph as ig
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
for d in sys.argv[1:]:
    g = ig.Graph.Read_Pickle(glob.glob(d + "/*/graph.pickle")[0])
    n = g.vcount(); rng = np.random.default_rng(0)
    w = np.zeros(n); w[rng.choice(n, 10, replace=False)] = 1.0
    ts = []; te = []
    for _ in range(20):
        t = time.perf_counter(); m.encode(["Who must approve a refund for vendor 3?"], normalize_embeddings=True); te.append(time.perf_counter() - t)
        t = time.perf_counter()
        g.personalized_pagerank(vertices=range(n), damping=0.5, directed=False, weights='weight', reset=w, implementation='prpack')
        ts.append(time.perf_counter() - t)
    print(d, "ppr ms p50 interleaved with torch encode", round(1000*np.median(ts), 2), "encode ms p50", round(1000*np.median(te), 2))
