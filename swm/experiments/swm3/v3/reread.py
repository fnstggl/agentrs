"""Second reading of round 39 from its stored raw losses, by other code than growing.py. python reread.py NAME GROWN FIRST_LOG
Checks that every arm holds every stream and only finite numbers, recomputes the main contrasts (streams in blocks, t over blocks), compares them with the FIRST printout of the judged run (whose record was lost), and publishes the paired losses
of every stream (host-side summaries, no questions, no keys). No network, no judged stream is opened anew."""
import math
import os
import re
import sys

import numpy as np
import torch

from swm2.v3gpu import contract, records as RD

contract.check()
name, grown, first = sys.argv[1:4]
d = torch.load(f"{RD.RUNS}/v3_growing_{grown}_losses.pt", weights_only=False)
L, facts = d["L"], RD.facts(f"v3_growing_{grown}")
n = facts["streams"]
assert all(len(v) == n and bool(torch.isfinite(v).all()) for D in ("L", "F", "H") for v in d[D].values()), "not every arm holds every stream"


def gain(worse, better, size=6):
    """The first reading formed blocks of 6 consecutive streams (ten, and a last one of 4: chunk(12) of 64 streams); ``size`` 4: 16 equal blocks"""
    x = (worse - better).double().numpy()
    b = np.array([x[i:i + size].mean() for i in range(0, len(x), size)])
    half = {11: 2.2281389, 16: 2.1314495}[len(b)] * b.std(ddof=1) / math.sqrt(len(b))
    return [round(float(v), 4) for v in (x.mean(), x.mean() - half, x.mean() + half)]


stream = lambda arm, word, m: L[arm, word, m].double().mean(1)
pairs = {f"{w} {m}: {title}": (stream(b, w, m), stream(a, w, m)) for w in ("deployed", "words") for m in (32, 128) for title, a, b in (
    ("new over replay", "new 16", "replay 16"), ("new 16 over rows 16", "new 16", "rows 16"), ("rows 16 over replay 16", "rows 16", "replay 16"), ("new 16 over four", "new 16", "four"), ("replay 16 over four", "replay 16", "four"), ("true over new 16", "true", "new 16"))}
pairs["words: that lead at 32 over at 8"] = (torch.zeros(n), (stream("replay 16", "words", 8) - stream("new 16", "words", 8)) - (stream("replay 16", "words", 32) - stream("new 16", "words", 32)))
want = {k: gain(*v) for k, v in pairs.items()}
said = {}
for l in open(f"{RD.RUNS}/{first}"):
    m = re.match(r"^\s+(\S.*?)\s{2,}\[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]\s*$", l)
    if m:
        said[m.group(1)] = [float(m.group(i)) for i in (2, 3, 4)]
equal = {k: gain(*pairs[k], 4) for k in want}
off = {k: max(abs(a - b) for a, b in zip(v, said[k])) for k, v in want.items()}
for k, v in want.items():
    print(k.ljust(44), v, "first printout", said[k], "16 equal blocks", equal[k], flush=True)
print("largest difference", max(off.values()), "of", len(off), "contrasts", flush=True)
rows = [dict(stream=s, rows=m, arm=a, reading=w, loss=round(float(stream(a, w, m)[s]), 5)) for a in ("four", "replay 16", "rows 16", "new 16", "true") for w in ("deployed", "words") for m in (8, 32, 128) for s in range(n)]
RD.save(f"v3_reread_{name}", dict(grown=grown, first_log=first, streams=n, contrasts=want, sixteen_equal_blocks=equal, same_signs=all((a[1] > 0) == (equal[k][1] > 0) for k, a in want.items()), largest_difference=max(off.values()), paired=rows, retry_hours=facts["hours"], complete=max(off.values()) < 2e-4))
