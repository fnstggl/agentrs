"""(c) What the learner could estimate about its own search from its stream EXPERIENCE (trace.jsonl only: paths,
final members, submissions with feedback), compared with the same estimators on the held-out traces. Numbers only."""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common_sm import fam_boot  # noqa: E402

RUNS = "/home/user/carc/runs"


def path_rates(tr):
    """Per-wave consistent-call estimates from the path alone: the jobs of the next wave are the slots without a live
    member, so live-after-wave = 5 - jobs(next wave) when no purchase/submit intervenes."""
    out = []  # (wave_no, n_held, jobs, new_live) for waves followed directly by another wave
    p = tr["path"]
    n = tr.get("n_pos_open", 0)
    live_prev = 0
    seq = [x for x in p if x not in ("open", "new", "known", "stored_broken")]
    wave_no = 0
    for i, x in enumerate(seq):
        if x in ("buy", "split_buy"):
            n += 1
            live_prev = 0 if wave_no == 0 else None   # before the first wave nothing is live; later: unknown
        elif x.startswith("wave"):
            jobs = int(re.match(r"wave(\d+)", x).group(1))
            wave_no += 1
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            if nxt and nxt.startswith("wave") and live_prev is not None and jobs == 5 - live_prev:
                live = 5 - int(re.match(r"wave(\d+)", nxt).group(1))
                if int(re.match(r"wave(\d+)", nxt).group(1)) <= 20:      # budget-limited waves excluded below
                    out.append((wave_no, n, jobs, live - live_prev))
                live_prev = live
            elif nxt and (nxt.startswith("submit") or nxt == "split_buy"):
                out.append((wave_no, n, jobs, None))    # >=1 new live; count unknown
                live_prev = None
            else:
                live_prev = None
        elif x.startswith("submit"):
            live_prev = None
    return out


def summarize(traces, label):
    first_sub = Counter()
    for t in traces:
        for s in t["submits"][:1]:
            nb = s["bought"] + t.get("n_pos_open", 0)
            first_sub[(min(nb, 3), s["kind"], s["correct"])] += 1
    w = Counter()
    for t in traces:
        for (wn, n, jobs, new) in path_rates(t):
            if wn <= 2 and n == 2 and new is not None:
                w[(wn, "jobs")] += jobs; w[(wn, "new")] += new
            if wn <= 2 and n == 2 and new is None:
                w[(wn, "submit_after")] += 1
    dry2 = sum(1 for t in traces if [x for x in t["path"] if x.startswith("wave")][:2] and
               all(True for _ in [0]))
    print(f"\n[{label}] instances {len(traces)}")
    for wn in (1, 2):
        j, nw = w[(wn, 'jobs')], w[(wn, 'new')]
        print(f"  wave {wn} at n=2: per-call new-consistent (lower bound, waves followed by a wave) {nw}/{j}"
              f" = {100*nw/max(j,1):.1f}%; waves followed directly by a submission/split: {w[(wn,'submit_after')]}")
    tot = Counter()
    for (nb, kind, ok), c in first_sub.items():
        tot[(nb, ok)] += c
        if kind != "fallback":
            tot[(nb, ok, "v")] += c
    for nb in (2, 3):
        a, b = tot[(nb, True)], tot[(nb, False)]
        if a + b:
            print(f"  first submission with {nb}{'+' if nb == 3 else ''} examples held: correct {a}/{a+b} = {100*a/(a+b):.0f}%"
                  f"  by kind {dict((k[1], v) for k, v in first_sub.items() if k[0] == nb and k[2])} right /"
                  f" {dict((k[1], v) for k, v in first_sub.items() if k[0] == nb and not k[2])} wrong;"
                  f" verified (non-fallback) {tot[(nb, True, 'v')]}/{tot[(nb, True, 'v')] + tot[(nb, False, 'v')]}")
    fb = sum(1 for t in traces for s in t["submits"] if s["kind"] == "fallback" and s["correct"])
    bought3 = sum(1 for t in traces if t["bought"] + t.get("n_pos_open", 0) >= 3)
    esc = sum(1 for t in traces if t.get("esc_used"))
    print(f"  solved {sum(t['solved'] for t in traces)}; solved by fallback {fb}; instances with >=3 examples held {bought3};"
          f" escalated {esc}; splits {sum(t['splits'] for t in traces)}")


stream = [json.loads(x) for x in open(f"{RUNS}/f200r_ours/trace.jsonl")]
deriv = [t for t in stream if t["path"][1] in ("new", "stored_broken")]
first = [t for t in deriv if t["n_pos_open"] == 0]
summarize(first, "stream: first exposures (25 families, supply up to 8, Opus escalation after 2 dry waves)")
summarize(deriv, "stream: all derivations")
for arm, pat in (("A", "tA_r?_p?"), ("Haiku arms", "t[ABR]*_r?_p?")):
    tr = []
    for d in glob.glob(f"{RUNS}/{pat}"):
        if re.search(r"/tA[xX]|/tBx", d):
            continue
        tr += [json.loads(x) for x in open(d + "/trace.jsonl")]
    summarize(tr, f"held-out {arm}")
