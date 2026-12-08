"""Build the Continual Learning Observatory static site.

    cd research/continual_learning
    PYTHONPATH=src python -m observatory.build            # writes observatory/site/
    PYTHONPATH=src python -m observatory.build --out DIR  # elsewhere (tests)

Reads only raw artefacts (see observatory/SOURCES.md); single-threaded, CPU only, no network.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from . import ROOT, derive  # noqa: E402,F401  (derive registers derivations)
from . import svg, views  # noqa: E402
from .adapters import load_collection  # noqa: E402
from .html import Ctx, esc, page  # noqa: E402

PAGES = [("index.html", "Overview", views.overview), ("retention.html", "Retention heatmaps", views.retention),
         ("forgetting.html", "Forgetting curves", views.forgetting), ("plasticity.html", "Plasticity", views.plasticity),
         ("cumulative.html", "Cumulative intelligence", views.cumulative),
         ("growth.html", "Parameter and memory growth", views.growth),
         ("mechanisms.html", "Mechanism discovery", views.mechanisms),
         ("integrity.html", "Numerical integrity", views.integrity),
         ("comparison.html", "Architecture comparison", views.comparison),
         ("pareto.html", "Pareto frontiers", views.pareto),
         ("experiments.html", "Experiments", views.experiments_index)]


def build(root: Path = ROOT, out: Path | None = None, quiet: bool = False) -> dict:
    t0 = time.time()
    root = Path(root)
    out = Path(out) if out else root / "observatory" / "site"
    if out.exists():
        for p in out.iterdir():           # remove only previous build products
            if p.is_dir() and p.name in ("data", "exp"):
                shutil.rmtree(p)
            elif p.suffix in (".html", ".json"):
                p.unlink()
    (out / "exp").mkdir(parents=True, exist_ok=True)
    coll = load_collection(root)
    ctx = Ctx(coll, out)
    head = coll.reg.git.head or "unknown"
    when = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = (f"Built {esc(when)} from git HEAD {esc(head[:12])} (working tree may contain uncommitted artefacts; each "
            f"source's own commit is linked). Rebuild: <code>PYTHONPATH=src python -m observatory.build</code> from "
            f"research/continual_learning. Read-only over artefacts; no fabricated values; planned panels are "
            f"labelled.")
    written = []
    for fname, title, fn in PAGES:
        ctx.page_depth = 0
        body = svg.HATCH_DEFS + fn(ctx)
        (out / fname).write_text(page(ctx, fname, title, body, meta))
        written.append(fname)
    for e in coll.experiments.values():
        ctx.page_depth = 1
        body = svg.HATCH_DEFS + views.experiment_page(ctx, e)
        (out / "exp" / f"{e.slug}.html").write_text(page(ctx, "", e.id, body, meta, h1_html=views.etitle(ctx, e)))
        written.append(f"exp/{e.slug}.html")
    srcs = {p: s.to_json() for p, s in sorted(coll.reg.srcs.items())}
    with open(out / "provenance.json", "w") as f:
        json.dump({"built_utc": when, "git_head": head, "root": "research/continual_learning",
                   "numbers": ctx.prov, "sources": srcs, "warnings": coll.warnings,
                   "experiments": {e.id: sorted(x.path for x in e.sources()) for e in coll.experiments.values()}},
                  f, separators=(",", ":"))
    summary = {"pages": len(written), "charts": len(ctx.charts), "numbers": len(ctx.prov), "sources": len(srcs),
               "experiments": len(coll.experiments), "runs": sum(len(e.runs) for e in coll.experiments.values()),
               "warnings": len(coll.warnings), "seconds": round(time.time() - t0, 1), "out": str(out)}
    if not quiet:
        print(json.dumps(summary))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="research root (default: this checkout)")
    ap.add_argument("--out", default=None, help="output directory (default: observatory/site)")
    a = ap.parse_args(argv)
    build(Path(a.root), Path(a.out) if a.out else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
