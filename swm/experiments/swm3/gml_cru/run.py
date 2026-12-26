"""GML-CRU driver (swm3 GML experiment 2/3). See results/swm3/gml_cru/PREREG.md.

    PY=/home/user/carc/venv/bin/python; cd /home/user/agentrs/swm
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py plumbing            # $0: scripted model, every stage
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py pilot               # paid: fresh agent, train-family worlds
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py train --kind exp    # paid: incremental library, 12 worlds
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py train --kind ctrl   # paid: decoupled-data control library
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py eval --n 8          # paid: 5 arms x 4 val families x n seeds
    PYTHONPATH=src $PY experiments/swm3/gml_cru/run.py analyze

Every paid call: claude-haiku-5-5 through the session's GuardedChat, run ids p3x_gml_cru_<run>, group cap $5.00.
Outputs: results/swm3/gml_cru/{pilot,train,eval}/ (count-only records), results/swm3/gml_cru/artifacts/ (schema
libraries and the agents' model programs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm2.gml_cru import experimenter as X  # noqa: E402
from swm2.gml_cru import llm as L  # noqa: E402
from swm2.gml_cru import runner as R  # noqa: E402
from swm2.gml_cru import worlds as W  # noqa: E402
from swm2.gml_cru.agent import EpisodeConfig  # noqa: E402
from swm2.gml_cru.schemas import Library  # noqa: E402

RES = TRACK / "results" / "swm3" / "gml_cru"
ART = RES / "artifacts"

# ---- pre-registered world lists (PREREG.md) -------------------------------------------------------------------------
TRAIN_ORDER = ["abm_wom", "abm_utility", "abm_congestion", "scm_additive", "scm_gate", "scm_delay",
               "scm_additive", "scm_gate", "scm_delay", "abm_congestion", "abm_utility", "abm_wom"]   # rng 20261217
EXTRA_ORDER = TRAIN_ORDER                       # control top-up worlds (only if its library is short), seeds 113..
TRAIN_SEED0, SIBLING_SEED0, PILOT_SEED0 = 100, 500, 900
PILOT_FAMILIES = ["scm_delay", "scm_gate", "abm_utility", "scm_additive", "abm_congestion", "abm_wom"]
EVAL_SEED0 = W.VAL_SEED0 + 7000
EVAL_FAMS = list(W.EVAL_FAMILIES)              # scm_delay_gate, scm_invu, abm_trust_gate, tech_pipeline
K_CHECKPOINTS = (2, 6, 12)
ARMS = ("fresh", "exp2", "exp6", "exp12", "ctrl12")

_lock = threading.Lock()


def train_world_i(i: int) -> tuple[W.World, W.World]:
    fam = (TRAIN_ORDER + EXTRA_ORDER)[(i - 1) % 24]
    return W.train_world(fam, TRAIN_SEED0 + i), W.train_world(fam, SIBLING_SEED0 + i)


def eval_worlds(n: int, offset: int = 0) -> list[W.World]:
    out = []
    for j in range(offset, offset + n):                       # round-robin over families, seed index ascending
        for fam in EVAL_FAMS:
            out.append(W.eval_world(fam, EVAL_SEED0 + j))
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def split_record(rec: dict, out_dir: Path, art_dir: Path) -> dict:
    """Count-only record for results; the programs (agent's code) go to artifacts."""
    rec = R.strip_private(rec)
    progs = rec.pop("versions")
    key = f"{rec['arm']}__{rec['world'].replace('/', '_')}"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{key}.json").write_text(json.dumps({"world": rec["world"], "arm": rec["arm"], "versions": progs,
                                                     "consolidation": rec.get("consolidation")}, indent=1,
                                                    default=float))
    rec["n_versions"] = len(progs)
    for c in rec["calls"]:
        g = c.get("grounding")
        if g:
            c["grounding"] = {"m": g["m"], "n": g["n"], "ranking": g["ranking"]}
    if rec.get("consolidation"):
        cons = rec["consolidation"]
        rec["consolidation"] = {"admitted": cons.get("admitted"), "n_calls": len(cons.get("calls", [])),
                                "verdicts": [c.get("verdict") for c in cons.get("calls", [])],
                                "verify": [c.get("verify") for c in cons.get("calls", [])]}
    return rec


def get_llm(args, run: str):
    if args.scripted:
        return scripted_llm()
    return L.make_llm(run)


# ====================================================================== $0 plumbing
STEP = '''
def fit(history):
    if len(history) < 5:
        return None
    P = {}
    for k in TARGETS:
        X, y = [], []
        for i in range(1, len(history)):
            r, q = history[i], history[i - 1]
            X.append([unit(l, r["settings"][l]) - unit(l, q["settings"][l]) for l in LEVERS])
            y.append(value(r, k) - value(q, k))
        P[k] = lstsq(X, y, ridge=1.0)
    return P

def predict(history, settings, params):
    if params is None:
        return persist(history)
    q = history[-1]
    return {k: value(q, k) + dot(params[k], [unit(l, settings[l]) - unit(l, q["settings"][l]) for l in LEVERS])
            for k in TARGETS}
'''


def scripted_llm():
    def reply(msgs, purpose):
        if purpose.startswith("consolidate"):
            return "NAME: step_response\nROLES: every gauge moves by a fitted gain times the change of each lever.\n" \
                   "```python\n" + STEP + "```"
        if purpose.endswith("_2"):
            return "Here the model uses the first schema if there is one.\n```python\n" \
                   "def fit(history):\n    return M01_fit(history) if 'M01_fit' in globals() else None\n" \
                   "def predict(history, settings, params):\n" \
                   "    return M01_predict(history, settings, params) if params is not None else persist(history)\n```"
        if purpose.endswith("_3"):
            return "no code this time"
        return "A step-response model.\n```python\n" + STEP + "```"
    return L.ScriptedLLM(reply)


def cmd_plumbing(args) -> None:
    args.scripted = True
    out = RES / "plumbing"
    t0 = time.time()
    cfg = EpisodeConfig()
    libs = {"exp": Library("exp"), "ctrl": Library("ctrl")}
    for kind in ("exp", "ctrl"):
        for i in (1, 2):
            w, sib = train_world_i(i)
            rec = R.train_step(i, w, sib, scripted_llm(), libs[kind], cfg, decoupled=(kind == "ctrl"))
            r = split_record(rec, out, out / "artifacts")
            print(f"[plumbing] train {kind} {i} {w.wid}: preq ratio {r['preq']['ratio']:.3f} final_verified "
                  f"{r['final_verified']} admitted {r['consolidation'] and r['consolidation']['admitted']} "
                  f"library {len(libs[kind])}")
    from swm2.gml_cru.schemas import Schema
    for kind in ("exp", "ctrl"):          # make sure the library path is exercised: a plumbing-only schema
        if not len(libs[kind]):
            libs[kind].schemas.append(Schema("M01", f"plumbing_{kind}", "plumbing-only schema (not admitted)",
                                             STEP.replace("ridge=1.0", "ridge=2.0" if kind == "ctrl" else "ridge=1.0"),
                                             "plumbing", 1, {"origin_ratio": 1.0, "sibling_ratio": 1.0}))
    w = W.eval_world(EVAL_FAMS[0], W.VAL_SEED0 + 9001)        # plumbing seed, NOT an evaluation seed
    for arm, lib in (("fresh", None), ("exp2", libs["exp"].upto(2)), ("ctrl12", libs["ctrl"].upto(2))):
        rec = split_record(R.run_world(w, scripted_llm(), lib, arm, cfg), out, out / "artifacts")
        print(f"[plumbing] eval {arm}: preq ratio {rec['preq']['ratio']:.3f} ttt {rec['ticks_to_threshold']} "
              f"control {rec['control']['score']:.3f} calls {[c.get('accepted') for c in rec['calls']]} "
              f"uses {[c.get('uses_schemas') for c in rec['calls']]}")
    print(f"[plumbing] ok in {time.time() - t0:.1f}s, $0")


# ====================================================================== pilot (train families only)
def cmd_pilot(args) -> None:
    out = RES / "pilot"
    done = {r["world"] for r in read_jsonl(out / "records.jsonl")}
    cfg = EpisodeConfig()
    worlds = [W.train_world(f, PILOT_SEED0 + j) for j, f in enumerate(PILOT_FAMILIES[:args.n])]

    def one(w):
        if w.wid in done:
            return
        rec = R.run_world(w, get_llm(args, "pilot"), None, "pilot_fresh", cfg, control=False)
        r = split_record(rec, out, ART / "pilot")
        append_jsonl(out / "records.jsonl", r)
        print(f"[pilot] {w.wid}: preq {r['preq']['ratio']:.3f} probe36 {r['probe']['36']['ratio']:.3f} "
              f"usd {r['cost']['usd']:.4f} tokens {r['cost']['prompt_tokens']}/{r['cost']['completion_tokens']} "
              f"accepted {r['cost']['accepted']}/{r['cost']['n_calls']} {r['wall_s']:.0f}s", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for f in as_completed([ex.submit(one, w) for w in worlds]):
            f.result()


# ====================================================================== training phase
def cmd_train(args) -> None:
    kind = args.kind
    out = RES / "train" / kind
    lib_path = ART / f"library_{kind}.json"
    lib = Library.load(lib_path) if lib_path.exists() else Library(kind)
    recs = read_jsonl(out / "records.jsonl")
    start = len(recs) + 1
    llm = get_llm(args, f"train_{kind}")
    target = args.worlds
    if kind == "ctrl" and args.match:
        exp = Library.load(ART / "library_exp.json")
        need = len(exp.upto(12))
        print(f"[train ctrl] matching the experienced library: {need} schemas")
    i = start
    while True:
        if kind == "ctrl" and args.match:
            if len(lib) >= need or i > 24:
                break
        elif i > target:
            break
        w, sib = train_world_i(i)
        rec = R.train_step(i, w, sib, llm, lib, EpisodeConfig(), decoupled=(kind == "ctrl"))
        lib.save(lib_path)
        r = split_record(rec, out, ART / "train" / kind)
        append_jsonl(out / "records.jsonl", r)
        c = r["consolidation"]
        print(f"[train {kind}] {i} {w.wid}: preq {r['preq']['ratio']:.3f} final {r['final_perf']['ratio']:.3f} "
              f"verified v{r['consolidated_version']} admitted {c and c['admitted']} {c and c['verdicts']} "
              f"library {len(lib)} usd {r['cost']['usd']:.4f} {r['wall_s']:.0f}s", flush=True)
        i += 1
    print(f"[train {kind}] library {len(lib)} schemas after {i - 1} worlds; group spent ${L.group_spent():.4f}"
          if not args.scripted else f"[train {kind}] done")


# ====================================================================== evaluation
def ctrl_matched(n: int) -> Library:
    """The control library length-matched to n schemas (PREREG amendment 3, ``schemas.length_matched``);
    deterministic from library_ctrl.json and written to library_ctrl_matched.json for audit."""
    from swm2.gml_cru.schemas import length_matched
    out = length_matched(Library.load(ART / "library_ctrl.json"), n)
    out.save(ART / "library_ctrl_matched.json")
    return out


def arm_library(arm: str) -> Library | None:
    if arm == "fresh":
        return None
    kind, k = ("exp", int(arm[3:])) if arm.startswith("exp") else ("ctrl", int(arm[4:]))
    if kind == "ctrl":                     # length-matched to the experienced library at the same checkpoint
        n_exp = len(Library.load(ART / "library_exp.json").upto(k))
        return ctrl_matched(n_exp)
    return Library.load(ART / "library_exp.json").upto(k)


def cmd_eval(args) -> None:
    out = RES / args.out
    done = {(r["arm"], r["world"]) for r in read_jsonl(out / "records.jsonl")}
    worlds = eval_worlds(args.n, args.offset)
    libs = {a: arm_library(a) for a in ARMS}
    for a, lib in libs.items():
        print(f"[eval] arm {a}: library {0 if lib is None else len(lib)} schemas")
    jobs = [(w, a) for w in worlds for a in ARMS if (a, w.wid) not in done]
    print(f"[eval] {len(jobs)} episodes to run ({len(done)} done)", flush=True)
    stop = threading.Event()

    def one(w, a):
        if stop.is_set():
            return
        try:
            rec = R.run_world(w, get_llm(args, f"eval_{a}"), libs[a], a, EpisodeConfig())
        except Exception as e:                               # noqa: BLE001
            if L.is_budget_error(e):
                stop.set()
                print(f"[eval] BUDGET STOP: {e}", flush=True)
                return
            traceback.print_exc()
            return
        r = split_record(rec, out, ART / args.out)
        append_jsonl(out / "records.jsonl", r)
        print(f"[eval] {a:7s} {w.wid}: preq {r['preq']['ratio']:.3f} ttt {r['ticks_to_threshold']} "
              f"control {r['control']['score'] if r['control']['score'] is None else round(r['control']['score'], 3)} "
              f"usd {r['cost']['usd']:.4f} uses {r['cost']['uses_schemas']} {r['wall_s']:.0f}s", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for f in as_completed([ex.submit(one, w, a) for w, a in jobs]):
            f.result()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plumbing")
    p.set_defaults(fn=cmd_plumbing)
    p = sub.add_parser("pilot")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--scripted", action="store_true")
    p.set_defaults(fn=cmd_pilot)
    p = sub.add_parser("train")
    p.add_argument("--kind", choices=("exp", "ctrl"), required=True)
    p.add_argument("--worlds", type=int, default=12)
    p.add_argument("--match", action="store_true", help="ctrl: run until the library matches exp12's size (cap 24)")
    p.add_argument("--scripted", action="store_true")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("eval")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="eval")
    p.add_argument("--scripted", action="store_true")
    p.set_defaults(fn=cmd_eval)
    args = ap.parse_args()
    if not getattr(args, "scripted", False) and args.cmd != "plumbing":
        prereg = RES / "PREREG.md"
        if not prereg.exists():
            raise SystemExit("PREREG.md must exist before any paid run")
    args.fn(args)


if __name__ == "__main__":
    main()
