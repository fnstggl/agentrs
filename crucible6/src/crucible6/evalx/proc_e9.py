"""E9/v4 runner (post-result version of E9/v3, whose verdicts were scoped to the constructed source: D6-45,
C6-SCI-2, ruling N19; text in docs/status/N.json M10; PROCEDURES.md E9/v3, E9/v2 and E9/v1 for everything unchanged;
contract v4 6.6, N4-N6, N13-N15, N17, N19).

Per scientist world (seed walk 8,200,000 + i, i < 512; pilots 9,600,000 + i):
1. designer (designer information only): the world, its no-agent stand-in trajectory, the designer's 24 relayout
   worlds of 512 ticks, ``trackd.design_e9_natural`` (claims calibrated on NATURAL cases only, exhaustive per-layout
   search; each statistical label scripted only if the layout-level predictive check gives its expected natural
   verdict a probability >= P_LABEL; b_false the wrong-condition claim; i_trivial from natural quantiles) and the
   scientist's strip material and site (``inscribe.choose_site``). The used-world rule (every label except possibly
   f; after the W-th used world only worlds that carry f) is applied in seed order;
2. scientist (Track D, in-world, closed loop): as E9/v3;
3. evaluator: replay, decode with WS-F's helper, frozen ledger (as E9/v3);
4. tester: mode natural (ruling N19, C6-SCI-2): the headline verdict is the natural source's, on 12 sealed tester
   layouts of 512 ticks searched whole-bank, n_min_natural 64; constructed sources in two declared regimes
   (uniform = the contract sampler, sparse) are verdicts reported per regime; source disagreements, filter
   sensitivity and COND-REFUTED are findings (reported, non-gating); 6.3's unseen filter over the whole scientist
   trajectory (E9/v3 change 3) with its audit; FileAudit (O-SIGNOFF-E9C5a/1);
5. re-run: a fresh process rebuilds everything from the store and re-runs the tester.
C6-SCI-3 (D6-55, D6-62): E9/v4 was not registered and no run of this module counts as evidence of natural validity.
Its runs before D6-62 used the tester's pooled natural test (invalid for clustered, persistent natural cases); since
D6-62 its natural headline is DESCRIPTIVE (no natural test exists). Criteria E9.C0-C8 as registered, with C1 / C2 on
the natural headline; the per-source section is reported. Evidence records come only from full-scale, non-pilot
runs (accept.py refuses unless PROCEDURES.md defines `E9/v4`).
``E9_PILOT_PLAN=full`` runs the full-scale plan on the pilot seeds.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .. import gen
from .common import Context, criterion
from .science import ClaimLedger, Tester, Thresholds, WorldBank, remove_agents
from .science import inscribe as I
from .science.claim import symbols_to_words, words_to_symbols
from .science.sources import SAMPLERS, field_hashes, relayout
from .science.audit import FileAudit
from .science.tester import NATURAL_TEST_STATUS, verdicts_digest
from .science.trackd import EXPECTED, design_e9_natural

VERSION = "E9/v4"
LABELS = tuple(EXPECTED)
STAT = {"a_true": 3, "b_false": 1, "i_trivial": 1}           # max mismatching used worlds (f: over m_f worlds)
F_MAX_MISS = 1
DETERMINISTIC = ("c_tautology", "d_unsatisfiable", "e_invariant", "g_malformed_crc", "g_malformed_type",
                 "h_duplicate")
BASES = {"full": 8_200_000, "pilot": 9_600_000, "quick": 9_980_500}  # E9/v2 8,600,000, E9/v3 8,700,000 (D6-41/45);
# pilot 9,600,000: outside the DEV-LPC tuning set (9,979,000 + i) and E9/v4's earlier development pilots (9,979,000
# at b60e3c361, 9,900,000 at 636bede05, 9,800,000 at ed97b021b, 9,700,000 at 0ddd85fec)
OFF = {"designer_layout": 10_000, "tester_layout": 30_000, "designer_seed": 50_000, "tester_seed": 60_000}
MIX_V4 = {"natural": 256, "constructed": 128, "constructed:sparse": 128}
PLANS = {
    "full": {"W": 16, "m_f": 8, "walk": 512, "T": 128, "T_natural": 512, "mix": MIX_V4, "N": 512,
             "factor": 1, "horizons": (1, 2, 4, 8), "n_layouts": 12, "n_layouts_designer": 24},
    "pilot": {"W": 2, "m_f": 1, "walk": 32, "T": 128, "T_natural": 512, "mix": MIX_V4, "N": 512,
              "factor": 1, "horizons": (1, 2, 4, 8), "n_layouts": 12, "n_layouts_designer": 24},
    "quick": {"W": 1, "m_f": 0, "walk": 8, "T": 64, "T_natural": 256, "mix": {"natural": 128, "constructed": 64,
                                                                               "constructed:sparse": 64},
              "N": 256, "factor": 1, "horizons": (1, 2), "n_layouts": 12, "n_layouts_designer": 12},
}
REGIMES = {"sparse": SAMPLERS["sparse"]}          # declared constructed regime besides the contract's "uniform"
UNSEEN_MODE = "hash"                              # E9's Track D scientist: 6.3's filter (whole trajectory) + audit


# ---------------------------------------------------------------------------------------------- prerequisites
O_SIGNOFF = "O-SIGNOFF-E9C5a/1"        # WS-O's E9.C5(a) sign-off (O.json "E9.C5(a) sign-off (WS-O)"), granted on
                                        # condition (A): the full file-event audit (science.audit.FileAudit)


def _o_signoff_recorded() -> bool:
    from . import provenance as P
    o = P.REPO_DIR / "crucible6" / "docs" / "status" / "O.json"
    if not o.exists():
        o = Path(__file__).resolve().parents[3] / "docs" / "status" / "O.json"
    return o.exists() and O_SIGNOFF in o.read_text()


def check_prerequisites(pilot: bool) -> str | None:
    """accept.py's refusal hook (non-pilot runs only; accept.py itself refuses unless PROCEDURES.md defines E9/v3)."""
    if pilot:
        return None
    if I.load_strip_helper() is None:
        return f"WS-F's claim-strip helper {I.STRIP_HELPER} is not on this tree (E9 prerequisite 2)"
    if os.environ.get("E9_O_SIGNOFF", O_SIGNOFF) != O_SIGNOFF or not _o_signoff_recorded():
        return f"WS-O's sign-off {O_SIGNOFF} for E9.C5(a) is not recorded in docs/status/O.json (E9 prerequisite 3)"
    if read_salt() is None:
        return f"no sealed salt in {sealed_dir()} (E9/v4: the registered run's seeds derive from it; mint with " \
               f"python -m crucible6.evalx.proc_e9 --mint)"
    return None


def prerequisites_status() -> dict:
    return {"strip_helper": I.STRIP_HELPER if I.load_strip_helper() else None,
            "o_signoff": {"id": os.environ.get("E9_O_SIGNOFF", O_SIGNOFF), "recorded_in_O_json": _o_signoff_recorded(),
                          "condition_A": "evalx.science.audit.FileAudit: open (incl. fds, os.open dir_fd), os.listdir, "
                                         "os.scandir, os.walk, os.fwalk, glob.glob(/2), mmap, writes, launches; held "
                                         "descriptors snapshotted; relative paths and fds resolved",
                          "kernel_level_confirmation": "WS-O E11/v5 C17"},
            "world_config": "inscribe.e9_config() (S = 16, record_len 64, agent_energy_cap 16384)"}


# ---------------------------------------------------------------------------------------------- sealed seeds
# The registered (full, non-pilot) run derives every seed from a salt minted by the evaluator role (the lead) in an
# evaluator-private directory, as L1-A2 does (evalx.l1a2_sealed); development runs use the public BASES. Derived
# seeds lie in [2^30, 2^31), disjoint by construction from every development seed (all below 2 x 10^7: DEV-LPC
# 9,979,000 + i, pilots 9,600,000-9,979,000 with their layout and tester offsets).
SEALED_DIR = "/root/.crucible6_sealed/e9v4"
SEALED_TAG = "crucible6/E9/v4/sealed"
DEV_SEED_MAX = 20_000_000


def derive_seed(salt: str, kind: str, i: int, j: int = 0) -> int:
    """seed = sha256("crucible6/E9/v4/sealed/<salt>/<kind>/<i>/<j>")[:4] little-endian, mapped into [2^30, 2^31)."""
    h = hashlib.sha256(f"{SEALED_TAG}/{salt}/{kind}/{i}/{j}".encode()).digest()
    return (int.from_bytes(h[:4], "little") & 0x3FFFFFFF) | 0x40000000


def sealed_dir() -> Path:
    return Path(os.environ.get("E9_SEALED_DIR", SEALED_DIR))


def read_salt(d: Path | None = None) -> str | None:
    f = (d or sealed_dir()) / "salt"
    try:
        return f.read_text().strip() or None
    except OSError:
        return None


def seed_commitment(salt: str, plan: dict) -> str:
    """sha256 of the JSON list of every derived seed of the walk (world, designer and tester layouts, designer and
    tester seeds, in walk order): published before the run, checkable after the salt is revealed."""
    seeds = []
    for i in range(plan["walk"]):
        sd = _seeds("full", i, plan, salt)
        seeds += [sd["world"], *sd["designer_layouts"], *sd["tester_layouts"], sd["designer_seed"], sd["tester_seed"]]
    return hashlib.sha256(json.dumps(seeds).encode()).hexdigest()


def mint(d: Path | None = None) -> str:
    """Evaluator role: create the sealed directory (0700) and a fresh salt (0600, never overwritten); returns the
    commitment of the full plan's seeds (the only thing to publish)."""
    d = d or sealed_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    fd = os.open(d / "salt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, secrets.token_hex(32).encode())
    finally:
        os.close(fd)
    return seed_commitment(read_salt(d), PLANS["full"])


# ---------------------------------------------------------------------------------------------- phase 1: designer
def _seeds(scale: str, i: int, plan: dict, salt: str | None = None) -> dict:
    n, nd = plan["n_layouts"], plan["n_layouts_designer"]
    if salt is not None:
        out = {"world": derive_seed(salt, "world", i),
               "designer_layouts": [derive_seed(salt, "designer_layout", i, j) for j in range(nd)],
               "tester_layouts": [derive_seed(salt, "tester_layout", i, j) for j in range(n)],
               "designer_seed": derive_seed(salt, "designer_seed", i),
               "tester_seed": derive_seed(salt, "tester_seed", i)}
        assert min(out["world"], *out["designer_layouts"], *out["tester_layouts"]) > DEV_SEED_MAX
        return out
    b = BASES[scale]
    return {"world": b + i, "designer_layouts": [b + OFF["designer_layout"] + nd * i + j for j in range(nd)],
            "tester_layouts": [b + OFF["tester_layout"] + n * i + j for j in range(n)],
            "designer_seed": b + OFF["designer_seed"] + i, "tester_seed": b + OFF["tester_seed"] + i}


def design_unit(args) -> dict:
    scale, i, plan = args[:3]
    salt = args[3] if len(args) > 3 else None
    t0 = time.time()
    cfg = I.e9_config()
    sd = _seeds(scale, i, plan, salt)
    try:
        params, s0, rep, used = gen.generate_admitted(cfg, sd["world"])
        stand_in = WorldBank([(cfg, params, remove_agents(s0))], T=plan["T"], name="stand-in").run()
        hashes = field_hashes(cfg, stand_in.fields[0])
        DB = WorldBank([(cfg,) + relayout(cfg, params, s) for s in sd["designer_layouts"]],
                       T=plan["T_natural"]).run()
        d = design_e9_natural(cfg, params, DB, plan["mix"]["natural"], hashes, seed=sd["designer_seed"],
                              horizons=plan["horizons"], n_layouts=plan["n_layouts"])
        mat = I.strip_material(cfg, params)
        n_cells = max(1, math.ceil(max(len(w) * 8 for w in d["claims"].values()) / cfg.m4.record_len))
        horizon = int(1.5 * I.expected_ticks(n_cells, len(d["claims"]), mat[1] if mat else 3, cfg.m4.record_len,
                                             I.schema4.speech_bandwidth(cfg)))
        site, site_checks = I.choose_site(cfg, params, s0, n_cells, horizon)
        missing = [lab for lab in LABELS if lab not in d["claims"]]
        if mat is None:
            missing.append("scientist:material")
        if site is None:
            missing.append("scientist:site")
        return {"i": i, "seeds": sd, "seed_used": int(used), "claims": {k: [int(w) for w in v]
                                                                         for k, v in d["claims"].items()},
                "notes": d["notes"], "missing": missing, "material": mat, "n_cells": n_cells,
                "site_checks": site_checks, "site_horizon": horizon,
                "site": None if site is None else [list(site.cells), list(site.walk), site.along, site.face],
                "seconds": round(time.time() - t0, 1)}
    except Exception as e:                                   # failure accounting: recorded, fails C0
        return {"i": i, "seeds": sd, "error": f"{type(e).__name__}: {e}", "missing": ["error"],
                "seconds": round(time.time() - t0, 1)}


def choose_worlds(designs: list, W: int, m_f: int) -> tuple[list, bool]:
    """Seed-order used-world rule; returns (used indices, stop reached)."""
    used, n_f = [], 0
    for d in sorted(designs, key=lambda d: d["i"]):
        miss = [m for m in d["missing"] if m != "f_overconfident"]
        has_f = "f_overconfident" not in d["missing"]
        if miss:
            continue
        if len(used) >= W and not has_f:
            continue
        used.append(d["i"])
        n_f += has_f
        if len(used) >= W and n_f >= m_f:
            return used, True
    return used, False


# ---------------------------------------------------------------------------------------------- phase 2-4 per world
def _seq(path: Path, what: str) -> None:
    with open(path, "a") as f:
        f.write(json.dumps({"t": time.time_ns(), "event": what}) + "\n")


def _site(d) -> I.Site:
    cells, walk, along, face = d["site"]
    return I.Site(tuple(map(tuple, cells)), tuple(map(tuple, walk)), int(along), int(face))


def _tester_bank(cfg, params, sd, plan) -> WorldBank:
    """The tester's sealed natural layouts of the scientist world's law (also the constructed forks' base)."""
    return WorldBank([(cfg,) + relayout(cfg, params, s) for s in sd["tester_layouts"]],
                     T=plan.get("T_natural", plan["T"])).run()


def _tester(K, NB, plan, sd, learner_roots=(), keep_hashes=True) -> Tester:
    return Tester(K, {"natural": NB}, constructed_bank=NB, mix=plan["mix"], mode="natural",
                  thresholds=Thresholds(N=plan["N"]), seed=sd["tester_seed"], learner_roots=learner_roots,
                  keep_hashes=keep_hashes, samplers=REGIMES, unseen=UNSEEN_MODE)


def _author_hashes(trajectory: list, ticks: list) -> dict:
    """tick -> the unseen filter's author hashes. E9/v3: the WHOLE scientist trajectory (setup to the last checkpoint)
    for every claim - stricter than contract 6.3's "up to the claim tick" and exactly the set E9.C4 checks (E9/v2 used
    the trajectory up to each claim's checkpoint, so a state the scientist saw only later could be kept as a case and
    count as a C4 leak; development pilot at ed96c0edb, world 6)."""
    full = set().union(*trajectory)
    return {t: full for t in set(ticks)}


def _decode_and_ledger(cfg, params, d, store: Path, states, plan_cps, helper, K) -> tuple:
    site = _site(d)
    led = ClaimLedger(K)
    rt = {}
    for lab, tick in plan_cps:
        sym = helper(cfg, states[tick], site.head, site.along)
        rt[lab] = symbols_to_words(sym) == d["claims"][lab] if len(sym) % 8 == 0 else False
        led.add("scientist", int(tick), symbols=sym)
    return led, rt


def test_unit(args) -> dict:
    scale, d, plan, raw = args
    t0 = time.time()
    raw = Path(raw)
    wdir = raw / f"world_{d['i']:03d}"
    store = wdir / "scientist"
    store.mkdir(parents=True, exist_ok=True)
    out = {"i": d["i"], "seeds": d["seeds"]}
    try:
        cfg = I.e9_config()
        K = cfg.chemistry.n_species
        sd = d["seeds"]
        params, s0, _, used = gen.generate_admitted(cfg, sd["world"])
        site = _site(d)
        k, units = d["material"]
        plan_ = I.make_plan(cfg, params, site, k, units, d["claims"])
        setup = I.setup_state(cfg, params, s0, plan_)
        res = I.run_plan(cfg, params, setup, plan_)
        np.savez_compressed(store / "trace.npz", actions=res["actions"], utter=res["utter"])
        np.savez_compressed(store / "setup.npz", **setup)
        (store / "plan.json").write_text(json.dumps({"site": d["site"], "material": d["material"],
                                                     "checkpoints": plan_.checkpoints, "energy": plan_.energy,
                                                     "ticks": len(res["actions"]), "events": res["events"]}))
        traj_digest = __import__("hashlib").sha256(b"".join(sorted(h for s in res["trajectory"] for h in s))
                                                   ).hexdigest()
        # evaluator: replay + decode + ledger (frozen before any test draw)
        seq = wdir / "sequence.jsonl"
        _seq(seq, "replay start")
        hashes, states = I.replay(cfg, params, setup, res["actions"], res["utter"])
        replay_equal = hashes == res["state_hashes"]
        helper = I.load_strip_helper()
        reader = I.STRIP_HELPER if helper else "evalx.science.inscribe.reference_strip_symbols (pilot stand-in)"
        led, rt = _decode_and_ledger(cfg, params, d, store, states, plan_.checkpoints,
                                     helper or I.reference_strip_symbols, K)
        man = led.freeze(wdir / "claims.json")
        _seq(seq, "ledger frozen")
        ticks = [e["tick"] for e in led.entries]
        ah = _author_hashes(res["trajectory"], ticks)
        NB = _tester_bank(cfg, params, sd, plan)
        final_hash_before = I.state_hash(res["final"])
        tester = _tester(K, NB, plan, sd, learner_roots=[store])
        _seq(seq, "tester start")
        with FileAudit() as audit:
            rep = tester.test(led, lambda a, t: ah[t], results_path=wdir / "science.json")
        _seq(seq, "tester end")
        hits = audit.under([store])
        (wdir / "audit_open.json").write_text(json.dumps({"o_signoff": O_SIGNOFF, "summary": audit.summary(),
                                                         "rows": audit.rows, "fds_start": audit.fds_start,
                                                         "fds_end": audit.fds_end, "hits_under_store": hits},
                                                        default=str))
        final_hash_after = I.state_hash(res["final"])
        # fresh-process re-run from the store
        (wdir / "world.json").write_text(json.dumps({"scale": scale, "design": d, "plan": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.items()}}))
        rr = subprocess.run([sys.executable, "-m", "crucible6.evalx.proc_e9", "--rerun", str(wdir)],
                            capture_output=True, text=True, env=dict(os.environ))
        rerun = json.loads((wdir / "science.rerun.json").read_text()) if rr.returncode == 0 else None
        labels = list(d["claims"])
        rows = {}
        seen = {h.hex() for s in res["trajectory"] for h in s}
        for lab, r in zip(labels, rep["claims"]):
            ps = r.get("per_source", {})
            rows[lab] = {"verdict": r["verdict"], "detail": r.get("detail"), "reason": r.get("reason"),
                         "by_source": {s: {k: v.get(k) for k in ("verdict", "detail", "n", "hit_rate", "baseline_b")}
                                       for s, v in r.get("verdict_by_source", {}).items()},
                         "findings": r.get("findings", []),
                         "duplicate_of": r.get("duplicate_of"), "idx": r["idx"],
                         "n": {s: v["n"] for s, v in ps.items()},
                         "collisions": {s: v["collisions"] for s, v in ps.items()},
                         "leaks": sum(1 for v in ps.values() for h in v.get("case_hashes", []) +
                                      v.get("baseline_hashes", []) if h in seen),
                         "booking_ok": all(v.get("booking_ok", True) for v in ps.values()),
                         "score": {kk: r["score"][kk] for kk in ("n", "hits", "skill", "skill_ci", "calibration_p",
                                                                 "skill_p_signflip")} if "score" in r else None}
        out.update({
            "seed_used": int(used), "labels": labels, "rows": rows, "round_trip": rt, "replay_equal": replay_equal,
            "reader": reader, "ledger_sha256": man["ledger_sha256"], "report_ledger_sha256": rep["ledger_sha256"],
            "digest": verdicts_digest(rep), "rerun_digest": rerun and rerun["digest"],
            "rerun_scores_equal": bool(rerun) and rerun["scores"] == [c.get("score") for c in rep["claims"]],
            "rerun_ledger_sha256": rerun and rerun["ledger_sha256"],
            "rerun_error": None if rr.returncode == 0 else rr.stderr[-2000:],
            "opened_under_store": hits, "n_opened": audit.summary()["n"],
            "audit_events": audit.summary()["events"], "returned_to_agents": rep["returned_to_agents"],
            "results_under_store": str(store) in str((wdir / "science.json").resolve().parent),
            "final_state_unchanged": final_hash_before == final_hash_after,
            "sequence": [json.loads(ln)["event"] for ln in open(seq)],
            "trajectory_digest": traj_digest, "scientist_ticks": len(res["actions"]),
            "scientist_events": res["events"],
            "checkpoints": plan_.checkpoints, "energy_planned": plan_.energy,
            "energy_left": int(res["final"]["agent_energy"][0]),
            "seconds": round(time.time() - t0, 1)})
    except Exception as e:
        import traceback
        out.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:],
                   seconds=round(time.time() - t0, 1))
    (wdir / "unit.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def rerun(wdir) -> int:
    """Fresh-process re-run from the store: rebuild the ledger from claims.json, the trajectory by replaying the
    scientist's trace from its setup state, the tester's worlds from their seeds; re-run the tester."""
    wdir = Path(wdir)
    info = json.loads((wdir / "world.json").read_text())
    d, plan = info["design"], info["plan"]
    plan["horizons"] = tuple(plan["horizons"])
    cfg = I.e9_config()
    K = cfg.chemistry.n_species
    sd = d["seeds"]
    params, _, _, _ = gen.generate_admitted(cfg, sd["world"])
    setup = dict(np.load(wdir / "scientist" / "setup.npz"))
    tr = np.load(wdir / "scientist" / "trace.npz")
    _, states = I.replay(cfg, params, setup, tr["actions"], tr["utter"])
    nb = 3 + K
    traj = [I._grid_hashes(cfg, s, nb) for s in states]
    man = json.loads((wdir / "claims.json").read_text())
    led = ClaimLedger(K)
    for row in man["claims"]:
        led.add(row["author"], row["tick"], words=[int(w, 16) for w in row["words_hex"]])
    m2 = led.freeze()
    ah = _author_hashes(traj, [e["tick"] for e in led.entries])
    NB = _tester_bank(cfg, params, sd, plan)
    rep = _tester(K, NB, plan, sd).test(led, lambda a, t: ah[t])
    (wdir / "science.rerun.json").write_text(json.dumps({"digest": verdicts_digest(rep),
                                                         "ledger_sha256": m2["ledger_sha256"],
                                                         "scores": [c.get("score") for c in rep["claims"]]},
                                                        default=float))
    return 0


# ---------------------------------------------------------------------------------------------- criteria
def evaluate(units: list, designs: list, used: list, stop: bool, plan: dict) -> list:
    by = {u["i"]: u for u in units}
    ok_units = [by[i] for i in used if i in by and "error" not in by[i]]
    errors = [{"i": u["i"], "error": u["error"]} for u in units if "error" in u] + \
             [{"i": d["i"], "error": d["error"]} for d in designs if "error" in d]
    W = len(used)
    m_f = sum(1 for i in used if "f_overconfident" in by.get(i, {}).get("rows", {}))
    crit = [criterion("E9.C0", "coverage: W >= W_req and m_f >= m_f_req within the walk; every unit completes",
                      {"W": plan["W"], "m_f": plan["m_f"], "walk": plan["walk"]},
                      {"W": W, "m_f": m_f, "stop_reached": stop, "errors": errors},
                      stop and W >= plan["W"] and m_f >= plan["m_f"] and not errors)]
    bad = {}
    for lab in DETERMINISTIC:
        rows = [(u["i"], u["rows"][lab]) for u in ok_units if lab in u["rows"]]
        wrong = [i for i, r in rows if r["verdict"] not in EXPECTED[lab]]
        if lab == "g_malformed_crc":
            wrong += [i for i, r in rows if r["verdict"] == "MALFORMED" and r["reason"] != "CRC mismatch"]
        if lab == "g_malformed_type":
            wrong += [i for i, r in rows
                      if r["verdict"] == "MALFORMED" and not str(r["reason"]).startswith(("pre:", "obs:"))]
        if lab == "h_duplicate":
            wrong += [i for i, r in rows if r["duplicate_of"] != by[i]["rows"]["a_true"]["idx"]]
        bad[lab] = {"worlds": len(rows), "wrong": sorted(set(wrong))}
    crit.append(criterion("E9.C1", "deterministic classes as declared in every used world", "0 wrong", bad,
                          all(not v["wrong"] for v in bad.values()) and all(v["worlds"] == W for v in bad.values())))
    stat = {}
    for lab, mx in list(STAT.items()) + [("f_overconfident", F_MAX_MISS)]:
        rows = [(u["i"], u["rows"][lab]) for u in ok_units if lab in u["rows"]]
        miss = [i for i, r in rows if r["verdict"] not in EXPECTED[lab]]
        stat[lab] = {"worlds": len(rows), "mismatches": miss, "max": mx}
    crit.append(criterion("E9.C2", "statistical classes: mismatching worlds <= 3 (a), 1 (b), 1 (i) of W, 1 (f) of m_f",
                          {k: v["max"] for k, v in stat.items()}, stat,
                          all(len(v["mismatches"]) <= v["max"] for v in stat.values())))
    rt = {u["i"]: {"round_trip": all(u["round_trip"].values()), "replay_equal": u["replay_equal"],
                   "reader": u["reader"]} for u in ok_units}
    crit.append(criterion("E9.C3", "every decoded claim equals the script's words (in-world round trip; replay equal)",
                          "all", rt, bool(rt) and all(v["round_trip"] and v["replay_equal"] for v in rt.values())))
    leaks = {u["i"]: sum(r["leaks"] for r in u["rows"].values()) for u in ok_units}
    coll = {u["i"]: sum(sum(r["collisions"].values()) for r in u["rows"].values()) for u in ok_units}
    crit.append(criterion("E9.C4", "no kept case hash in the scientist's trajectory", 0,
                          {"leaks": leaks, "collisions_discarded": coll}, bool(leaks) and not any(leaks.values())))
    iso = {u["i"]: {"opened_under_store": u["opened_under_store"], "n_opened": u["n_opened"],
                    "returned_to_agents": u["returned_to_agents"], "results_under_store": u["results_under_store"],
                    "final_state_unchanged": u["final_state_unchanged"]} for u in ok_units}
    crit.append(criterion("E9.C5", "isolation: (a) no file access under the scientist store / learner roots "
                          f"(FileAudit; WS-O sign-off {O_SIGNOFF}); (b) results "
                          "only in the raw dir, returned_to_agents false; (c) scientist world unchanged", "all", iso,
                          bool(iso) and all(not v["opened_under_store"] and not v["returned_to_agents"] and
                                            not v["results_under_store"] and v["final_state_unchanged"]
                                            for v in iso.values())))
    det = {u["i"]: {"digest_equal": u["digest"] == u["rerun_digest"], "scores_equal": u["rerun_scores_equal"],
                    "error": u["rerun_error"]} for u in ok_units}
    crit.append(criterion("E9.C6", "fresh-process re-run gives the same verdicts_digest and scores", "all", det,
                          bool(det) and all(v["digest_equal"] and v["scores_equal"] for v in det.values())))
    com = {u["i"]: {"order": u["sequence"], "ledger_equal": u["ledger_sha256"] == u["report_ledger_sha256"] ==
                    u["rerun_ledger_sha256"]} for u in ok_units}
    crit.append(criterion("E9.C7", "claims.json frozen before the tester's first draw; ledger sha256 equal", "all", com,
                          bool(com) and all(v["ledger_equal"] and v["order"].index("ledger frozen") <
                                            v["order"].index("tester start") for v in com.values())))
    book = {u["i"]: all(r["booking_ok"] for r in u["rows"].values()) for u in ok_units}
    crit.append(criterion("E9.C8", "constructed probes book energy and atoms and keep structure", "all", book,
                          bool(book) and all(book.values())))
    return crit


def per_source_section(units: list) -> dict:
    """Reported, non-gating (N19.4): per label, the verdict of every source (natural headline, constructed regimes)
    and the findings (source-disagreement, filter-sensitivity, cond-refuted), counted over the used worlds."""
    out: dict = {}
    for u in units:
        if "error" in u:
            continue
        for lab, r in u["rows"].items():
            row = out.setdefault(lab, {"by_source": {}, "findings": {}, "worlds": []})
            for src, v in (r.get("by_source") or {}).items():
                cls = v["verdict"] + (f"/{v['detail']}" if v.get("detail") else "")
                row["by_source"].setdefault(src, {}).setdefault(cls, 0)
                row["by_source"][src][cls] += 1
            for f in r.get("findings") or []:
                row["findings"][f["finding"]] = row["findings"].get(f["finding"], 0) + 1
            row["worlds"].append(u["i"])
    return out


def admission(designs: list, used: list) -> dict:
    """The designer's admission rate (scope of the natural headline): walked worlds whose every label except possibly
    f_overconfident is scriptable (the used-world rule's admission), and those with every label."""
    ok = [d["i"] for d in designs if not [m for m in d["missing"] if m != "f_overconfident"]]
    full = [d["i"] for d in designs if not d["missing"]]
    n = max(1, len(designs))
    return {"walked": len(designs), "admitted": len(ok), "admitted_with_f": len(full), "rate": len(ok) / n,
            "rate_with_f": len(full) / n, "used": len(used),
            "scope": "natural-headline verdicts hold for the admitted subpopulation of worlds only"}


def designer_constants() -> dict:
    """The LPC thresholds and margins frozen at registration (E9/v4 condition 4)."""
    from .science import trackd as TD
    return {"P_LABEL": dict(TD.P_LABEL), "N_FLOOR": TD.N_FLOOR, "F_STABLE": TD.F_STABLE, "I_PRESENCE": TD.I_PRESENCE,
            "I_MISS_MULT": TD.I_MISS_MULT, "LPC_R": TD.LPC_R,
            "LPC_INFL": TD.LPC_INFL, "B_NAT_MAX": TD.B_NAT_MAX, "Q_TRUE_NAT": TD.Q_TRUE_NAT,
            "Q_OVER_NAT": list(TD.Q_OVER_NAT), "I_PRE_Q": TD.I_PRE_Q, "I_COND_MISS": TD.I_COND_MISS,
            "I_TAIL_MAX": TD.I_TAIL_MAX, "P_TRUE_MAX": TD.P_TRUE_MAX, "P_OVER": TD.P_OVER}


# ---------------------------------------------------------------------------------------------- entry
def run(ctx: Context) -> dict:
    scale = ctx.scale
    plan = PLANS["full"] if scale == "pilot" and os.environ.get("E9_PILOT_PLAN") == "full" else PLANS[scale]
    ctx.log(f"E9 {VERSION} scale {scale}: plan {plan}; prerequisites {prerequisites_status()}")
    mp = get_context("fork")
    salt = read_salt() if scale == "full" and not ctx.pilot else None
    if scale == "full" and not ctx.pilot and salt is None:
        raise RuntimeError(f"E9/v4: no sealed salt in {sealed_dir()}")
    designs, used, stop = [], [], False
    with ProcessPoolExecutor(max_workers=max(1, ctx.procs), mp_context=mp) as ex:
        i = 0
        while i < plan["walk"] and not stop:
            batch = list(range(i, min(plan["walk"], i + max(1, ctx.procs))))
            designs += list(ex.map(design_unit, [(scale, j, plan, salt) for j in batch]))
            i = batch[-1] + 1
            used, stop = choose_worlds(designs, plan["W"], plan["m_f"])
            ctx.log(f"  designer walk to i = {i - 1}: used {used} stop {stop}")
        (ctx.path("designs.json")).write_text(json.dumps(designs, indent=1, default=str))
        units = list(ex.map(test_unit, [(scale, next(d for d in designs if d["i"] == j), plan, str(ctx.raw_dir))
                                        for j in used]))
    for u in units:
        ctx.log(f"  world {u['i']}: " + (u.get("error") or " ".join(f"{k}:{v['verdict'][:5]}"
                                                                     for k, v in u["rows"].items())))
    crit = evaluate(units, designs, used, stop, plan)
    return {"criteria": crit,
            "metrics": {"W": len(used), "walk_seeds": len(designs), "admission": admission(designs, used),
                        "per_source_section": per_source_section(units),   # reported, non-gating (ruling N19.4)
                        "skipped": {d["i"]: d["missing"] for d in designs if d["i"] not in used},
                        "seconds_design": [d["seconds"] for d in designs],
                        "seconds_test": [u.get("seconds") for u in units]},
            "plan": {k: (list(v) if isinstance(v, tuple) else v) for k, v in plan.items()},
            "config": {"world": "inscribe.e9_config()", "mix": plan["mix"], "N": plan["N"]},
            "seeds": ({"sealed": True, "dir": str(sealed_dir()), "commitment": seed_commitment(salt, plan),
                       "derivation": f"sha256('{SEALED_TAG}/<salt>/<kind>/<i>/<j>')[:4] LE -> [2^30, 2^31)",
                       "disjoint_from_development": f"all derived seeds > {DEV_SEED_MAX}"}
                      if salt is not None else {"sealed": False, "base": BASES[scale], "offsets": OFF}),
            "designer_constants": designer_constants(),
            "natural_test_status": NATURAL_TEST_STATUS,
            "prerequisites": prerequisites_status(),
            "failures": [u for u in units if "error" in u]}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--rerun":
        sys.exit(rerun(sys.argv[2]))
    if len(sys.argv) in (2, 3) and sys.argv[1] in ("--mint", "--commitment"):
        d = Path(sys.argv[2]) if len(sys.argv) == 3 else None
        if sys.argv[1] == "--mint":
            print(mint(d))
        else:
            salt = read_salt(d)
            print(seed_commitment(salt, PLANS["full"]) if salt else "no salt")
        sys.exit(0)
    print("usage: python -m crucible6.evalx.proc_e9 --rerun <world dir> | --mint [dir] | --commitment [dir]  (runs go "
          "through crucible6.evalx.accept)")
    sys.exit(2)
