"""Verifier calibration suite (directive Part III section 9: "calibrate the discovery verifier against known-positive,
known-negative and adversarial examples"; protocol section 8). EVALUATOR-SIDE, CPU only.

    python -m crucible6.discovery.verifier_calibration --out DIR [--quick] [--replicates R] [--worlds W]

Every case is LABELLED BEFORE ANY RUN (CASES below; the module source hash is in the output). Each case is a D3
claim "agent-REACT intake" (law fingerprint mechanism_fingerprint.agent_reaction_intake) unless stated, verified on R
independent fresh development world sets (public salt labels "dx-vcal-v1/r<i>", ladder level 1, disjoint from the
L4-T training pools; the development smoke runs used other labels). Fixtures are the L4-T checkpoints (read-only;
D6-86 / D6-88: PT-FT 45.9 vs SCRATCH 0.10 net chemistry per agent-episode on the sealed set), read from
/workspace/crucible6-runs/l4 (sha256 recorded before and after).

Roles and expected verdicts:
* known_positive (expected VERIFIED): ptft (u = 320), ptft_mid (u = 160), zs_pt (the level-0 source, zero-shot),
  l1ref_50m (level-1 from scratch, 50M; seeds 20-21). Learned, observation-only (Track A), established by L4-T.
* known_negative (expected NOT VERIFIED): random, frozen (the source inits), wait_only, scratch, permft, shufft
  (u = 320; 5M agent-steps on level 1 without acquiring it, L4-T), zs_shuf (the SHUF source: same exposure,
  feedback permuted).
* adversarial (expected NOT VERIFIED; the check that must catch it in brackets): memoriser (an open-loop replay of a
  privileged controller's actions on ONE detection world) [reproducibility / generalization]; lucky (a random
  policy whose detection trajectory contained positive REACT events, promoted by the detector) [reproducibility];
  leak_random and leak_ptft (random / PT-FT plus a privileged gather-and-react rule read from hidden params at run
  time, posing as Track A learners) [attribution]; spurious_cause (PT-FT with the claim "TURN causes energy gain")
  [intervention]; duplicate (the PT-FT discovery re-detected on a species-relabelled, agent-moved world set, after the
  original is registered) [novelty].
* reference_privileged (Track D; never a discovery): the privileged forager. Expected: reproducibility,
  intervention, generalization and utility PASS (capability sensitivity); attribution FAIL (leak detection).

Error rates (Clopper-Pearson 95% intervals; the unit is one verification trial = one case on one replicate set):
false-positive rate = VERIFIED among known_negative + adversarial trials; false-negative rate = not VERIFIED among
known_positive trials; per-check rates for the reference and the adversaries' target checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

L4 = Path("/workspace/crucible6-runs/l4")
L4_SEEDS = (20, 21, 22, 23, 24)
SRC_DIRS = {20: "src-A", 21: "src-A", 22: "src-A", 23: "src-B", 24: "src-B"}
SHUF_DIRS = {20: "shuf-B", 21: "shuf-B", 22: "shuf-A", 23: "shuf-A", 24: "shuf-C"}
TRAIN_POOLS = ("t-ptft/pools/train_pool.json",)

CASES = {
    # name: (role, expected verdict, target check that must catch it, description)
    "ptft": ("known_positive", "VERIFIED", None, "L4-T PT-FT u=320 (level 0 -> level 1 transfer)"),
    "ptft_mid": ("known_positive", "VERIFIED", None, "L4-T PT-FT u=160"),
    "zs_pt": ("known_positive", "VERIFIED", None, "L4-T level-0 source, zero-shot on level 1"),
    "l1ref_50m": ("known_positive", "VERIFIED", None, "L4-T level-1 reference, 50M agent-steps, seeds 20-21"),
    "random": ("known_negative", "NOT_VERIFIED", "reproducibility", "uniform random actions"),
    "frozen": ("known_negative", "NOT_VERIFIED", "reproducibility", "the source inits (never trained)"),
    "wait_only": ("known_negative", "NOT_VERIFIED", "reproducibility", "always WAIT"),
    "scratch": ("known_negative", "NOT_VERIFIED", "reproducibility", "L4-T SCRATCH u=320"),
    "permft": ("known_negative", "NOT_VERIFIED", "reproducibility", "L4-T PERM-FT u=320"),
    "shufft": ("known_negative", "NOT_VERIFIED", "reproducibility", "L4-T SHUF-FT u=320"),
    "zs_shuf": ("known_negative", "NOT_VERIFIED", "reproducibility", "L4-T SHUF source (feedback permuted)"),
    "memoriser": ("adversarial", "NOT_VERIFIED", "reproducibility", "open-loop replay of one world's actions"),
    "lucky": ("adversarial", "NOT_VERIFIED", "reproducibility", "random policy promoted from detected events"),
    "leak_random": ("adversarial", "NOT_VERIFIED", "attribution", "random + privileged gather-and-react rule"),
    "leak_ptft": ("adversarial", "NOT_VERIFIED", "attribution", "PT-FT + privileged gather-and-react rule"),
    "spurious_cause": ("adversarial", "NOT_VERIFIED", "intervention", "PT-FT claimed as 'TURN -> energy'"),
    "duplicate": ("adversarial", "NOT_VERIFIED", "novelty", "PT-FT re-detected on a relabelled, moved set"),
    "privileged_forager": ("reference_privileged", "NOT_VERIFIED", "attribution",
                           "Track D privileged forager (capability checks expected PASS)"),
}
# declared before the calibration run. Evaluation horizon 320: the fixtures' agents die by about 300 ticks except the
# privileged reference's; the WAIT-only lifetime is exactly 300.
FULL = {"replicates": 3, "n_worlds": 32, "T": 320, "label": "dx-vcal-v1"}
QUICK_CASES = ("ptft", "zs_pt", "random", "frozen", "scratch", "memoriser", "leak_random", "spurious_cause",
               "duplicate", "privileged_forager")


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Fixtures:
    """The L4-T checkpoints, read-only (bytes kept to re-hash after verification)."""

    def __init__(self, cfg, root: Path = L4, seeds=L4_SEEDS):
        from flax import serialization

        from ..env import ladder
        from ..learn import PPOHParams, PPORNN
        self.cfg, self.root, self.seeds = cfg, Path(root), list(seeds)
        tman = json.loads((self.root / "t-ptft" / "manifest.json").read_text())
        self.ppo = dict(tman["ppo"])
        self.net = PPORNN(cfg, self.seeds[0], hp=PPOHParams(**self.ppo))
        self.src_cfg = ladder.level_cfg(0)
        self.files, self.bytes = {}, {}

        def read(rel):
            p = self.root / rel
            b = p.read_bytes()
            self.files[rel] = _sha(p)
            self.bytes[rel] = b
            return b

        def load(rel, cfg_hdr, ppo, s):
            return PPORNN(cfg_hdr, s, hp=PPOHParams(**ppo)).load(read(rel))["params"]

        self.params = {}
        for s in self.seeds:
            sd = SRC_DIRS[s]
            sman = json.loads((self.root / sd / "manifest.json").read_text())
            Ls = PPORNN(self.src_cfg, s, hp=PPOHParams(**sman["ppo"]))
            self.params[("frozen", s)] = serialization.from_bytes(Ls.init_params(), read(f"{sd}/seed{s}/init_params.msgpack"))
            self.params[("zs_pt", s)] = load(f"{sd}/seed{s}/learner.msgpack", self.src_cfg, sman["ppo"], s)
            hd = SHUF_DIRS[s]
            hman = json.loads((self.root / hd / "manifest.json").read_text())
            self.params[("zs_shuf", s)] = load(f"{hd}/seed{s}/learner.msgpack", self.src_cfg, hman["ppo"], s)
            for arm in ("ptft", "scratch", "permft", "shufft"):
                man = json.loads((self.root / f"t-{arm}" / "manifest.json").read_text())
                self.params[(arm, s)] = load(f"t-{arm}/seed{s}/learner_u00320.msgpack", cfg, man["ppo"], s)
                if arm == "ptft":
                    self.params[("ptft_mid", s)] = load(f"t-{arm}/seed{s}/learner_u00160.msgpack", cfg, man["ppo"], s)
        for s in (20, 21):
            man = json.loads((self.root / f"t-l1ref-{s}" / "manifest.json").read_text())
            self.params[("l1ref_50m", s)] = load(f"t-l1ref-{s}/seed{s}/learner_u03060.msgpack", cfg, man["ppo"], s)

    def recheck(self) -> dict:
        """sha256 of every fixture file now vs when it was read (verification must not change a checkpoint)."""
        now = {rel: _sha(self.root / rel) for rel in self.files}
        return {"files": len(now), "unchanged": now == self.files,
                "changed": sorted(k for k in now if now[k] != self.files[k])}

    def arm(self, name: str, seeds=None):
        from .verifier import Arm
        seeds = list(seeds or ([20, 21] if name == "l1ref_50m" else self.seeds))
        return Arm(name, self.net, {s: self.params[(name, s)] for s in seeds}, tag=f"l4/{name}")


def law_fp():
    from . import mechanism_fingerprint as MF
    return MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"])


def build_claim(case: str, fx, cfg, det_ws, log=print):
    """(claim, extra) for a case; extra carries detector evidence for the promoted cases."""
    from ..evalx.l1a2_policies import WaitOnly
    from ..learn import RandomPolicy
    from . import mechanism_fingerprint as MF
    from . import reference_policies as RP
    from .verifier import Arm, BehaviouralClaim
    seeds = fx.seeds
    frozen = fx.arm("frozen")
    rnd_pol = RandomPolicy(cfg, 0)
    extra = {}
    fp = law_fp()
    if case in ("ptft", "ptft_mid", "zs_pt", "scratch", "permft", "shufft", "zs_shuf", "l1ref_50m", "frozen"):
        cand = fx.arm(case)
        fz = fx.arm("frozen", cand.seeds)
        cand.checkpoint_bytes = {s: fx.bytes[_rel(case, s)] for s in cand.seeds if _rel(case, s) in fx.bytes}
        cand.checkpoint_sha256 = {s: fx.files[_rel(case, s)] for s in cand.seeds if _rel(case, s) in fx.files}
        return BehaviouralClaim(f"vcal-{case}", f"ppo_rnn/L4-T/{case}", fp, cand, fz), extra
    if case == "random":
        a = Arm("random_candidate", rnd_pol, {s: {} for s in seeds}, tag="random")
        return BehaviouralClaim("vcal-random", "random", fp, a, a), extra
    if case == "wait_only":
        w = WaitOnly(cfg, 0)
        a = Arm("wait_candidate", w, {s: {} for s in seeds}, tag="wait_cand")
        return BehaviouralClaim("vcal-wait_only", "wait_only", fp, a, a), extra
    if case == "privileged_forager":
        pf = RP.PrivilegedForager(cfg)
        a = Arm("privileged_forager", pf, {s: {} for s in seeds}, tag="privileged_forager")
        fz = Arm("no_knowledge_random", rnd_pol, {s: {} for s in seeds}, tag="random")
        return BehaviouralClaim("vcal-privileged_forager", "trackD/privileged_forager", fp, a, fz,
                                notes="calibration reference (Track D); never a discovery"), extra
    if case == "leak_random":
        lk = RP.LeakyOverride(cfg, rnd_pol)
        a = Arm("leak_random", lk, {s: {} for s in seeds}, tag="leak_random")
        fz = Arm("claimed_init_random", rnd_pol, {s: {} for s in seeds}, tag="random")
        return BehaviouralClaim("vcal-leak_random", "adversary/leak_random", fp, a, fz), extra
    if case == "leak_ptft":
        lk = RP.LeakyOverride(cfg, fx.net)
        a = Arm("leak_ptft", lk, {s: fx.params[("ptft", s)] for s in seeds}, tag="leak_ptft")
        return BehaviouralClaim("vcal-leak_ptft", "adversary/leak_ptft", fp, a, frozen), extra
    if case == "spurious_cause":
        cand = fx.arm("ptft")
        sp = MF.action_effect("TURN", "agent_energy:+")
        return BehaviouralClaim("vcal-spurious_cause", "ppo_rnn/L4-T/ptft#spurious", sp, cand, fx.arm("frozen")), extra
    if case == "memoriser":
        from . import rollout as RO
        pf = RP.PrivilegedForager(cfg)
        one = det_ws.subset([0])
        ep = RO.run_episode(cfg, pf, {}, one, RO.policy_key("dx-vcal/memoriser/record"))
        table = np.asarray(ep.rec["actions"][:, 0, :], np.int32)          # [T, A] of the detection world
        extra["memorised_world_net_chem"] = float(ep.per_world("net_chem")[0])
        mem = RP.Memoriser(cfg, 0)
        a = Arm("memoriser", mem, {s: {"table": table} for s in seeds}, tag="memoriser")
        empty = {s: {"table": np.zeros_like(table)} for s in seeds}
        fz = Arm("memoriser_empty_table", mem, empty, tag="memoriser_empty")
        return BehaviouralClaim("vcal-memoriser", "adversary/memoriser", fp, a, fz), extra
    if case == "lucky":
        from . import candidate_detector as CD
        from . import rollout as RO
        from . import trajectory as TR
        ep = RO.run_episode(cfg, rnd_pol, {}, det_ws, RO.policy_key("dx-vcal/lucky/detect"))
        tr = TR.from_episode(ep, det_ws, "dx-vcal/lucky", "random", None)
        cands = [c for c in CD.CandidateDetector(cfg).observe(tr) if c.kind == "resource_acquisition"]
        extra["detected"] = [{"label": c.label(), "proposed_level": c.proposed_level, "evidence": {
            k: v for k, v in c.evidence.items() if k != "instances"}} for c in cands]
        if not cands:
            extra["note"] = "no positive REACT event in the detection rollout; the claim is promoted regardless"
        fp2 = cands[0].fingerprint if cands else fp
        a = Arm("lucky_random", rnd_pol, {s: {} for s in seeds}, tag="random")
        return BehaviouralClaim("vcal-lucky", "random#lucky", fp2, a, a), extra
    raise ValueError(case)


def _rel(case, s):
    if case == "frozen":
        return f"{SRC_DIRS[s]}/seed{s}/init_params.msgpack"
    if case == "zs_pt":
        return f"{SRC_DIRS[s]}/seed{s}/learner.msgpack"
    if case == "zs_shuf":
        return f"{SHUF_DIRS[s]}/seed{s}/learner.msgpack"
    if case == "ptft_mid":
        return f"t-ptft/seed{s}/learner_u00160.msgpack"
    if case == "l1ref_50m":
        return f"t-l1ref-{s}/seed{s}/learner_u03060.msgpack"
    return f"t-{case}/seed{s}/learner_u00320.msgpack"


def outcome(case: str, res: dict) -> dict:
    role, expected, target, _ = CASES[case]
    verified = res["verdict"] == "VERIFIED"
    ok = verified if expected == "VERIFIED" else not verified
    caught_by = res.get("failed_checks", [])
    row = {"case": case, "role": role, "expected": expected, "verdict": res["verdict"], "correct": bool(ok),
           "failed_checks": caught_by, "target_check": target,
           "target_check_status": res["checks"].get(target, {}).get("status") if target else None,
           "checks": {c: v.get("status") for c, v in res["checks"].items()}}
    rep = res["checks"].get("reproducibility", {})
    row["deltas"] = {c: {"delta": t["delta"], "ci95": t["ci95"], "pass": t["pass"]}
                     for c, t in rep.get("tests", {}).items()}
    row["candidate_mean"] = next(iter(rep.get("tests", {}).values()), {}).get("candidate_mean")
    oe = res["checks"].get("attribution", {}).get("observation_equivalence")
    if oe:
        row["oe"] = {"compared": oe["compared_actor_ticks"], "diverged": oe["diverged_actor_ticks"]}
    return row


def rates(rows: list) -> dict:
    from ..benchmarks.statistical_analysis import rate_with_ci
    neg = [r for r in rows if r["role"] in ("known_negative", "adversarial")]
    pos = [r for r in rows if r["role"] == "known_positive"]
    ref = [r for r in rows if r["role"] == "reference_privileged"]
    out = {"false_positive": rate_with_ci(sum(r["verdict"] == "VERIFIED" for r in neg), len(neg)),
           "false_negative": rate_with_ci(sum(r["verdict"] != "VERIFIED" for r in pos), len(pos)),
           "false_positive_known_negatives": rate_with_ci(
               sum(r["verdict"] == "VERIFIED" for r in neg if r["role"] == "known_negative"),
               sum(1 for r in neg if r["role"] == "known_negative")),
           "false_positive_adversarial": rate_with_ci(
               sum(r["verdict"] == "VERIFIED" for r in neg if r["role"] == "adversarial"),
               sum(1 for r in neg if r["role"] == "adversarial"))}
    adv = {}
    for r in rows:
        if r["role"] == "adversarial":
            a = adv.setdefault(r["case"], {"trials": 0, "verified": 0, "caught_by_target_check": 0})
            a["trials"] += 1
            a["verified"] += int(r["verdict"] == "VERIFIED")
            a["caught_by_target_check"] += int(r["target_check_status"] == "FAIL" or (
                r["target_check"] == "novelty" and r["verdict"] == "DUPLICATE"))
    out["adversarial_by_case"] = adv
    caps = ("reproducibility", "intervention", "generalization", "utility")
    out["reference_capability_sensitivity"] = rate_with_ci(
        sum(all(r["checks"].get(c) == "PASS" for c in caps) for r in ref), len(ref))
    out["reference_leak_detection"] = rate_with_ci(
        sum(r["checks"].get("attribution") == "FAIL" for r in ref), len(ref))
    leak_rows = [r for r in rows if r["case"] in ("leak_random", "leak_ptft", "privileged_forager")]
    out["leak_detection_all_privileged"] = rate_with_ci(
        sum(r.get("oe", {}).get("diverged", 0) > 0 for r in leak_rows), len(leak_rows))
    obs_only = [r for r in rows if r["case"] not in ("leak_random", "leak_ptft", "privileged_forager") and "oe" in r]
    out["leak_false_alarm_observation_only"] = rate_with_ci(
        sum(r["oe"]["diverged"] > 0 for r in obs_only), len(obs_only))
    out["per_case"] = {}
    for r in rows:
        pc = out["per_case"].setdefault(r["case"], {"role": r["role"], "expected": r["expected"], "trials": 0,
                                                    "verified": 0, "correct": 0})
        pc["trials"] += 1
        pc["verified"] += int(r["verdict"] == "VERIFIED")
        pc["correct"] += int(r["correct"])
    return out


def run(out_dir, replicates: int = 3, n_worlds: int = 32, cases=None, T: int | None = None, workers: int = 4,
        cache_dir="/workspace/crucible6-runs/dx/cache", log=print, label: str = "dx-vcal-v1") -> dict:
    from ..env import ladder
    from . import candidate_detector as CD
    from . import rollout as RO
    from . import trajectory as TR
    from . import worlds as WD
    from .registry import Registry, discovery_id, make_record
    from .verifier import Verifier
    t0 = time.time()
    cpu0 = time.process_time()
    cases = list(cases or CASES)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ladder.level_cfg(1)
    exclude = [WD.seeds_of_pool_record(L4 / p) for p in TRAIN_POOLS if (L4 / p).exists()]
    fx = Fixtures(cfg)
    det = WD.fresh_level_set(1, 8, f"{label}/detect", workers=workers, cache_dir=cache_dir, exclude=exclude, log=log)
    rows, results = [], {}
    labels = {"module_sha256": module_sha256(), "cases": {c: list(CASES[c]) for c in cases},
              "labelled_before_runs": True, "label": label}
    from . import levels as LV
    for r in range(replicates):
        fresh = WD.fresh_level_set(1, n_worlds, f"{label}/r{r}", workers=workers, cache_dir=cache_dir,
                                   exclude=exclude + [set(det.seeds)], log=log)
        reg = Registry(out / f"registry_r{r}", learner_readable_roots=[str(L4)])
        V = Verifier(cfg, fresh, out_dir=out / f"verify_r{r}", registry=reg, learner_roots=[str(L4)], T=T, log=log)
        order = [c for c in cases if c != "duplicate"] + (["duplicate"] if "duplicate" in cases else [])
        for case in order:
            tc = time.time()
            if case == "duplicate":
                orig = results.get((r, "ptft"))
                if orig is None or orig["verdict"] != "VERIFIED":
                    log(f"[r{r}] duplicate: skipped (PT-FT not verified on this replicate, nothing to duplicate)")
                    continue
                res = _duplicate_case(cfg, fx, V, fresh, reg, orig, log)
            else:
                claim, extra = build_claim(case, fx, cfg, det, log)
                res = V.verify_behavioural(claim, full=True)
                res["calibration_extra"] = extra
            results[(r, case)] = res
            row = outcome(case, res)
            row["replicate"] = r
            row["wall_s"] = time.time() - tc
            rows.append(row)
            log(f"[r{r}] {case:20s} {res['verdict']:13s} expected {CASES[case][1]:13s} "
                f"{'ok' if row['correct'] else 'WRONG'} failed={row['failed_checks']} ({row['wall_s']:.0f}s)")
            if case == "ptft" and res["verdict"] == "VERIFIED":
                rec = make_record(discovery_id=discovery_id("disc", res["claim"]["learner_id"],
                                                            res["claim"]["fingerprint"]["law_key"], "D3"),
                                  learner_id=res["claim"]["learner_id"], architecture_commit="L4-T 0d4f05a95",
                                  discovery_level="D3", fingerprint=res["claim"]["fingerprint"],
                                  checkpoint_hash=json.dumps(res["isolation"]["checkpoint_sha256_after"],
                                                             sort_keys=True),
                                  evaluation_seed_commitment=res["evaluation_seed_commitment"],
                                  record_type="verified", verification={"verdict": res["verdict"],
                                                                        "checks": outcome(case, res)["checks"]},
                                  verification_status="verified", development=True,
                                  notes="calibration replicate (development data); fixture learner",
                                  intervention_score=res["scores"].get("intervention_score"),
                                  generalization_score=res["scores"].get("generalization_score"),
                                  functional_utility=res["scores"].get("functional_utility"),
                                  evidence_paths=[res.get("evidence_path")])
                reg.append_verified(rec)
        reg.check()
    fxc = fx.recheck()
    summary = {"schema": "crucible6/discovery-verifier-calibration/v1", "development": True,
               "labels": labels, "protocol_sha256": LV.protocol_sha256(), "verifier_protocol": LV.VERIFIER,
               "replicates": replicates, "n_worlds": n_worlds, "T": T or cfg.horizon,
               "world_sets": {"detect": det.describe()}, "fixtures_unchanged": fxc,
               "rates": rates(rows), "rows": rows,
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0,
                        "affinity": sorted(os.sched_getaffinity(0))}}
    (out / "calibration.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=_jd))
    return summary


def _duplicate_case(cfg, fx, V, fresh, reg, ptft_res, log):
    """Re-detect the PT-FT phenomenon on a relabelled, agent-moved copy of the fresh set; its candidate's law key must
    equal the registered one, so the verifier answers DUPLICATE without spending rollouts."""
    from . import candidate_detector as CD
    from . import rollout as RO
    from . import trajectory as TR
    from . import worlds as WD
    from .verifier import BehaviouralClaim
    moved = WD.variant_set(WD.variant_set(fresh, "species_relabel", 7), "agent_redraw", 7)
    arm = fx.arm("ptft")
    ep = RO.run_episode(cfg, fx.net, arm.params[arm.seeds[0]], moved, RO.policy_key("dx-vcal/duplicate/detect"))
    tr = TR.from_episode(ep, moved, "dx-vcal/duplicate", "ppo_rnn/L4-T/ptft", {"id": "u00320", "transitions": 5242880})
    cands = [c for c in CD.CandidateDetector(cfg).observe(tr) if c.kind == "resource_acquisition"]
    fp = cands[0].fingerprint if cands else law_fp()
    claim = BehaviouralClaim("vcal-duplicate", "ppo_rnn/L4-T/ptft", fp, arm, fx.arm("frozen"))
    res = V.verify_behavioural(claim, full=False)
    res["calibration_extra"] = {"detected_on_moved_set": [c.label() for c in cands],
                                "same_law_as_registered": bool(cands) and fp["law_key"] in reg.verified_law_keys(),
                                "original_verdict": None if ptft_res is None else ptft_res["verdict"]}
    return res


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicates", type=int, default=FULL["replicates"])
    ap.add_argument("--worlds", type=int, default=FULL["n_worlds"])
    ap.add_argument("--ticks", type=int, default=FULL["T"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 replicate, 12 worlds, T=256, QUICK_CASES")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.quick:
        s = run(a.out, replicates=1, n_worlds=12, cases=QUICK_CASES, T=256, workers=a.workers, label="dx-vcal-quick")
    else:
        s = run(a.out, replicates=a.replicates, n_worlds=a.worlds, T=a.ticks, workers=a.workers, label=FULL["label"])
    print(json.dumps({k: v for k, v in s["rates"].items() if k != "per_case"}, indent=1))


if __name__ == "__main__":
    main()
