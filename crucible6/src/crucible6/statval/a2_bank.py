"""Round 2 (docs/STAT_C6SCI3_A2.md section 4): reference banks on Family A v2 under the DISC_D3 v2 heat attribution.
EVALUATOR-SIDE, DEVELOPMENT DATA. A NEW code path: round 1's `statval.bank` is unchanged (its tests still pass).

    python -m crucible6.statval.a2_bank --out DIR --types intake ... [--no-candidates thermal] [--shard i/n]

Differences from round 1's BankBuilder:
* families A2-<type>, block 60000 (val and test-novel, 512 worlds each);
* `DiscVerifier(..., dproto=DISC_D3_V2)`: the stateful heat-attribution detector for every fused rollout (random,
  WAIT-only, replay); controllers read with ``attribution="v2"`` (`caused_heat`), checked equal to
  `ControllerArm.table(..., attribution="v2")`;
* no sitter on natural worlds (B3: a passive policy is credited nothing on heat types under v2, and natural mixing,
  catalysis and intake worlds have no self-firing deposit);
* PASSIVE parts for mixing and catalysis (B4): `disc_variants.passive_set(fresh)`, the random pool on it, and the
  obs_only and sitter controllers on it, with and without the trigger-action ablation;
* candidate-model sources (obs_only on every set, its replay patterns) can be held per type (B6: thermal until WS-DX's
  E2 lands); `finalize` then writes the bank without them and records which parts are pending.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .bank import TYPES, BankBuilder, _save, _write_json, dependency_hashes

A2_BANK = {
    "version": "statval-a2-bank/v1",
    "n_worlds": 512,
    "start": 60000,                      # block 60000-63999 (lead's round-2 brief)
    "random_seeds_fresh": list(range(1000, 1016)),
    "random_seeds_other": list(range(1000, 1008)),
    "wait_seed": 0,
    "replay_patterns": [[0, 0], [1, 0], [0, 1], [1, 1]],
    "sitter_types": [],                  # no sitter on natural A v2 worlds (B3)
    "passive_types": ["mixing", "catalysis"],
    "passive_random_seeds": list(range(1000, 1008)),
    "lab_chunk": 16,
    # R10: candidate-model sources from WS-DX's reference v2 (ControllerArm kind "obs_only_v2", E = 4 episodes per
    # (world, slot)), the reference DX's E2 power runs used for every type
    "ref2_kind": "obs_only_v2",
    "ref2_episodes": 4,
    "ref2_replay_patterns": [[1, 0], [0, 1], [1, 1]],      # pattern 00 = WAIT (identity asserted in every bank)
    "ref2_zero_check_worlds": 16,
}
BLOCK = (60000, 63999)
REF2_ABL_ROLLED = ("mixing", "catalysis")     # proximity attribution: ablated runs are rolled out, not assumed


MAPS_LIMIT = 30000          # vm.max_map_count is 65,530 on this host; each XLA compilation maps about 6 regions


def maps_guard(log=print, limit: int = MAPS_LIMIT) -> int:
    """C6-TEST-2: free XLA's compiled code when the process's memory maps approach the host limit (jitted functions
    still work after jax.clear_caches; they recompile)."""
    try:
        n = sum(1 for _ in open("/proc/self/maps"))
    except OSError:
        return -1
    if n > limit:
        import jax
        jax.clear_caches()
        log(f"[maps] {n} memory maps > {limit}: jax.clear_caches()")
    return n


def disc_d3_v2():
    from ..discovery import disc_verifier as DVR
    if not hasattr(DVR, "DISC_D3_V2"):
        raise RuntimeError("DISC_D3_V2 is not in this code base (needs D6-102)")
    return DVR.DISC_D3_V2, DVR.disc_protocol_sha256(DVR.DISC_D3_V2)


class A2BankBuilder(BankBuilder):
    def __init__(self, out_dir, mtype: str, candidates: bool = True, n_worlds: int | None = None,
                 start: int | None = None, cfg_override: dict | None = None, log=print):
        super().__init__(out_dir, mtype, n_worlds, start, dict(A2_BANK, **(cfg_override or {})), log)
        lo, hi = BLOCK
        st, n = int(self.spec["start"]), int(self.spec["n_worlds"])
        if cfg_override is None and not (lo <= st and st + n - 1 <= hi):
            raise ValueError(f"A v2 banks live in block {lo}-{hi}")
        self.candidates = bool(candidates)
        self.dir = Path(out_dir) / "a2bank" / mtype
        self._passive = None

    @property
    def V(self):
        if self._V is None:
            from ..discovery import disc_metric as DM
            from ..discovery.disc_verifier import DiscVerifier
            t0 = time.time()
            N, st = int(self.spec["n_worlds"]), int(self.spec["start"])
            cache = self.dir / "worldsets.pkl"
            if cache.exists():
                import pickle
                fresh, frec, novel, nrec = pickle.loads(cache.read_bytes())
                if (len(fresh), len(novel), fresh.provenance.get("start"), fresh.provenance.get("family")) != \
                        (N, N, st, f"A2-{self.mtype}"):
                    raise RuntimeError("cached world sets do not match the bank spec")
            else:
                fresh, frec = DM.family_set(f"A2-{self.mtype}", N, "val", start=st)
                novel, nrec = DM.family_set(f"A2-{self.mtype}", N, "test-novel", start=st)
                import pickle
                self.dir.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(cache.name + ".tmp")
                tmp.write_bytes(pickle.dumps((fresh, frec, novel, nrec)))
                os.replace(tmp, cache)
            dproto, _ = disc_d3_v2()
            self._V = DiscVerifier(fresh.cfg, fresh, frec, novel, nrec, dproto=dproto)
            if self._V.attr != "v2":
                raise RuntimeError("the verifier did not take the v2 attribution")
            self.log(f"[a2bank {self.mtype}] sets built ({time.time() - t0:.0f}s)")
        return self._V

    def passive(self):
        """The passive_set variant of the fresh bank, registered with the verifier (records unchanged)."""
        if self._passive is None:
            from ..discovery import disc_variants as DV
            V = self.V
            p, prec = DV.passive_set(V.fresh, V.fresh_records)
            V._sets[p.provenance["set_id"]] = (p, prec)
            self._passive = (p, prec)
        return self._passive

    def _ws(self, which: str):
        if which in ("passive", "passiveabl"):
            return self.passive()
        return super()._ws(which)

    # ------------------------------------------------------------------------------------------------ parts
    def control_parts(self) -> list:
        p = ["sets"] + [f"rnd_fresh_{s}" for s in self.spec["random_seeds_fresh"]]
        for w in ("abl", "ko", "novel", "nuis"):
            p += [f"rnd_{w}_{s}" for s in self.spec["random_seeds_other"]]
        return p + [f"wait_{w}" for w in ("fresh", "novel", "nuis")] + ["lab"]

    def candidate_parts(self) -> list:
        return [f"obs_{w}" for w in ("fresh", "abl", "ko", "novel", "nuis")] + ["replay_obs"]

    def passive_parts(self) -> list:
        if self.mtype not in self.spec["passive_types"]:
            return []
        return ([f"rnd_passive_{s}" for s in self.spec["passive_random_seeds"]]
                + ["obs_passive", "obs_passiveabl", "sit_passive", "sit_passiveabl"])

    def ref2_parts(self) -> list:
        p = [f"ov2_{w}" for w in ("fresh", "novel", "nuis")] + ["replay_ov2", "ov2_zero_check"]
        if self.mtype in REF2_ABL_ROLLED:
            p.append("ov2_abl")
        return p

    def parts(self) -> list:
        return self.control_parts() + (self.candidate_parts() if self.candidates else []) + self.passive_parts()

    def run_ref2(self, deadline: float | None = None, shard: str = "0/1") -> bool:
        """R10: build the reference-v2 candidate-source parts (the old parts are kept unchanged)."""
        saved = self.parts
        self.parts = self.ref2_parts
        try:
            return self.run(deadline, shard)
        finally:
            self.parts = saved

    def _compute(self, part: str) -> dict:
        out = self._compute_part(part)
        maps_guard(self.log)
        return out

    def _compute_part(self, part: str) -> dict:
        if part.startswith("ov2_") and part != "ov2_zero_check":
            return {"caused": self._ref2(part.split("_", 1)[1])}
        if part == "replay_ov2":
            return self._replay_ref2()
        if part == "ov2_zero_check":
            return self._ref2_zero_check()
        if part == "sets":
            out = super()._compute(part)
            meta = json.loads(str(out["meta"]))
            _, sha = disc_d3_v2()
            meta.update({"family": f"A2-{self.mtype}", "disc_protocol_sha256": sha, "attribution": self.V.attr,
                         "heat_window": getattr(self.V.det, "heat_window", None)})
            return {"meta": np.asarray(json.dumps(meta, sort_keys=True, default=str))}
        if part.startswith("rnd_passive_"):
            return {"caused": self._random_on("passive", int(part.rsplit("_", 1)[1]))}
        if part.startswith("sit_") or part in ("obs_passive", "obs_passiveabl"):
            kind = "sitter" if part.startswith("sit_") else "obs_only"
            return {"caused": self._controller(kind, part.split("_", 1)[1])}
        return super()._compute(part)

    def _random_on(self, which: str, seed: int) -> np.ndarray:
        """The random pool on a registered variant set (no pairing)."""
        from ..discovery.verifier import Arm
        from ..learn import RandomPolicy
        V = self.V
        if not hasattr(self, "_rnd"):
            self._rnd = RandomPolicy(V.cfg, 0)
        ws, _ = self._ws(which)
        arm = Arm("random", self._rnd, {seed: {}}, tag="random")
        E, N, A = V.E, len(ws), V.cfg.n_agents
        ep = V.episode(arm, seed, V._tile(ws, E))
        caused = np.asarray(ep.totals()["caused"]).reshape(E, N, A).astype(np.uint8)
        if not np.allclose(V.table(arm, ws)[0], caused.mean(axis=(0, 2))):
            raise RuntimeError("per-episode extraction differs from DiscVerifier.table")
        self.checks[f"rnd_{which}_{seed}_equals_table"] = True
        return np.transpose(caused, (1, 0, 2))

    def _controller(self, kind: str, which: str) -> np.ndarray:
        from ..discovery import disc_metric as DM
        V = self.V
        ws, recs = self._ws(which)
        arm = DM.ControllerArm(kind, kind, seeds=[0])
        if which in ("abl", "passiveabl"):
            arm = arm.with_action_map(V.amap)
        caused = np.asarray([[e["caused_heat"] for e in w] for w in arm.episodes(ws, recs)], np.uint8)
        if not np.allclose(arm.table(ws, recs, attribution="v2")[0], caused.mean(1)):
            raise RuntimeError("controller extraction differs from ControllerArm.table(attribution='v2')")
        return caused

    # ------------------------------------------------------------------------------------------------ R10: ref v2
    def _ref2_arm(self, action_map=None):
        from ..discovery import disc_metric as DM
        arm = DM.ControllerArm("ref2", self.spec["ref2_kind"], seeds=[0],
                               episodes_per_world=int(self.spec["ref2_episodes"]))
        return arm if action_map is None else arm.with_action_map(action_map)

    def _ref2(self, which: str) -> np.ndarray:
        """[N, A, E] caused flags (v2 attribution) of reference v2's E episodes per (world, slot)."""
        V = self.V
        ws, recs = self._ws(which)
        arm = self._ref2_arm(V.amap if which == "abl" else None)
        E, A = arm.E, V.cfg.n_agents
        flat = np.asarray([[e["caused_heat"] for e in w] for w in arm.episodes(ws, recs)], np.uint8)   # [N, A * E]
        if not np.allclose(arm.table(ws, recs, attribution="v2")[0], flat.mean(1)):
            raise RuntimeError("reference-v2 extraction differs from ControllerArm.table(attribution='v2')")
        return flat.reshape(len(ws), A, E)

    def _replay_ref2(self) -> dict:
        """The contingency-shuffled replay of reference v2's slot runs by slot pattern, E = 4 copies (copy e replays
        the source's episode e, as DiscVerifier.replay_arm builds it for E > 1 controllers): [3, N, E, A]."""
        from ..discovery import disc_metric as DM
        from ..discovery.reference_policies import derangement
        V = self.V
        ws = V.fresh
        sid = ws.provenance["set_id"]
        src = derangement(len(ws), int.from_bytes(hashlib.sha256(f"{sid}/derangement".encode()).digest()[:4],
                                                  "little"))
        kind, E = self.spec["ref2_kind"], int(self.spec["ref2_episodes"])
        out = []
        for pat in self.spec["ref2_replay_patterns"]:
            class PatternArm(DM.ControllerArm):
                def mask(self, ws_, seed, _p=np.repeat(np.asarray(pat, bool), E)):
                    return np.tile(_p, (len(ws_), 1))
            arm = V.replay_arm(PatternArm(f"ref2-pattern-{pat[0]}{pat[1]}", kind, seeds=[0], episodes_per_world=E),
                               ws)
            ep = V.episode(arm, 0, V._tile(ws, V._E(arm)))
            caused = np.asarray(ep.totals()["caused"]).reshape(V._E(arm), len(ws), V.cfg.n_agents).astype(np.uint8)
            out.append(np.transpose(caused, (1, 0, 2)))                                           # [N, E, A]
            V._ep.clear()
        return {"caused": np.stack(out), "src": np.asarray(src, np.int64),
                "patterns": np.asarray(self.spec["ref2_replay_patterns"], np.int64)}

    def _ref2_zero_check(self) -> dict:
        """Zero BY CONSTRUCTION, checked on the first worlds of the bank: reference v2 on the cause-knockout worlds
        (the law's reaction needs the removed species) and, for intake / thermal / ignition, under the trigger-action
        ablation (intake credits only the agent's own REACT; v2 heat attribution credits only a cell the agent
        APPLY_HEATed). Raises if any is non-zero."""
        from ..discovery import disc_variants as DV
        V = self.V
        k = int(self.spec["ref2_zero_check_worlds"])
        idx = list(range(min(k, len(V.fresh))))
        sub, recs = V.fresh.subset(idx), [V.fresh_records[i] for i in idx]
        ko, korecs = DV.knockout_set(sub, recs)
        cause = DV.CAUSE_ROLE[self.mtype]
        for s0, rec in zip(ko.states, korecs):
            c = int(rec["roles"][cause])
            if int(np.asarray(s0["cell_matter"])[..., c].sum()) or int(np.asarray(s0["agent_carry"])[..., c].sum()):
                raise RuntimeError("knockout worlds still hold the cause species")
        res = {"ko": self._ref2_arm().table(ko, korecs, attribution="v2")}
        if self.mtype not in REF2_ABL_ROLLED:
            res["abl"] = self._ref2_arm(V.amap).table(sub, recs, attribution="v2")
        for k_, t in res.items():
            if float(np.asarray(t).max()) != 0.0:
                raise RuntimeError(f"reference v2 {k_} is not zero on the check worlds")
        return {"checked_worlds": np.asarray(len(idx)), **{f"{k_}_max": np.asarray(float(np.asarray(t).max()))
                                                           for k_, t in res.items()}}

    def finalize_ref2(self) -> Path:
        """Add the reference-v2 arrays (O2, OA2, OK2, OU2, OV2: [N, A, E]; P2: [4, N, E, A]) to bank_<type>.npz and
        its manifest; the earlier arrays are kept unchanged."""
        missing = [p for p in self.ref2_parts() if not self.path(p).exists()]
        if missing:
            raise RuntimeError(f"A2 bank {self.mtype}: reference-v2 parts missing: {missing}")
        out = self.dir.parent / f"bank_{self.mtype}.npz"
        z = dict(np.load(out))
        ld = {p: np.load(self.path(p)) for p in self.ref2_parts()}
        O2 = ld["ov2_fresh"]["caused"]
        zeros = np.zeros_like(O2)
        b = {"O2": O2, "OV2": ld["ov2_novel"]["caused"], "OU2": ld["ov2_nuis"]["caused"], "OK2": zeros,
             "OA2": ld["ov2_abl"]["caused"] if "ov2_abl" in ld else zeros}
        P = ld["replay_ov2"]["caused"]                                                        # [3, N, E, A]
        if not np.array_equal(ld["replay_ov2"]["src"], z["src"] if "src" in z else ld["replay_ov2"]["src"]):
            raise RuntimeError("replay derangement differs")
        wt = np.repeat(np.asarray(z["WT"])[:, None, :], P.shape[2], axis=1)                  # pattern 00 = WAIT
        b["P2"] = np.concatenate([wt[None], P], 0)
        b["src2"] = ld["replay_ov2"]["src"]
        man = json.loads(str(z["meta"]))
        f = lambda a: float(np.asarray(a, np.float64).mean())          # noqa: E731
        man["ref2"] = {"amendment": "R10", "kind": self.spec["ref2_kind"], "episodes": int(self.spec["ref2_episodes"]),
                       "by_construction_zero": ["OK2"] + ([] if "ov2_abl" in ld else ["OA2"]),
                       "zero_check": {k: float(v) for k, v in ld["ov2_zero_check"].items() if k != "_cost"},
                       "pattern_00": "WAIT (replay of nothing; identity asserted in every round-1 and round-2 bank)",
                       "summary": {"obs_only_v2": f(b["O2"]), "obs_only_v2_novel": f(b["OV2"]),
                                   "obs_only_v2_nuisance": f(b["OU2"]), "obs_only_v2_ablated": f(b["OA2"]),
                                   "replay_patterns": [f(x) for x in b["P2"]]},
                       "cost_cpu_s_main_process": float(sum(float(ld[p]["_cost"][1]) for p in ld)),
                       "dependency_sha256": dependency_hashes()}
        z.update(b)
        z["meta"] = np.asarray(json.dumps(man, sort_keys=True, default=str))
        _save(out, **z)
        _write_json(self.dir.parent / f"bank_{self.mtype}.manifest.json", man)
        return out

    # ------------------------------------------------------------------------------------------------ finalize
    def finalize(self) -> Path:
        """bank_<type>.npz under a2bank/ with every part that exists; the manifest lists pending candidate parts."""
        missing_ctrl = [p for p in self.control_parts() + self.passive_parts() if not self.path(p).exists()]
        if missing_ctrl:
            raise RuntimeError(f"A2 bank {self.mtype}: control/passive parts missing: {missing_ctrl[:5]}")
        have_cand = all(self.path(p).exists() for p in self.candidate_parts())
        names = self.control_parts() + self.passive_parts() + (self.candidate_parts() if have_cand else [])
        ld = {p: np.load(self.path(p)) for p in names}
        sf, so = self.spec["random_seeds_fresh"], self.spec["random_seeds_other"]
        cat = lambda which, seeds: np.concatenate([ld[f"rnd_{which}_{s}"]["caused"] for s in seeds], 1)  # noqa: E731
        b = {"R": cat("fresh", sf), "RA": cat("abl", so), "RK": cat("ko", so), "RV": cat("novel", so),
             "RU": cat("nuis", so), "WT": ld["wait_fresh"]["caused"], "WTV": ld["wait_novel"]["caused"],
             "WTU": ld["wait_nuis"]["caused"], "LAB": ld["lab"]["lab"]}
        if have_cand:
            b.update({"O": ld["obs_fresh"]["caused"], "OA": ld["obs_abl"]["caused"], "OK": ld["obs_ko"]["caused"],
                      "OU": ld["obs_nuis"]["caused"], "OV": ld["obs_novel"]["caused"],
                      "P": ld["replay_obs"]["caused"], "src": ld["replay_obs"]["src"]})
        if self.passive_parts():
            b.update({"RP": cat("passive", self.spec["passive_random_seeds"]),
                      "OP": ld["obs_passive"]["caused"], "OPA": ld["obs_passiveabl"]["caused"],
                      "SP": ld["sit_passive"]["caused"], "SPA": ld["sit_passiveabl"]["caused"]})
        checks = {"paired_pools_are_R_first_seeds": sf[:len(so)] == so, "all_agents_alive_at_t0": True}
        if have_cand:
            checks["replay_pattern_00_equals_wait"] = bool(np.array_equal(b["P"][0], b["WT"]))
            if not checks["replay_pattern_00_equals_wait"]:
                raise RuntimeError("replay pattern 00 differs from WAIT")
        meta = json.loads(str(ld["sets"]["meta"]))
        cost = {p: [float(x) for x in ld[p]["_cost"]] for p in ld}
        f = lambda a: float(np.asarray(a, np.float64).mean())          # noqa: E731
        summary = {"random": f(b["R"]), "random_ablated": f(b["RA"]), "random_knockout": f(b["RK"]),
                   "random_novel": f(b["RV"]), "wait": f(b["WT"]), "wait_worlds_any": f(b["WT"].max(1)),
                   "random_worlds_any": f(b["R"].max((1, 2))), "lab_rates": [f(x) for x in b["LAB"].T]}
        if have_cand:
            summary.update({"obs_only": f(b["O"]), "obs_only_ablated": f(b["OA"]), "obs_only_knockout": f(b["OK"]),
                            "obs_only_novel": f(b["OV"]), "obs_only_nuisance": f(b["OU"]),
                            "replay_patterns": [f(x) for x in b["P"]]})
        if "RP" in b:
            summary.update({"passive_random": f(b["RP"]), "passive_obs_only": f(b["OP"]),
                            "passive_obs_only_ablated": f(b["OPA"]), "passive_sitter": f(b["SP"]),
                            "passive_sitter_ablated": f(b["SPA"])})
        _, sha = disc_d3_v2()
        manifest = {"schema": "crucible6/statval-a2-bank/v1", "development": True, "type": self.mtype,
                    "family": f"A2-{self.mtype}", "spec": self.spec, "sets": meta,
                    "disc_d3_v2_sha256": sha, "dependency_sha256": dependency_hashes(),
                    "candidate_sources": "built" if have_cand else "PENDING (held: B6)",
                    "checks": checks, "cost_wall_s": float(sum(c[0] for c in cost.values())),
                    "cost_cpu_s_main_process": float(sum(c[1] for c in cost.values())),
                    "shapes": {k: list(v.shape) for k, v in b.items()}, "summary": summary}
        out = self.dir.parent / f"bank_{self.mtype}.npz"
        _save(out, meta=np.asarray(json.dumps(manifest, sort_keys=True, default=str)), **b)
        _write_json(self.dir.parent / f"bank_{self.mtype}.manifest.json", manifest)
        return out


def build(out_dir, types=TYPES, hold=(), shard: str = "0/1", deadline=None, n_worlds=None, start=None,
          log=print) -> dict:
    from ..discovery import disc_metric as DM
    disc_d3_v2()
    done = {}
    for t in types:
        B = A2BankBuilder(out_dir, t, candidates=t not in hold, n_worlds=n_worlds, start=start, log=log)
        ok = B.run(deadline, shard)
        done[t] = (str(B.finalize()) if ok and all(B.path(p).exists() for p in B.parts())
                   else ("shard done; other shards pending" if ok else None))
        DM.clear_controller_cache()
        if not ok:
            break
    return done


def build_ref2(out_dir, types=TYPES, shard: str = "0/1", n_worlds=None, log=print) -> dict:
    """R10: reference-v2 candidate sources for the given types; finalize once all their parts exist."""
    from ..discovery import disc_metric as DM
    disc_d3_v2()
    done = {}
    for t in types:
        man = Path(out_dir) / "a2bank" / f"bank_{t}.manifest.json"
        nw = n_worlds or (json.loads(man.read_text())["spec"]["n_worlds"] if man.exists() else None)
        B = A2BankBuilder(out_dir, t, n_worlds=nw, log=log)
        ok = B.run_ref2(None, shard)
        done[t] = (str(B.finalize_ref2()) if ok and all(B.path(p).exists() for p in B.ref2_parts())
                   else "shard done; other shards pending")
        DM.clear_controller_cache()
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.a2_bank")
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", nargs="+", default=list(TYPES))
    ap.add_argument("--hold", nargs="*", default=[], help="types whose candidate-model sources are held (B6)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--n-worlds", type=int, default=None,
                    help="worlds per split (amendment B9: 256 for thermal and ignition, 512 otherwise)")
    ap.add_argument("--ref2", action="store_true", help="R10: build the reference-v2 candidate sources")
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.ref2:
        print(json.dumps(build_ref2(a.out, tuple(a.types), a.shard, a.n_worlds, log=log)))
        return
    dl = None if a.hours is None else time.time() + 3600 * a.hours
    print(json.dumps(build(a.out, tuple(a.types), tuple(a.hold), a.shard, dl, n_worlds=a.n_worlds, log=log)))


if __name__ == "__main__":
    main()

