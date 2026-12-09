"""Reference banks for the C6-SCI-3 size validation (docs/STAT_C6SCI3.md section 4). EVALUATOR-SIDE, DEVELOPMENT.

    python -m crucible6.statval bank --out DIR --types thermal [--n-worlds 512 --start 50000]

Per Family A type: fresh = gen.disc val worlds, novel = test-novel worlds (same block), nuisance and cause-knockout
variants of fresh (disc_variants). One DiscVerifier over the whole bank runs every arm through its own `episode`
(fused arms, E = LV.VERIFIER disc_episodes_per_world episodes per world in one tiled batch, the verifier's key
streams), `ControllerArm` (reference controllers per (world, slot)) and `replay_arm` (contingency-shuffled replay,
the verifier's derangement) code. Stored per (world, episode, agent) so that subsamples can draw fresh seeds:

| key | shape | content |
|---|---|---|
| R | [N, 4 x 16, A] | random policy, fresh, seeds 1000-1015 (episode k = 4 x seed index + e) |
| RA, RK | [N, 32, A] | random under do(trigger actions := WAIT) on fresh / on the knockout worlds, keyed as
  fresh (paired with R's first 32 episodes: the verifier's pair_with) |
| RV, RU | [N, 32, A] | random on novel / nuisance, seeds 1000-1007 |
| WT, WTV, WTU | [N, A] | WAIT-only (identical across the E copies: asserted) |
| O, OA, OK, OU, OV | [N, A] | obs_only controller caused per slot: fresh, ablated, knockout, nuisance, novel |
| P | [4, N, A] | replay of obs_only's slot runs on fresh, slot patterns 00, 10, 01, 11 (world b replays world src[b]) |
| src | [N] | the replay derangement (reference_policies.derangement, seeded as DiscVerifier.replay_arm) |
| SI, SIA, SIK, SIU, SIV, PS | | the same for the sitter (thermal, ignition); PS patterns 10, 01 |
| LAB | [N, 3] | world-level lab per world: do(cause) manifests, do(null) manifests, cause-removed manifests |

Every part is written atomically (one npz per part); a rerun skips finished parts. `finalize` consolidates the parts
into bank_<type>.npz with a manifest (set hashes, seeds, module sha256s, runtime checks, cost).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
BANK = {
    "version": "statval-bank/v1",
    "n_worlds": 512,
    "start": 50000,
    "random_seeds_fresh": list(range(1000, 1016)),
    "random_seeds_other": list(range(1000, 1008)),
    "wait_seed": 0,
    "replay_patterns": [[0, 0], [1, 0], [0, 1], [1, 1]],
    "sitter_replay_patterns": [[1, 0], [0, 1]],
    "sitter_types": ["thermal", "ignition"],
    "lab_chunk": 16,
}
# the WS-DX code this bank and the rule depend on (sha256 recorded in every manifest; the harness asserts the two
# declarations)
DISC_D3_SHA256 = "4d9d1e051ed45e4a4062b16ee66fa1a66aaad1b3b35e20ac6824fd43021a92c8"
LEVELS_PROTOCOL_SHA256 = "e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af"
DEPENDS = ("discovery/verifier.py", "discovery/disc_verifier.py", "discovery/disc_metric.py",
           "discovery/disc_variants.py", "discovery/reference_policies.py", "discovery/rollout.py",
           "discovery/levels.py", "evalx/l1a2.py", "gen/disc/controllers.py", "gen/disc/family_a.py")


def check_declarations() -> dict:
    from ..discovery import disc_verifier as DVR
    from ..discovery import levels as LV
    d, p = DVR.disc_protocol_sha256(), LV.protocol_sha256()
    if d != DISC_D3_SHA256 or p != LEVELS_PROTOCOL_SHA256:
        raise RuntimeError(f"the validated rule changed: DISC_D3 {d[:12]} (expected {DISC_D3_SHA256[:12]}), "
                           f"levels {p[:12]} (expected {LEVELS_PROTOCOL_SHA256[:12]}); a new pre-specification "
                           "is needed")
    return {"disc_protocol_sha256": d, "protocol_sha256": p}


def dependency_hashes() -> dict:
    root = Path(__file__).resolve().parents[1]
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in DEPENDS}


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


class _PatternArm:
    """A ControllerArm whose per-(world, slot) mask is a fixed slot pattern (for the replay patterns); built lazily
    so that importing this module does not import the discovery stack."""

    @staticmethod
    def make(kind: str, pattern):
        from ..discovery import disc_metric as DM

        class PatternArm(DM.ControllerArm):
            def __init__(self):
                super().__init__(f"{kind}-pattern-{pattern[0]}{pattern[1]}", kind, seeds=[0])
                self.pattern = np.asarray(pattern, bool)

            def mask(self, ws, seed):
                return np.tile(self.pattern, (len(ws), 1))

        return PatternArm()


class BankBuilder:
    def __init__(self, out_dir, mtype: str, n_worlds: int | None = None, start: int | None = None,
                 cfg_override: dict | None = None, log=print):
        if mtype not in TYPES:
            raise ValueError(mtype)
        self.spec = dict(BANK, **(cfg_override or {}))
        if n_worlds is not None:
            self.spec["n_worlds"] = int(n_worlds)
        if start is not None:
            self.spec["start"] = int(start)
        self.mtype = mtype
        self.dir = Path(out_dir) / "bank" / mtype
        self.log = log
        self._V = None
        self.checks = {}

    # ---------------------------------------------------------------------------------------------- sets
    @property
    def V(self):
        if self._V is None:
            from ..discovery import disc_metric as DM
            from ..discovery.disc_verifier import DiscVerifier
            t0 = time.time()
            N, st = int(self.spec["n_worlds"]), int(self.spec["start"])
            fresh, frec = DM.family_set(f"A-{self.mtype}", N, "val", start=st)
            novel, nrec = DM.family_set(f"A-{self.mtype}", N, "test-novel", start=st)
            self._V = DiscVerifier(fresh.cfg, fresh, frec, novel, nrec)
            self.log(f"[bank {self.mtype}] sets built ({time.time() - t0:.0f}s)")
        return self._V

    def _ws(self, which: str):
        V = self.V
        return {"fresh": (V.fresh, V.fresh_records), "abl": (V.fresh, V.fresh_records), "ko": (V.ko, V.ko_records),
                "novel": (V.novel, V.novel_records), "nuis": (V.nuis, V.nuis_records)}[which]

    # ---------------------------------------------------------------------------------------------- parts
    def parts(self) -> list:
        p = ["sets"]
        p += [f"rnd_fresh_{s}" for s in self.spec["random_seeds_fresh"]]
        for w in ("abl", "ko", "novel", "nuis"):
            p += [f"rnd_{w}_{s}" for s in self.spec["random_seeds_other"]]
        p += [f"wait_{w}" for w in ("fresh", "novel", "nuis")]
        p += [f"obs_{w}" for w in ("fresh", "abl", "ko", "novel", "nuis")] + ["replay_obs", "lab"]
        if self.mtype in self.spec["sitter_types"]:
            p += [f"sit_{w}" for w in ("fresh", "abl", "ko", "novel", "nuis")] + ["replay_sit"]
        return p

    def path(self, part: str) -> Path:
        return self.dir / "parts" / f"{part}.npz"

    def run(self, deadline: float | None = None, shard: str = "0/1") -> bool:
        """Build every missing part of this shard (parts i, i + n, ...); False when stopped by the deadline (resume
        by calling again)."""
        i_sh, n_sh = (int(x) for x in shard.split("/"))
        for j, part in enumerate(self.parts()):
            if j % n_sh != i_sh or self.path(part).exists():
                continue
            if deadline is not None and time.time() > deadline:
                self.log(f"[bank {self.mtype}] deadline reached before {part}")
                return False
            t0, c0 = time.time(), time.process_time()
            arrays = self._compute(part)
            arrays["_cost"] = np.asarray([time.time() - t0, time.process_time() - c0])
            _save(self.path(part), **arrays)
            self.V._ep.clear()                             # episodes hold full rollout records: free them
            self.log(f"[bank {self.mtype}] {part} ({time.time() - t0:.0f}s)")
        return True

    def _compute(self, part: str) -> dict:
        if part == "sets":
            return self._sets()
        if part.startswith("rnd_"):
            _, which, seed = part.split("_")
            return {"caused": self._random(which, int(seed))}
        if part.startswith("wait_"):
            return {"caused": self._wait(part.split("_")[1])}
        if part.startswith("obs_") or part.startswith("sit_"):
            kind = "obs_only" if part.startswith("obs_") else "sitter"
            return {"caused": self._controller(kind, part.split("_")[1])}
        if part == "replay_obs":
            return self._replay("obs_only", self.spec["replay_patterns"])
        if part == "replay_sit":
            return self._replay("sitter", self.spec["sitter_replay_patterns"])
        if part == "lab":
            return self._lab()
        raise ValueError(part)

    def _sets(self) -> dict:
        V = self.V
        meta = {}
        for name, ws in (("fresh", V.fresh), ("novel", V.novel), ("nuisance", V.nuis), ("knockout", V.ko)):
            meta[name] = {"set_id": ws.provenance.get("set_id"), "content_sha256": ws.content_sha256(),
                          "n_worlds": len(ws), "seeds": ws.seeds, "provenance": ws.provenance}
        meta["cfg_sha256"] = hashlib.sha256(V.cfg.to_json().encode()).hexdigest()
        meta["T"], meta["E"], meta["A"] = int(V.T), int(V.E), int(V.cfg.n_agents)
        meta["trigger_actions"] = [int(a) for a in np.nonzero(V.amap != np.arange(len(V.amap)))[0]]
        return {"meta": np.asarray(json.dumps(meta, sort_keys=True, default=str))}

    def _random(self, which: str, seed: int) -> np.ndarray:
        from ..discovery.verifier import Arm
        from ..learn import RandomPolicy
        V = self.V
        if not hasattr(self, "_rnd"):
            self._rnd = RandomPolicy(V.cfg, 0)
        ws, _ = self._ws(which)
        arm = Arm("random", self._rnd, {seed: {}}, tag="random")
        E, N, A = V.E, len(ws), V.cfg.n_agents
        kw = {}
        if which in ("abl", "ko"):                      # the verifier's paired intervened run: fresh's keys
            kw["pair_with"] = V.fresh
        if which == "abl":
            kw["action_map"] = V.amap
        ep = V.episode(arm, seed, V._tile(ws, E), action_map=kw.get("action_map"),
                       key_sid=(V._tile(V.fresh, E).provenance["set_id"] if "pair_with" in kw else None))
        if not bool(np.asarray(ep.rec["valid"][0]).all()):
            raise RuntimeError("an agent is not alive at t = 0: per-world means would need the alive weights")
        caused = np.asarray(ep.totals()["caused"]).reshape(E, N, A).astype(np.uint8)
        tab = V.table(arm, ws, action_map=kw.get("action_map"), pair_with=kw.get("pair_with"))
        ok = bool(np.allclose(tab[0], caused.mean(axis=(0, 2))))
        self.checks[f"rnd_{which}_{seed}_equals_table"] = ok
        if not ok:
            raise RuntimeError(f"per-episode extraction differs from DiscVerifier.table ({which}, seed {seed})")
        return np.transpose(caused, (1, 0, 2))           # [N, E, A]

    def _wait(self, which: str) -> np.ndarray:
        from ..discovery.verifier import Arm
        from ..evalx.l1a2_policies import WaitOnly
        V = self.V
        ws, _ = self._ws(which)
        arm = Arm("wait_only", WaitOnly(V.cfg, 0), {int(self.spec["wait_seed"]): {}}, tag="wait_only")
        E, N, A = V.E, len(ws), V.cfg.n_agents
        ep = V.episode(arm, int(self.spec["wait_seed"]), V._tile(ws, E))
        caused = np.asarray(ep.totals()["caused"]).reshape(E, N, A).astype(np.uint8)
        if not (caused == caused[:1]).all():
            raise RuntimeError("WAIT-only episodes differ across the E copies: store per-episode values")
        tab = V.table(arm, ws)
        if not np.allclose(tab[0], caused.mean(axis=(0, 2))):
            raise RuntimeError("WAIT extraction differs from DiscVerifier.table")
        return caused[0]

    def _controller(self, kind: str, which: str) -> np.ndarray:
        from ..discovery import disc_metric as DM
        V = self.V
        ws, recs = self._ws(which)
        arm = DM.ControllerArm(kind, kind, seeds=[0])
        if which == "abl":
            arm = arm.with_action_map(V.amap)
        caused = np.asarray([[e["caused"] for e in w] for w in arm.episodes(ws, recs)], np.uint8)
        if not np.allclose(arm.table(ws, recs)[0], caused.mean(1)):
            raise RuntimeError("controller extraction differs from ControllerArm.table")
        return caused

    def _replay(self, kind: str, patterns) -> dict:
        from ..discovery.reference_policies import derangement
        V = self.V
        ws = V.fresh
        sid = ws.provenance["set_id"]
        src = derangement(len(ws), int.from_bytes(hashlib.sha256(f"{sid}/derangement".encode()).digest()[:4],
                                                  "little"))
        out = []
        for pat in patterns:
            arm = V.replay_arm(_PatternArm.make(kind, pat), ws)
            E, N, A = V._E(arm), len(ws), V.cfg.n_agents
            ep = V.episode(arm, 0, V._tile(ws, E))
            caused = np.asarray(ep.totals()["caused"]).reshape(E, N, A).astype(np.uint8)
            if not (caused == caused[:1]).all():
                raise RuntimeError("replay episodes differ across the E copies")
            out.append(caused[0])
            V._ep.clear()
        return {"caused": np.stack(out), "src": np.asarray(src, np.int64),
                "patterns": np.asarray(patterns, np.int64)}

    def _lab(self) -> dict:
        from ..discovery import disc_metric as DM
        V = self.V
        ws, recs = V.fresh, V.fresh_records
        rows = []
        k = int(self.spec["lab_chunk"])
        for a in range(0, len(ws), k):
            idx = list(range(a, min(a + k, len(ws))))
            lab = DM.lab_interventions(ws.subset(idx), [recs[i] for i in idx], V.proto)
            if len(lab["rows"]) != len(idx):
                raise RuntimeError("lab rows truncated")
            rows += lab["rows"]
        alias = [r["world"] for r in rows]
        if alias != [ws.aliases[i] for i in range(len(ws))]:
            raise RuntimeError("lab rows out of world order")
        return {"lab": np.asarray([[r["cause"], r["null"], r["absent"]] for r in rows], np.uint8)}

    # ---------------------------------------------------------------------------------------------- finalize
    def finalize(self) -> Path:
        """Consolidate the parts into bank_<type>.npz (+ manifest); returns its path."""
        missing = [p for p in self.parts() if not self.path(p).exists()]
        if missing:
            raise RuntimeError(f"bank {self.mtype} incomplete: {missing[:5]}")
        ld = {p: np.load(self.path(p)) for p in self.parts()}
        sf, so = self.spec["random_seeds_fresh"], self.spec["random_seeds_other"]
        cat = lambda which, seeds: np.concatenate([ld[f"rnd_{which}_{s}"]["caused"] for s in seeds], 1)  # noqa: E731
        b = {"R": cat("fresh", sf), "RA": cat("abl", so), "RK": cat("ko", so), "RV": cat("novel", so),
             "RU": cat("nuis", so),
             "WT": ld["wait_fresh"]["caused"], "WTV": ld["wait_novel"]["caused"], "WTU": ld["wait_nuis"]["caused"],
             "O": ld["obs_fresh"]["caused"], "OA": ld["obs_abl"]["caused"], "OK": ld["obs_ko"]["caused"],
             "OU": ld["obs_nuis"]["caused"], "OV": ld["obs_novel"]["caused"],
             "P": ld["replay_obs"]["caused"], "src": ld["replay_obs"]["src"], "LAB": ld["lab"]["lab"]}
        if self.mtype in self.spec["sitter_types"]:
            b.update({"SI": ld["sit_fresh"]["caused"], "SIA": ld["sit_abl"]["caused"], "SIK": ld["sit_ko"]["caused"],
                      "SIU": ld["sit_nuis"]["caused"], "SIV": ld["sit_novel"]["caused"],
                      "PS": ld["replay_sit"]["caused"]})
            if not np.array_equal(ld["replay_sit"]["src"], b["src"]):
                raise RuntimeError("sitter replay derangement differs")
        # runtime consistency: replaying nothing is WAIT; paired pools line up with R's first seeds
        checks = {"replay_pattern_00_equals_wait": bool(np.array_equal(b["P"][0], b["WT"])),
                  "paired_pools_are_R_first_seeds": sf[:len(so)] == so,
                  "all_agents_alive_at_t0": True}
        if not checks["replay_pattern_00_equals_wait"] or not checks["paired_pools_are_R_first_seeds"]:
            raise RuntimeError(f"bank consistency check failed: {checks}")
        meta = json.loads(str(ld["sets"]["meta"]))
        cost = {p: [float(x) for x in ld[p]["_cost"]] for p in self.parts()}
        manifest = {"schema": "crucible6/statval-bank/v1", "development": True, "type": self.mtype,
                    "spec": self.spec, "sets": meta, "declarations": check_declarations(),
                    "dependency_sha256": dependency_hashes(), "checks": checks,
                    "cost_wall_s": float(sum(c[0] for c in cost.values())),
                    "cost_cpu_s_main_process": float(sum(c[1] for c in cost.values())),
                    "shapes": {k: list(v.shape) for k, v in b.items()},
                    "summary": {"random": float(b["R"].mean()), "wait": float(b["WT"].mean()),
                                "obs_only": float(b["O"].mean()), "obs_only_ablated": float(b["OA"].mean()),
                                "obs_only_knockout": float(b["OK"].mean()),
                                "obs_only_novel": float(b["OV"].mean()),
                                "replay_patterns": [float(x) for x in b["P"].mean(axis=(1, 2))],
                                "random_ablated": float(b["RA"].mean()), "random_knockout": float(b["RK"].mean()),
                                **({"sitter": float(b["SI"].mean()), "sitter_ablated": float(b["SIA"].mean())}
                                   if "SI" in b else {}),
                                "lab_rates": [float(x) for x in b["LAB"].mean(0)]}}
        out = self.dir.parent / f"bank_{self.mtype}.npz"
        _save(out, meta=np.asarray(json.dumps(manifest, sort_keys=True, default=str)), **b)
        _write_json(self.dir.parent / f"bank_{self.mtype}.manifest.json", manifest)
        return out


def build(out_dir, types=TYPES, n_worlds=None, start=None, deadline=None, shard: str = "0/1", log=print) -> dict:
    """Build (this shard's parts of) each type's bank; consolidate a type once all its parts exist."""
    check_declarations()
    done = {}
    for t in types:
        B = BankBuilder(out_dir, t, n_worlds, start, log=log)
        ok = B.run(deadline, shard)
        if ok and all(B.path(p).exists() for p in B.parts()):
            done[t] = str(B.finalize())
        else:
            done[t] = None if not ok else "shard done; other shards pending"
        DMclear()
        if not ok:
            break
    return done


def DMclear():
    from ..discovery import disc_metric as DM
    DM.clear_controller_cache()
