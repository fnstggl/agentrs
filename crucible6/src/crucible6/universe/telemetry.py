"""Long-horizon evaluator-side statistics of a Mode B universe (docs/UNIVERSE_MODE_B.md section 10).

EVALUATOR SIDE ONLY: reads world states, events, the hidden params (for the tracker's agent order and resource
bookkeeping) and the harness's slot -> mind map; nothing here is ever passed to a learner.

    ep = EpochStats(cfg, params, state0, epoch_ticks=1024, newborn="inherit")
    ep.on_tick(state, new_state, events, valid, born, died, slot_mind, retired)   # every main-line tick
    ep.learner_update(report)                                                     # every learner update
    line = ep.end_epoch(new_state, accounting)     # at tick % epoch_ticks == 0: one epoch line (also in ep.outbox)
    blob = ep.to_bytes(); ep = EpochStats.from_bytes(cfg, params, blob)

Per epoch: artifacts (artifacts.tracker: live, created, dissolved, merged, split, ages, survivors), inscriptions
(marks, records, written / read / destroyed, cross-slot reads), environmental modification (matter displaced from the
initial state), reactions per law (spontaneous and agent-catalysed), excitation, bonds made / broken, attempted and
successful actions by type, resource stocks and ledger flows (sun inflow, birth energy, radiation, atoms), communication
(non-silent symbols, histogram, entropy, receivers), transfers, population (alive, births, deaths) and learner updates,
plus knowledge-transmission measures (built-in) and pluggable hooks.

Knowledge-transmission built-ins (per epoch): reads of a record inscribed by ANOTHER mind, and of a record whose author
mind is retired (newcomer condition); uses (ACTIVATE / EXEC / PUSH / READ attribution of the tracker) and
modifications of an artifact by a mind that is not among its builders, and of an artifact all of whose builder minds
are retired. Hooks: callables hook(ctx) -> dict evaluated at each epoch end with ctx = {"state", "tracker_state",
"accounting", "line"}; they must be deterministic functions of ctx (their results go to line["hooks"][name]).

Bounded state: at every epoch end the lineage of artifacts that no longer exist (dissolved or merged) and of destroyed
records is moved out of the tracker state into the outbox (written to telemetry/artifact_lineage.jsonl by the runner),
together with the builder / author minds the transmission measures keep, so the checkpointed evaluator state does not
grow with the horizon. The tracker never consults retired lineage (tests/test_universe_persistence.py checks that the
trimmed tracker emits the same records as an untrimmed one).
"""
from __future__ import annotations

import dataclasses
import io
import json
import math

import numpy as np

from .. import rng, schema

EPOCH_FORMAT = "crucible6.universe.epoch/1"
STATS_FORMAT = "crucible6.universe.epochstats/1"
I64 = np.int64
TRACKER_KINDS = ("create", "split", "merge", "acquire", "dissolve", "modify", "use", "inscribe", "read",
                 "record_destroyed", "record_moved", "record_unexplained")


def _entropy_bits(counts) -> float | None:
    c = np.asarray(counts, np.float64)
    n = c.sum()
    if n <= 0:
        return None
    p = c[c > 0] / n
    return float(-(p * np.log2(p)).sum())


def _quantiles(x) -> dict:
    if len(x) == 0:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None}
    a = np.asarray(x, np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.quantile(a, 0.5)),
            "p90": float(np.quantile(a, 0.9)), "max": float(a.max())}


class EpochStats:
    def __init__(self, cfg, params, state0, epoch_ticks: int, newborn: str = "inherit", hooks=None,
                 track_artifacts: bool = True):
        self.cfg, self.params = cfg, params
        self.epoch_ticks = int(epoch_ticks)
        self.newborn = newborn
        self.hooks = dict(hooks or {})
        self.A, self.K = int(cfg.n_agents), int(cfg.chemistry.n_species)
        self.R = int(np.shape(params["rx_reactants"])[0])
        self.S = int(cfg.n_symbols)
        self.factors = schema.action_factors(cfg)
        self.types = tuple(sorted({k for k, _ in self.factors}, key=schema.ACTION_TYPES.index))
        self.kind_of = np.array([self.types.index(k) for k, _ in self.factors], np.int64)
        m3 = getattr(cfg, "m3", None)
        self.birth_energy = (int(cfg.agent_energy_init) if m3 is None or m3.respawn_energy is None
                             else int(m3.respawn_energy))
        self.tracker = None
        if track_artifacts and getattr(cfg, "m2", None) is not None:
            from ..artifacts import Tracker
            seed = params["seed"]
            self.tracker = Tracker(cfg, order=lambda t: rng.agent_order(np, seed, t, self.A))
        self._fresh(state0)

    # ------------------------------------------------------------------ state
    def _fresh(self, state0):
        self.matter0 = np.asarray(state0["cell_matter"]).astype(I64).copy()
        self.ts = self.tracker.init(state0) if self.tracker is not None else None
        self.epoch = 0
        self.start_tick = int(state0["tick"])
        self.ledger0 = self._ledgers(state0)
        self.prev_acct = None
        self.builders: dict[int, list] = {}          # live artifact id -> builder mind ids (transmission)
        self.authors: dict[int, int | None] = {}     # live record id -> author mind id
        self.retired: list[int] = []                 # retired mind ids (newcomer condition)
        self.outbox: list[dict] = []                 # finished epoch lines, not yet written
        self.lineage_outbox: list[dict] = []         # archived artifact / record lineage, not yet written
        self._reset_acc()

    def _reset_acc(self):
        self.acc = {"ticks": 0, "alive_sum": 0, "active": 0, "births": 0, "deaths": 0,
                    "rx_cell": np.zeros(self.R, I64), "rx_agent": np.zeros(self.R, I64), "ex_fired": 0,
                    "bond_made": 0, "bond_broken": 0, "act_tried": np.zeros(len(self.types), I64),
                    "act_ok": np.zeros(len(self.types), I64), "sym_sent": 0, "sym_hist": np.zeros(self.S + 1, I64),
                    "utter_frames": 0, "heard": 0, "transfer_e": 0, "transfer_units": 0, "measures": 0,
                    "inscribed_symbols": 0, "inscriptions": 0, "reads": 0, "tracker": {k: 0 for k in TRACKER_KINDS},
                    "tx": {"reads_cross_mind": 0, "reads_retired_author": 0, "reads_attributed": 0,
                           "uses": 0, "uses_by_non_builder": 0, "uses_retired_builders": 0,
                           "modifies": 0, "modifies_by_non_builder": 0},
                    "updates": 0, "update_metrics": []}

    @staticmethod
    def _ledgers(s) -> dict:
        return {"energy_in": int(s["ledger_energy_in"]), "energy_out": int(s["ledger_energy_out"]),
                "atoms_in": np.asarray(s["ledger_atoms_in"]).astype(I64).tolist(),
                "atoms_out": np.asarray(s["ledger_atoms_out"]).astype(I64).tolist()}

    # ------------------------------------------------------------------ per tick
    def on_tick(self, state, new_state, events, valid, born, died, slot_mind) -> None:
        a = self.acc
        valid = np.asarray(valid, bool)
        a["ticks"] += 1
        a["active"] += int(valid.sum())
        a["alive_sum"] += int((np.asarray(new_state["agent_alive"]) > 0).sum())
        a["births"] += int(np.asarray(born, bool).sum())
        a["deaths"] += int(np.asarray(died, bool).sum())
        a["rx_cell"] += np.asarray(events["rx_cell_count"], I64)
        a["rx_agent"] += np.asarray(events["rx_agent_count"], I64)
        acts = np.asarray(events["actions"], np.int64)
        ok = np.asarray(events["ok"], bool)
        kinds = self.kind_of[acts]
        np.add.at(a["act_tried"], kinds[valid], 1)
        np.add.at(a["act_ok"], kinds[valid & ok], 1)
        for k, name in (("ex_fired", "ex_fired"), ("bond_units_made", "bond_made"),
                        ("bond_units_broken", "bond_broken")):
            if k in events:
                a[name] += int(np.asarray(events[k]).sum())
        u = np.asarray(events["utter"], np.int64) if "utter" in events else None
        if u is not None and u.size:                    # v3 parallel channel: utterances as sent
            nz = u[u > 0]
            a["sym_sent"] += int(nz.size)
            np.add.at(a["sym_hist"], nz, 1)
            a["utter_frames"] += int((u > 0).any(-1).sum())
        elif self.S:                                     # emit mode / v1 / v2: EMIT(s) is the channel
            em0 = schema.a_emit(self.cfg, 0)
            sel = valid & ok & (acts >= em0) & (acts < em0 + self.S)
            a["sym_sent"] += int(sel.sum())
            a["utter_frames"] += int(sel.sum())
            np.add.at(a["sym_hist"], acts[sel] - em0 + 1, 1)
        if "heard_count" in events:
            a["heard"] += int(np.asarray(events["heard_count"]).sum())
        for k, name in (("transfer_e", "transfer_e"), ("transfer_units", "transfer_units"),
                        ("inscribed", "inscribed_symbols"), ("read_ok", "reads")):
            if k in events:
                a[name] += int(np.asarray(events[k]).sum())
        if "measure_q" in events:
            a["measures"] += int((np.asarray(events["measure_q"]) >= 0).sum())        # -1 = none (v4 3.9)
        if "inscribed" in events:
            a["inscriptions"] += int((np.asarray(events["inscribed"]) > 0).sum())     # non-blank inscriptions
        if self.tracker is not None:
            self.ts, recs = self.tracker.step(self.ts, new_state, events)
            self._transmission(recs, slot_mind)

    def _transmission(self, recs, slot_mind) -> None:
        a = self.acc
        tx = a["tx"]
        retired = set(self.retired)
        for r in recs:
            k = r["kind"]
            if k in a["tracker"]:
                a["tracker"][k] += 1
            if k in ("create", "split", "merge", "modify"):
                aid = int(r["id"])
                minds = [int(slot_mind[int(i)]) for i in r.get("agents", {})]
                b = self.builders.setdefault(aid, [])
                if k == "modify":
                    tx["modifies"] += 1
                    if b and any(m not in b for m in minds):
                        tx["modifies_by_non_builder"] += 1
                if k == "merge":
                    for q in r.get("absorbed", []):
                        b.extend(m for m in self.builders.get(int(q), []) if m not in b)
                b.extend(m for m in minds if m not in b)
            elif k == "use":
                aid = int(r["id"])
                b = self.builders.get(aid, [])
                for i in r.get("agents", {}):
                    tx["uses"] += 1
                    m = int(slot_mind[int(i)])
                    if b and m not in b:
                        tx["uses_by_non_builder"] += 1
                    if b and all(x in retired for x in b):
                        tx["uses_retired_builders"] += 1
            elif k == "inscribe":
                au = r.get("author")
                self.authors[int(r["record_id"])] = None if au is None else int(slot_mind[int(au)])
            elif k == "read" and r.get("record_id") is not None:
                tx["reads_attributed"] += 1
                au = self.authors.get(int(r["record_id"]))
                m = int(slot_mind[int(r["reader"])])
                if au is not None and au != m:
                    tx["reads_cross_mind"] += 1
                if au is not None and au in retired:
                    tx["reads_retired_author"] += 1

    def retire(self, mind_id: int) -> None:
        self.retired.append(int(mind_id))

    def learner_update(self, report: dict) -> None:
        self.acc["updates"] += 1
        self.acc["update_metrics"].append(report.get("metrics", {}))

    # ------------------------------------------------------------------ epoch end
    def end_epoch(self, state, accounting, extra: dict | None = None) -> dict:
        a = self.acc
        t = int(state["tick"])
        snap = accounting.snapshot()
        inc = accounting.delta(snap, self.prev_acct)
        led = self._ledgers(state)
        d_in = led["energy_in"] - self.ledger0["energy_in"]
        births_e = a["births"] * self.birth_energy if getattr(self.cfg, "m3", None) is not None else 0
        matter = np.asarray(state["cell_matter"]).astype(I64)
        carry = np.asarray(state["agent_carry"]).astype(I64)
        line = {
            "format": EPOCH_FORMAT, "epoch": self.epoch, "start_tick": self.start_tick, "end_tick": t,
            "ticks": a["ticks"], "newborn": self.newborn,
            "population": {"alive_mean": a["alive_sum"] / max(1, a["ticks"]),
                           "alive_end": int((np.asarray(state["agent_alive"]) > 0).sum()),
                           "births": a["births"], "deaths": a["deaths"],
                           "minds_total": len(snap["minds"]), "minds_retired": len(self.retired),
                           "slot_minds": [{"slot": s, "mind": m, "kind": snap["minds"][str(m)]["kind"],
                                           "age_ticks": t - snap["minds"][str(m)]["created_tick"],
                                           "lifetime_active": snap["minds"][str(m)]["active"],
                                           "bodies": snap["minds"][str(m)]["bodies"]}
                                          for s, m in enumerate(snap["slot_mind"])]},
            "experience": {"cumulative": {k: snap[k] for k in ("world_ticks", "slot_steps",
                                                                "agent_environment_transitions",
                                                                "inactive_slot_steps")} | {
                               "population": snap["population"], "step_counters": accounting.step_counters()},
                           "increment": {k: inc[k] for k in ("world_ticks", "agent_environment_transitions",
                                                             "inactive_slot_steps", "population")},
                           "minds_increment": {mid: v for mid, v in inc["minds"].items() if any(v.values())}},
            "learners": {"updates": a["updates"], "metrics_mean": self._mean_metrics(a["update_metrics"])},
            "reactions": {"spontaneous_per_law": a["rx_cell"].tolist(), "agent_per_law": a["rx_agent"].tolist(),
                          "spontaneous": int(a["rx_cell"].sum()), "agent_catalysed": int(a["rx_agent"].sum()),
                          "excitation_firings": a["ex_fired"], "bond_units_made": a["bond_made"],
                          "bond_units_broken": a["bond_broken"], "measure_readings": a["measures"]},
            "actions": {"types": list(self.types), "attempted": a["act_tried"].tolist(),
                        "succeeded": a["act_ok"].tolist()},
            "resources": {"matter_cells": matter.sum((0, 1)).tolist(), "matter_carried": carry.sum(0).tolist(),
                          "heat_total": int(np.asarray(state["cell_heat"]).astype(I64).sum()),
                          "agent_energy_total": int(np.asarray(state["agent_energy"]).astype(I64).sum()),
                          "ledgers": led, "energy_in_epoch": d_in, "birth_energy_epoch": births_e,
                          "sun_energy_epoch": d_in - births_e,
                          "energy_out_epoch": led["energy_out"] - self.ledger0["energy_out"],
                          "atoms_in_epoch": (np.asarray(led["atoms_in"]) - self.ledger0["atoms_in"]).tolist(),
                          "atoms_out_epoch": (np.asarray(led["atoms_out"]) - self.ledger0["atoms_out"]).tolist()},
            "modification": {"matter_displaced_l1": int(np.abs(matter - self.matter0).sum())},
            "communication": {"symbols_sent": a["sym_sent"], "symbol_hist": a["sym_hist"].tolist(),
                              "symbol_entropy_bits": _entropy_bits(a["sym_hist"][1:]),
                              "nonsilent_frames": a["utter_frames"],
                              "nonsilent_frame_rate": a["utter_frames"] / max(1, a["active"]),
                              "heard_total": a["heard"], "transfer_energy": a["transfer_e"],
                              "transfer_units": a["transfer_units"]},
            "inscriptions": {"nonblank_inscriptions": a["inscriptions"], "inscribed_symbols": a["inscribed_symbols"],
                             "read_ok": a["reads"]},
            "transmission": dict(a["tx"]),
        }
        if "cell_mark" in state:
            line["inscriptions"]["marked_cells"] = int((np.asarray(state["cell_mark"]) > 0).sum())
        if "cell_record" in state:
            rec = np.asarray(state["cell_record"])
            line["inscriptions"]["record_cells"] = int((rec != 0).any(-1).sum())
            line["inscriptions"]["record_symbols"] = int((rec != 0).sum())
        if "cell_bond" in state:
            b = np.asarray(state["cell_bond"])
            line["modification"]["bonds"] = int((b > 0).sum())
            line["modification"]["bond_units"] = int(b.astype(I64).sum())
        if self.ts is not None:
            line["artifacts"] = self._artifact_stats(t) | {"tracker_records": dict(a["tracker"])}
        if extra:
            line.update(extra)
        if self.hooks:
            ctx = {"state": state, "tracker_state": self.ts, "accounting": snap, "line": line}
            line["hooks"] = {name: fn(ctx) for name, fn in sorted(self.hooks.items())}
        self._archive(t)
        self.outbox.append(line)
        self.prev_acct = snap
        self.ledger0 = led
        self.epoch += 1
        self.start_tick = t
        self._reset_acc()
        return line

    @staticmethod
    def _mean_metrics(ms: list) -> dict:
        keys = sorted({k for m in ms for k in m})
        out = {}
        for k in keys:
            v = [m[k] for m in ms if m.get(k) is not None and math.isfinite(m[k])]
            out[k] = float(np.mean(v)) if v else None
        return out

    def _artifact_stats(self, t: int) -> dict:
        ts = self.ts
        live = ts.live_ids()
        ages = [t - ts.info[i].created for i in live]
        sizes = [int((ts.art == i).sum()) for i in live]
        return {"live": len(live), "age_ticks": _quantiles(ages), "size_cells": _quantiles(sizes),
                "survivors_from_earlier_epochs": int(sum(1 for i in live if ts.info[i].created <= self.start_tick)),
                "oldest_created_tick": int(min((ts.info[i].created for i in live), default=t)),
                "ids_allocated": int(ts.next_id - 1)}

    def _archive(self, t: int) -> None:
        """Move retired lineage out of the tracker state (bounded checkpoints; see the module docstring)."""
        if self.ts is None:
            return
        ts = self.ts
        dead = [k for k, e in ts.info.items() if not e.alive()]
        if dead:
            info = {k: e for k, e in ts.info.items() if e.alive()}
            for k in sorted(dead):
                self.lineage_outbox.append({"kind": "artifact", "archived_tick": t, **ts.info[k].to_json(),
                                            "builder_minds": self.builders.pop(k, [])})
            ts = dataclasses.replace(ts, info=info)
        bk = ts.book
        if bk is not None:
            on_grid = set(int(v) for v in np.unique(bk.rid) if v > 0)
            gone = [k for k, e in bk.info.items() if e.destroyed is not None and k not in on_grid]
            if gone:
                for k in sorted(gone):
                    self.lineage_outbox.append({"kind": "record", "archived_tick": t, **bk.info[k].to_json(),
                                                "author_mind": self.authors.pop(k, None)})
                bk = dataclasses.replace(bk, info={k: e for k, e in bk.info.items() if k not in set(gone)})
                ts = dataclasses.replace(ts, book=bk)
        self.ts = ts

    # ------------------------------------------------------------------ persistence
    def to_bytes(self) -> bytes:
        acc = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.acc.items()}
        head = {"format": STATS_FORMAT, "epoch": self.epoch, "start_tick": self.start_tick, "ledger0": self.ledger0,
                "prev_acct": self.prev_acct, "builders": {str(k): v for k, v in sorted(self.builders.items())},
                "authors": {str(k): v for k, v in sorted(self.authors.items())}, "retired": self.retired,
                "outbox": self.outbox, "lineage_outbox": self.lineage_outbox, "acc": acc,
                "newborn": self.newborn, "epoch_ticks": self.epoch_ticks}
        hb = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
        tb = b"" if self.ts is None else self.ts.to_bytes()
        buf = io.BytesIO()
        buf.write(len(hb).to_bytes(8, "little"))
        buf.write(hb)
        buf.write(np.ascontiguousarray(self.matter0, dtype="<i8").tobytes())
        buf.write(tb)
        return buf.getvalue()

    def load_bytes(self, data: bytes) -> None:
        n = int.from_bytes(data[:8], "little")
        head = json.loads(data[8:8 + n].decode())
        if head.get("format") != STATS_FORMAT:
            raise ValueError("not a universe epoch-statistics state")
        off = 8 + n
        nm = self.matter0.size
        self.matter0 = np.frombuffer(data, "<i8", nm, off).reshape(self.matter0.shape).astype(I64)
        off += 8 * nm
        if self.tracker is not None:
            from ..artifacts.tracker import TrackerState
            self.ts = TrackerState.from_bytes(data[off:])
        self.epoch, self.start_tick = int(head["epoch"]), int(head["start_tick"])
        self.ledger0, self.prev_acct = head["ledger0"], head["prev_acct"]
        self.builders = {int(k): list(v) for k, v in head["builders"].items()}
        self.authors = {int(k): v for k, v in head["authors"].items()}
        self.retired = list(head["retired"])
        self.outbox, self.lineage_outbox = list(head["outbox"]), list(head["lineage_outbox"])
        acc = head["acc"]
        for k in ("rx_cell", "rx_agent", "act_tried", "act_ok", "sym_hist"):
            acc[k] = np.asarray(acc[k], I64)
        self.acc = acc


__all__ = ["EpochStats", "EPOCH_FORMAT"]
