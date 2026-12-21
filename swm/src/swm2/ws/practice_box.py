"""Sandboxed learner process of the PRACTICE mode (Level D protocol with invention; driver:
experiments/swm3/nextgen/ng_inv_leveld.py). Runs INSIDE swm2.sandbox; never run by the trusted teacher process.

    python -I -c BOOT segment BOX     continue the practice stream from BOX/state/cur.pkl.gz, or start it from
                                       BOX/start.pkl.gz (a sandbox-written checkpoint the driver copied as bytes),
                                       until the next invention point (exit 10, request file written) or the end
                                       (exit 0)

Same files, exit codes and gate as `invent_box.Segment` (whose code it reuses); the differences are:
  * the learner, its adopted inventions and its probation pool come from a checkpoint (an experienced learner, or a
    fresh one), not from a new Config; practice position p (1-based) is memory index base + p - 1, base = the size
    of the start state's memory;
  * invention requests cluster PRACTICE failures only (seeds: this window's failures; neighbours: every still-failed
    practice task), so the teacher is only ever shown practice tasks (the driver validates every requested uid
    against the practice stream);
  * probation checks and the gate's wide stage consider practice failures only (all practice so far, the v3 scope);
    the task an inherited probation entry was verified on may be re-woken when the entry hits a practice task (as
    in the stream design), which needs its Task: the optional read-only `lookup` input (the source run's experience
    inputs; sandbox only, never woken in the practice stream);
  * round numbers continue the source run's numbering (`round0`), so proposal ids never collide with inherited
    records;
  * stream lines carry practice positions; a probation adoption that re-verifies an inherited (pre-practice) memory
    task logs it as "inv_solved_memory" (index only).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .invent import gate_proposal, load_ckpt, pick_clusters, probation_round, save_ckpt, zfeats
from .invent_box import MEM_DROP, Segment, _jsonable, load_tasks, task_line

EXIT_REQUEST = 10


class Practice(Segment):
    def __init__(self, box: Path):
        super().__init__(box)
        lk = self.cfg.get("lookup")
        self.n_lookup = 0
        if lk:
            for t in load_tasks(lk):
                if t.uid not in self.tasks:
                    self.tasks[t.uid] = t
                    self.n_lookup += 1
        self.base = 0

    # ---- persistence
    def save_state(self):
        self.log.flush()
        os.fsync(self.log.fileno())
        save_ckpt(self.statep, self.L, self.inv, {"pos": self.pos, "pending": self.pending, "last_inv": self.last_inv,
                                                 "round": self.R, "log_bytes": self.logp.stat().st_size,
                                                 "base": self.base})

    def load_or_init(self):
        c = self.cfg
        if self.statep.exists():
            self.L, self.inv, ex = load_ckpt(self.statep)
            self.pos, self.pending, self.last_inv, self.R = ex["pos"], ex["pending"], ex["last_inv"], ex["round"]
            self.base = ex["base"]
            with open(self.logp, "r+b") as f:          # drop anything logged after the saved state
                f.truncate(ex["log_bytes"])
            self.log = open(self.logp, "a")
            print(f"resumed at practice pos {self.pos} (base {self.base}) round {self.R} "
                  f"pending={bool(self.pending)} inventions={[i.name for i in self.inv.items]}", flush=True)
            return
        self.L, self.inv, _ = load_ckpt(self.box / "start.pkl.gz")
        self.base = len(self.L.memory)
        self.pos, self.pending, self.last_inv, self.R = 0, None, 0, int(c.get("round0", 0))
        self.log = open(self.logp, "w")
        self.write({"type": "practice_start", "base": self.base, "n_inventions": len(self.inv.items),
                    "probation_pool": len(self.inv.probation), "round0": self.R, "lookup_tasks": self.n_lookup,
                    "corpus": sum(1 for m in self.L.memory if m.get("corpus"))})
        print(f"practice start: base {self.base}, inventions {[i.name for i in self.inv.items]}, probation pool "
              f"{len(self.inv.probation)}, lookup {self.n_lookup}", flush=True)
        if 0 in c["ckpts"]:
            save_ckpt(self.box / "ckpt_E0.pkl.gz", self.L, self.inv, {"E": 0})
        self.save_state()

    # ---- helpers
    def practice_failed(self, lo: int, hi: int) -> list:
        mem, b = self.L.memory, self.base
        return [b + i for i in range(lo, hi) if not mem[b + i]["solved"]]

    def _solved_line(self, i: int, r: dict, **head) -> dict:
        if i >= self.base:
            return {**head, **{k: x for k, x in task_line(i + 1 - self.base, r).items() if k != "type"}}
        return {**head, "type": "inv_solved_memory", "mem_index": i}

    # ---- steps
    def probation(self, E) -> None:
        """Test the probation pool on the still-failed PRACTICE tasks before any model call."""
        L = self.L
        failed = self.practice_failed(0, E)
        evs = probation_round(L, self.inv, failed, self.tasks, self.gcfg, self.R, E) if self.inv.probation else []
        out = []
        for ev in evs:
            new = ev.pop("new", {}) or {}
            for i, r in sorted(new.items()):            # memory already updated by probation_round
                self.write(self._solved_line(i, r, type="inv_solved", round=self.R, E=E, pid=ev["pid"],
                                             name=ev["name"], via="probation"))
            self.write(ev)
            out.append({k: ev[k] for k in ("pid", "verdict", "name", "checked", "hits", "verified", "entered_round",
                                           "entered_E", "cpu")})
            print(f"probation {ev['pid']}: checked {ev['checked']} hits {ev['hits']} -> {ev['verdict']}",
                  flush=True)
        (self.box / f"probation_{self.R}.json").write_text(json.dumps(_jsonable(
            {"kind": "probation_events", "round": self.R, "E": E, "events": out,
             "pool": [p["pid"] for p in self.inv.probation]})))

    def request(self, E, ci, stats) -> bool:
        c = self.cfg
        self.R += 1
        mem = self.L.memory
        if c.get("probation"):
            self.probation(E)
        failed = self.practice_failed(self.last_inv, E)
        self.last_inv = E
        pool = self.practice_failed(0, E)
        clusters = pick_clusters(zfeats(mem), failed, R=c["clusters"], k=c["neighbours"], pool=pool) \
            if failed else []
        if not clusters:
            self.write({"type": "request", "round": self.R, "E": E, "clusters": [], "note": "no failures"})
            return False
        req = {"kind": "invent_request", "round": self.R, "E": E,
               "clusters": [{"cid": j, "uids": [mem[i]["uid"] for i in cl]} for j, cl in enumerate(clusters)]}
        (self.box / f"req_{self.R}.json").write_text(json.dumps(req))
        self.write({"type": "request", "round": self.R, "E": E, "clusters": [x["uids"] for x in req["clusters"]]})
        self.pending = {"round": self.R, "E": E, "clusters": clusters, "ci": _jsonable(ci), "stats": stats}
        self.save_state()
        print(f"request {self.R} at practice E={E}: {len(clusters)} clusters from {len(failed)} failures", flush=True)
        return True

    def run_round(self):
        p = self.pending
        R, E = p["round"], p["E"]
        resp = json.loads((self.box / f"resp_{R}.json").read_text())
        props = resp.get("proposals") if isinstance(resp, dict) and resp.get("round") == R else None
        if not isinstance(props, list):
            raise SystemExit(f"bad response file for round {R}")
        L = self.L
        Z = zfeats(L.memory)
        verdicts = []
        for prop in props:
            if not isinstance(prop, dict) or not isinstance(prop.get("cid"), int) or not \
                    0 <= prop["cid"] < len(p["clusters"]):
                continue
            print(f"gate {prop.get('pid')} ({prop.get('status')})", flush=True)
            v, new = gate_proposal(L, self.inv, prop, p["clusters"][prop["cid"]], self.tasks, Z, self.gcfg, R, E,
                                   probation=bool(self.cfg.get("probation")),
                                   wide_pool=[self.base + i for i in range(E)])
            verdicts.append(v)
            print("  ->", v["verdict"], v["reason"], json.dumps({k: v[k] for k in ("stage1", "stage2")}),
                  f"cpu {v['gate_cpu']:.1f}s", flush=True)
            self.write({"type": "verdict", "round": R, "E": E, **v})
            for i, r in sorted(new.items()):
                self.write(self._solved_line(i, r, type="inv_solved", round=R, E=E, pid=v["pid"], name=v["name"]))
                L.memory[i] = {**{kk: x for kk, x in r.items() if kk not in MEM_DROP}, "inv_round": R,
                               "inv_name": v["name"]}
            if new:
                L.refit_prior()                    # the corpus gained the newly verified programs
        (self.box / f"verdicts_{R}.json").write_text(json.dumps(_jsonable(
            {"kind": "invent_verdicts", "round": R, "verdicts": verdicts})))
        return verdicts


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["segment"])
    ap.add_argument("box")
    a = ap.parse_args(argv)
    t0 = time.time()
    code = Practice(Path(a.box)).run()
    print(f"practice segment exit {code} after {time.time() - t0:.0f}s", flush=True)
    sys.stdout.flush()
    sys.exit(code)


if __name__ == "__main__":
    main()
