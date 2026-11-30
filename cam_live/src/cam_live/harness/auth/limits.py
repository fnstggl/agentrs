"""Persistent spending, resource and rate accounting.

Usage is committed by ``PolicyService.record`` (actual cost reported by the executor); between a grant and its
record the estimate is *reserved* so that concurrent grants cannot jointly exceed a limit. A granted action whose
record never arrives is charged its estimate once its execution window has passed.

Limits are plain numbers per task: ``money`` (total), ``money_per_action``, ``money_per_day``, ``compute_s``,
``max_external_actions``, ``max_decisions``, ``duration_s`` and an absolute time window (live authorization
record). A limit of 0 means "not configured": in live mode that is a denial, never "unlimited".

Adaptive tasks (workstream AR, operator directive 2026-11-29e: ``limits.adaptive.enabled`` in the task file, carried
as ``TaskSpec.resources["adaptive_limits"]`` and covered by the task hash the operator signs). Their ``compute_s``,
``max_decisions``, ``max_external_actions`` and ``duration_s`` are soft *initial* budgets that the runtime extends
while the run makes progress; this service does not enforce them. It enforces instead, and nothing the runtime or the
learner sends can raise them: money (total, per action, per day), the signed authorization window (required in live
mode), the existing rate limits, and the task's hourly external-action rate ``external_actions_per_hour`` (required:
an adaptive task without it is refused, fail-closed).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .store import Store, uj

DAY_S = 86400.0
USAGE_KEYS = ("money", "compute_s", "external_actions", "decisions", "primitive_ops", "seconds")
#: limit name -> (usage key, policy id)
TOTALS = {"money": ("money", "L-MONEY-TOTAL"), "compute_s": ("compute_s", "L-COMPUTE"),
          "max_external_actions": ("external_actions", "L-EXTERNAL-ACTIONS"), "max_decisions": ("decisions", "L-DECISIONS")}
RESOURCE_PREFIX = "resource: "
#: AR: where the task carries its ``limits.adaptive`` block, the totals that are soft there, the rate window
ADAPTIVE_KEY = "adaptive_limits"
SOFT_TOTALS = ("compute_s", "max_decisions", "max_external_actions", "duration_s")
EXT_RATE_WINDOW_S = 3600.0


def adaptive_of(task: Any) -> Optional[Dict[str, float]]:
    """``{"external_actions_per_hour": n}`` for a task with adaptive limits (n = 0 when the rate is missing or not a
    positive finite number: such a task is refused), None for a task with fixed limits."""
    res = getattr(task, "resources", None)
    raw = res.get(ADAPTIVE_KEY) if isinstance(res, dict) else None
    if not isinstance(raw, dict) or raw.get("enabled") is not True:
        return None
    r = raw.get("external_actions_per_hour")
    ok = not isinstance(r, bool) and isinstance(r, (int, float)) and r == r and 0 < float(r) < float("inf")
    out = {"external_actions_per_hour": float(r) if ok else 0.0}
    # read-only external steps (public-web research) may have their own, separate hourly rate; absent: they count
    # against external_actions_per_hour as before (nothing is assumed unlimited)
    rr = raw.get("read_actions_per_hour")
    if not isinstance(rr, bool) and isinstance(rr, (int, float)) and rr == rr and 0 < float(rr) < float("inf"):
        out["read_actions_per_hour"] = float(rr)
    return out


def ext_rate_key(task_id: str) -> str:
    return f"x:{task_id}"


def read_rate_key(task_id: str) -> str:
    return f"r:{task_id}"


def min_nonzero(*vals: Optional[float]) -> float:
    v = [float(x) for x in vals if x is not None and float(x) > 0]
    return min(v) if v else 0.0


class LimitLedger:
    def __init__(self, store: Store):
        self.store = store

    # -- committed usage -------------------------------------------------------------------------------------
    def usage(self, task_id: str) -> Dict[str, float]:
        out = {k: 0.0 for k in USAGE_KEYS}
        for r in self.store.q("SELECT k, v FROM usage WHERE task_id=?", (task_id,)):
            out[r["k"]] = r["v"]
        return out

    def day_usage(self, task_id: str, key: str, now: float) -> float:
        r = self.store.one("SELECT v FROM usage_daily WHERE task_id=? AND day=? AND k=?",
                           (task_id, int(now // DAY_S), key))
        return 0.0 if r is None else r["v"]

    def add(self, task_id: str, amounts: Dict[str, float], now: float) -> None:
        for k, v in amounts.items():
            if not v:
                continue
            self.store.x("INSERT INTO usage(task_id, k, v) VALUES(?,?,?) ON CONFLICT(task_id, k) DO UPDATE SET v=v+excluded.v",
                         (task_id, k, float(v)))
            self.store.x("INSERT INTO usage_daily(task_id, day, k, v) VALUES(?,?,?,?) "
                         "ON CONFLICT(task_id, day, k) DO UPDATE SET v=v+excluded.v",
                         (task_id, int(now // DAY_S), k, float(v)))

    # -- reservations (derived from live grants) ---------------------------------------------------------------
    def settle_stale(self, now: float) -> int:
        """Charge the estimate of granted actions that were started but never recorded, and drop unused grants
        that expired. Returns the number of grants charged."""
        n = 0
        with self.store.tx():
            self.store.x("UPDATE grants SET status='expired' WHERE status='issued' AND expires_at < ?", (now,))
            for r in self.store.q("SELECT nonce, task_id, reserve_json FROM grants WHERE status='used' AND exec_until < ?",
                                  (now,)):
                self.add(r["task_id"], uj(r["reserve_json"], {}), now)
                self.store.x("UPDATE grants SET status='unsettled', closed_at=? WHERE nonce=?", (now, r["nonce"]))
                n += 1
        return n

    def reserved(self, task_id: str, now: float) -> Dict[str, float]:
        out = {k: 0.0 for k in USAGE_KEYS}
        for r in self.store.q("SELECT reserve_json FROM grants WHERE task_id=? AND "
                              "((status='issued' AND expires_at >= ?) OR status='used')", (task_id, now)):
            for k, v in uj(r["reserve_json"], {}).items():
                out[k] = out.get(k, 0.0) + float(v)
        return out

    # -- checks ----------------------------------------------------------------------------------------------
    def check(self, task_id: str, limits: Dict[str, float], want: Dict[str, float], now: float, started_at: float,
              *, strict_unset: bool, window: Optional[Tuple[float, float]] = None,
              adaptive: Optional[Dict[str, float]] = None) -> List[Tuple[str, str]]:
        """``[(policy_id, reason)]`` for every limit the request would exceed. ``want`` holds what the action
        needs (``money``, ``compute_s``, ``external_actions``, ``decisions``). With ``strict_unset`` a limit that
        is not configured counts as exceeded for any use of it. With ``adaptive`` (AR) the soft totals are not
        checked; the hourly external-action rate and (with ``strict_unset``) the authorization window are required
        and enforced instead."""
        self.settle_stale(now)
        used, res = self.usage(task_id), self.reserved(task_id, now)
        out: List[Tuple[str, str]] = []

        def over(name: str, key: str, pid: str, spent: float) -> None:
            lim, need = float(limits.get(name, 0.0)), float(want.get(key, 0.0))
            if lim <= 0:
                if strict_unset and need > 0:
                    out.append(("L-UNSET", f"{RESOURCE_PREFIX}limit {name!r} is not configured; nothing is assumed "
                                           f"to be unlimited"))
                return
            if spent + need > lim + 1e-9:
                state = "exhausted" if spent >= lim - 1e-9 else "would be exceeded"
                out.append((pid, f"{RESOURCE_PREFIX}{name} {state} (used {spent:g} incl. reserved, "
                                 f"requested {need:g}, limit {lim:g})"))

        for name, (key, pid) in TOTALS.items():
            if adaptive is not None and name in SOFT_TOTALS:
                continue                     # AR: a soft budget of the runtime; the hard bounds are below
            over(name, key, pid, used[key] + res[key])
        need_money = float(want.get("money", 0.0))
        pa = float(limits.get("money_per_action", 0.0))
        if need_money > 0 and pa > 0 and need_money > pa + 1e-9:
            out.append(("L-MONEY-ACTION", f"{RESOURCE_PREFIX}money per action would be exceeded "
                                          f"(requested {need_money:g}, limit {pa:g})"))
        pd = float(limits.get("money_per_day", 0.0))
        if need_money > 0 and pd > 0:
            spent = self.day_usage(task_id, "money", now) + res["money"]
            if spent + need_money > pd + 1e-9:
                out.append(("L-MONEY-DAY", f"{RESOURCE_PREFIX}money per day would be exceeded (used {spent:g} "
                                           f"incl. reserved, requested {need_money:g}, limit {pd:g})"))
        dur = float(limits.get("duration_s", 0.0))
        if adaptive is not None:
            rate = float(adaptive.get("external_actions_per_hour", 0.0))
            if rate <= 0:
                out.append(("L-ADAPTIVE", f"{RESOURCE_PREFIX}adaptive limits need a positive "
                                          f"limits.adaptive.external_actions_per_hour; nothing is assumed unlimited"))
            if strict_unset and window is None:
                out.append(("L-ADAPTIVE", f"{RESOURCE_PREFIX}adaptive limits need the signed authorization window"))
            need = float(want.get("external_actions", 0.0))
            rrate = float(adaptive.get("read_actions_per_hour", 0.0))
            if rrate > 0:                    # reads have their own rate: the external rate counts the rest
                reads = min(need, float(want.get("external_reads", 0.0)))
                need -= reads
                if reads > 0:
                    have_r = self.rate_count(read_rate_key(task_id), EXT_RATE_WINDOW_S, now)
                    if have_r + reads > rrate + 1e-9:
                        retry = max(0.0, self.rate_oldest(read_rate_key(task_id), EXT_RATE_WINDOW_S, now)
                                    + EXT_RATE_WINDOW_S - now)
                        out.append(("L-RATE-READ", f"{RESOURCE_PREFIX}read-only external-action rate reached "
                                                   f"({rrate:g} per hour; {have_r} used, {reads:g} more requested); "
                                                   f"retry in {retry:.0f} s"))
            if rate > 0 and need > 0:
                have = self.rate_count(ext_rate_key(task_id), EXT_RATE_WINDOW_S, now)
                if have + need > rate + 1e-9:
                    retry = max(0.0, self.rate_oldest(ext_rate_key(task_id), EXT_RATE_WINDOW_S, now)
                                + EXT_RATE_WINDOW_S - now)
                    out.append(("L-RATE-EXTERNAL", f"{RESOURCE_PREFIX}external-action rate reached ({rate:g} per hour; "
                                                   f"{have} used, {need:g} more requested); retry in {retry:.0f} s"))
        elif dur > 0 and now > started_at + dur:
            out.append(("L-DURATION", f"{RESOURCE_PREFIX}experiment duration exhausted "
                                      f"({now - started_at:.0f} s elapsed, limit {dur:g} s)"))
        elif dur <= 0 and strict_unset:
            out.append(("L-UNSET", f"{RESOURCE_PREFIX}limit 'duration_s' is not configured; nothing is assumed "
                                   f"to be unlimited"))
        if window is not None:
            nb, na = window
            if now < nb:
                out.append(("L-WINDOW", f"{RESOURCE_PREFIX}the authorized time window has not started"))
            elif na > 0 and now > na:
                out.append(("L-WINDOW", f"{RESOURCE_PREFIX}the authorized time window has ended"))
        return out

    # -- rate limits -----------------------------------------------------------------------------------------
    def rate_count(self, key: str, window_s: float, now: float) -> int:
        r = self.store.one("SELECT COUNT(*) AS n FROM rate_events WHERE k=? AND ts > ?", (key, now - window_s))
        return int(r["n"])

    def rate_oldest(self, key: str, window_s: float, now: float) -> float:
        r = self.store.one("SELECT MIN(ts) AS t FROM rate_events WHERE k=? AND ts > ?", (key, now - window_s))
        return float(r["t"]) if r is not None and r["t"] is not None else now

    def ext_rate_hit(self, task_id: str, n: float, now: float, reads: float = 0.0,
                     adaptive: Optional[Dict[str, float]] = None) -> None:
        """AR: count ``n`` granted external actions against the task's hourly external-action rate; with a separate
        read rate (``read_actions_per_hour``), the ``reads`` among them count against that one instead."""
        if adaptive is not None and float(adaptive.get("read_actions_per_hour", 0.0)) > 0:
            reads = min(float(n), float(reads))
            for _ in range(int(round(reads))):
                self.rate_hit(read_rate_key(task_id), now)
            n = float(n) - reads
        for _ in range(int(round(n))):
            self.rate_hit(ext_rate_key(task_id), now)

    def rate_hit(self, key: str, now: float) -> None:
        self.store.x("INSERT INTO rate_events(k, ts) VALUES(?, ?)", (key, now))

    def rate_gc(self, now: float, horizon_s: float = 8 * DAY_S) -> None:
        self.store.x("DELETE FROM rate_events WHERE ts < ?", (now - horizon_s,))

    # -- reporting -------------------------------------------------------------------------------------------
    def state(self, task_id: str, limits: Dict[str, float], now: float, started_at: float,
              adaptive: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        used, res = self.usage(task_id), self.reserved(task_id, now)
        remaining, exhausted = {}, []
        for name, (key, _pid) in TOTALS.items():
            lim = float(limits.get(name, 0.0))
            if adaptive is not None and name in SOFT_TOTALS:
                continue                     # AR: soft budgets of the runtime, not limits of this service
            if lim > 0:
                remaining[name] = max(0.0, lim - used[key] - res[key])
                if remaining[name] <= 1e-9:
                    exhausted.append(name)
        dur = 0.0 if adaptive is not None else float(limits.get("duration_s", 0.0))
        if dur > 0:
            remaining["duration_s"] = max(0.0, started_at + dur - now)
            if remaining["duration_s"] <= 0:
                exhausted.append("duration_s")
        pd = float(limits.get("money_per_day", 0.0))
        if pd > 0:
            remaining["money_per_day"] = max(0.0, pd - self.day_usage(task_id, "money", now) - res["money"])
        out = {"limits": dict(limits), "used": used, "reserved": res, "remaining": remaining,
               "exhausted": exhausted, "started_at": started_at}
        if adaptive is not None:
            out["adaptive"] = {"soft_totals_not_enforced": list(SOFT_TOTALS),
                               "external_actions_per_hour": float(adaptive.get("external_actions_per_hour", 0.0)),
                               "external_actions_last_hour": self.rate_count(ext_rate_key(task_id), EXT_RATE_WINDOW_S,
                                                                             now)}
        return out
