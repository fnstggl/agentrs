"""Per-item utility statistics, persisted across episodes under ``<system root>/control/``.

    utility.json            observational counts per item (see ``ItemStats``) + the episode ids already applied
    quarantine_review.json  machine-written flags: items whose followed-outcomes are reliably worse (never deletes)
    quarantined.json        items a reviewer / gate decided never to show ({"items": [ids]}); read-only here
    ablations.jsonl         results of CONTROLLED item ablations (``record_ablation``), kept apart from the above

Observational statistics (``ItemStats``). For every episode in which an item was presented: ``shown`` += 1 and, by
the outcome linkage of the controller (matched by the executor's ACTIONS, never by self-report), one of
``followed`` / ``ignored`` / ``unassessed`` += 1, and the episode's verified score in [0, 1] is added to
``followed_sum`` or ``ignored_sum``. The posterior of the outcome is Beta(prior * strength + sum, (1 - prior) *
strength + n - sum), where ``prior`` is the expected utility of the item's kind (``ControlConfig.utility_prior``)
and ``strength`` its weight in pseudo-observations. These are correlations: an item is followed more often in
episodes where it fits, so P(success | followed) - P(success | ignored) is NOT an effect size.

Use in the score: ``utility(id)`` = posterior mean - z * sd of the followed posterior, so a new item starts BELOW its
kind prior (conservative: a procedure at 0.57 instead of 0.70) and has to earn its place; with
``use_causal_estimates`` and enough ablation results the shown-arm mean (shrunk the same way) is used instead.

Quarantine review: an item with at least ``min_n`` followed outcomes whose upper bound (mean + 1 sd) lies below the
reference -- the mean of its ignored outcomes when there are at least ``min_n`` of them, else ``reference`` -- is
flagged (``flagged(id)``); the controller adds the full risk penalty to a flagged item. The flag is cleared when the
condition no longer holds. Nothing is deleted.

Concurrency: every update is read-modify-write under an exclusive file lock and applies DELTAS, so two controllers
that started from the same file both land; an update for an episode id that was already applied is skipped.

Interrupted tasks (``runs``). ``utility.json`` also keeps, per applied episode id, what that episode contributed and
the ``run`` token of the controller that wrote it. A task that was killed after its controller finished but before
the system's checkpoint is re-run under the SAME episode id by a NEW controller (a new run token): its update
REPLACES the dead run's contribution (subtracted, then the new one added; flags re-evaluated) instead of being
skipped. The same run applying twice, or a caller without a run token, stays idempotent. A store opened with
``exclude_episode`` reads the statistics WITHOUT that episode's stored contribution -- the controller of a re-run
does not see what the dead run of its own episode left behind."""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import fcntl
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

FORMAT = "swm3.control.utility/1"
OUTCOMES = ("followed", "ignored", "unassessed")


@dataclasses.dataclass
class ItemStats:
    shown: int = 0
    followed: int = 0
    ignored: int = 0
    unassessed: int = 0
    followed_sum: float = 0.0   # sum of episode scores when shown and followed
    ignored_sum: float = 0.0    # ... when shown and ignored
    kind: str = ""
    last_episode: str = ""

    @staticmethod
    def beta(total: float, n: float, prior: float = 0.5, strength: float = 2.0) -> tuple[float, float]:
        """(mean, sd) of Beta(prior * strength + total, (1 - prior) * strength + n - total)."""
        a, b = prior * strength + total, (1.0 - prior) * strength + (n - total)
        return a / (a + b), math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    def followed_posterior(self, prior: float = 0.5, strength: float = 2.0) -> tuple[float, float]:
        return self.beta(self.followed_sum, self.followed, prior, strength)

    def ignored_posterior(self, prior: float = 0.5, strength: float = 2.0) -> tuple[float, float]:
        return self.beta(self.ignored_sum, self.ignored, prior, strength)

    def utility(self, prior: float = 0.5, strength: float = 2.0, z: float = 0.5) -> float:
        m, sd = self.followed_posterior(prior, strength)
        return max(0.0, m - z * sd)

    def summary(self, prior: float = 0.5, strength: float = 2.0) -> dict[str, Any]:
        mf, sf = self.followed_posterior(prior, strength)
        mi, si = self.ignored_posterior(prior, strength)
        return {"shown": self.shown, "followed": self.followed, "ignored": self.ignored,
                "unassessed": self.unassessed, "followed_mean": round(mf, 4), "followed_sd": round(sf, 4),
                "ignored_mean": round(mi, 4), "ignored_sd": round(si, 4), "prior": prior}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def _retract(items: dict[str, Any], contribution: dict[str, Any]) -> list[str]:
    """Subtract one episode's stored contribution from the item records (in place). -> ids it touched."""
    score = float(contribution.get("score") or 0.0)
    touched = []
    for o in contribution.get("outcomes") or []:
        rec = items.get(o.get("id"))
        if not rec or o.get("outcome") not in OUTCOMES:
            continue
        s = ItemStats(**rec)
        s.shown = max(0, s.shown - 1)
        setattr(s, o["outcome"], max(0, getattr(s, o["outcome"]) - 1))
        if o["outcome"] == "followed":
            s.followed_sum = max(0.0, s.followed_sum - score)
        elif o["outcome"] == "ignored":
            s.ignored_sum = max(0.0, s.ignored_sum - score)
        if s.shown == 0:
            del items[o["id"]]
        else:
            items[o["id"]] = dataclasses.asdict(s)
        touched.append(o["id"])
    return touched


class UtilityStore:
    def __init__(self, root: str | Path, *, min_n: int = 3, reference: float = 0.35,
                 priors: dict[str, float] | None = None, strength: float = 2.0,
                 exclude_episode: str | None = None) -> None:
        self.priors = dict(priors or {})
        self.strength = float(strength)
        self.dir = Path(root) / "control"
        self.path = self.dir / "utility.json"
        self.flags_path = self.dir / "quarantine_review.json"
        self.quarantined_path = self.dir / "quarantined.json"
        self.ablations_path = self.dir / "ablations.jsonl"
        self.min_n = int(min_n)
        self.reference = float(reference)
        self._cache: dict[str, Any] | None = None
        self._mtime: float | None = None
        self.exclude_episode = exclude_episode  # read the statistics without this episode's contribution
        self.run: str | None = None             # token of the writer (see ``apply``)
        self._excluded: tuple[Any, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ reading (a snapshot, refreshed on change)
    def _read(self) -> dict[str, Any]:
        try:
            mt = self.path.stat().st_mtime_ns
        except OSError:
            self._cache, self._mtime = {"format": FORMAT, "items": {}, "applied": []}, None
            return self._cache
        if self._cache is None or mt != self._mtime:
            try:
                d = json.loads(self.path.read_text())
            except (OSError, json.JSONDecodeError):
                d = {}
            d.setdefault("items", {})
            d.setdefault("applied", [])
            self._cache, self._mtime = d, mt
        return self._cache

    def _items(self) -> dict[str, Any]:
        """Item records as read, minus the contribution of ``exclude_episode`` when another run wrote one."""
        d = self._read()
        ep = self.exclude_episode
        old = (d.get("runs") or {}).get(ep) if ep else None
        if not old or (self.run is not None and old.get("run") == self.run):
            return d["items"]
        if self._excluded is None or self._excluded[0] is not d:
            items = {k: dict(v) for k, v in d["items"].items()}
            _retract(items, old)
            self._excluded = (d, items)
        return self._excluded[1]

    def _dead(self, item: str) -> bool:
        """Does ``exclude_episode`` hold a contribution of another run for ``item``?"""
        ep = self.exclude_episode
        old = (self._read().get("runs") or {}).get(ep) if ep else None
        return bool(old) and not (self.run is not None and old.get("run") == self.run) and \
            any(o.get("id") == item for o in old.get("outcomes") or [])

    def stats(self, item: str) -> ItemStats:
        d = self._items().get(item)
        return ItemStats(**d) if d else ItemStats()

    def items(self) -> dict[str, ItemStats]:
        return {k: ItemStats(**v) for k, v in self._items().items()}

    def _json(self, path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    def flags(self) -> dict[str, Any]:
        return self._json(self.flags_path)

    def flagged(self, item: str) -> bool:
        f = self.flags().get(item)
        if f is None:
            return False
        if isinstance(f, dict) and f.get("basis") == "observational" and self._dead(item):
            return self._reliably_worse(self.stats(item))[0]  # without the dead run of the excluded episode
        return True

    def quarantined(self) -> set[str]:
        return set(self._json(self.quarantined_path).get("items") or [])

    def utility(self, item: str, *, prior: float = 0.5, strength: float = 2.0, z: float = 0.5,
                causal: bool = False) -> tuple[float, str]:
        """(utility in [0, 1], basis) -- basis "causal" only when asked for and enough ablation results exist."""
        if causal:
            est = self.causal_estimate(item, min_n=self.min_n)
            if est is not None:
                m, sd = ItemStats.beta(est["shown_sum"], est["shown_n"], prior, strength)
                return max(0.0, m - z * sd), "causal"
        return self.stats(item).utility(prior, strength, z), "observational"

    # ------------------------------------------------------------------ writing
    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / ".lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def _reliably_worse(self, s: ItemStats) -> tuple[bool, dict[str, Any]]:
        prior = float(self.priors.get(s.kind, 0.5))
        mf, sf = s.followed_posterior(prior, self.strength)
        mi, _ = s.ignored_posterior(prior, self.strength)
        ref, basis = (mi, "ignored outcomes") if s.ignored >= self.min_n else (self.reference, "reference")
        return (s.followed >= self.min_n and mf + sf < ref,
                {"followed_upper": round(mf + sf, 4), "reference": round(ref, 4), "reference_basis": basis})

    def apply(self, episode: str, outcomes: list[dict[str, Any]], score: float, *,
              run: str | None = None) -> dict[str, Any]:
        """Add one episode's outcomes: ``[{"id", "kind", "outcome": followed | ignored | unassessed}]`` with the
        episode's verified ``score`` in [0, 1]. Idempotent per episode id -- except that an update with a ``run``
        token different from the one stored for the episode REPLACES that earlier contribution (the re-run of a
        task that died before its checkpoint). -> {"applied", "flagged", "cleared"[, "replaced_run"]}."""
        score = max(0.0, min(1.0, float(score)))
        for o in outcomes:
            if o["outcome"] not in OUTCOMES:
                raise ValueError(f"unknown outcome {o['outcome']!r}")
        with self._locked():
            self._cache = None
            d = self._read()
            runs = d.setdefault("runs", {})
            flags = self.flags()
            new_flags, cleared = [], []
            replaced = None
            touched: list[str] = []
            if episode in d["applied"]:
                old = runs.get(episode)
                if run is None or old is None or old.get("run") in (None, run):
                    return {"applied": False, "reason": "episode already applied", "flagged": [], "cleared": []}
                touched = _retract(d["items"], old)   # another run of the same episode: take its contribution back
                replaced = old.get("run")
                d["applied"] = [e for e in d["applied"] if e != episode]
            for o in outcomes:
                s = ItemStats(**d["items"].get(o["id"], {}))
                s.shown += 1
                s.kind = str(o.get("kind") or s.kind)
                s.last_episode = episode
                setattr(s, o["outcome"], getattr(s, o["outcome"]) + 1)
                if o["outcome"] == "followed":
                    s.followed_sum += score
                elif o["outcome"] == "ignored":
                    s.ignored_sum += score
                d["items"][o["id"]] = dataclasses.asdict(s)
                worse, why = self._reliably_worse(s)
                if worse and o["id"] not in flags:
                    flags[o["id"]] = {"quarantine_review": True, "reason": "followed outcomes reliably worse",
                                      "kind": s.kind,
                                      "stats": s.summary(float(self.priors.get(s.kind, 0.5)), self.strength), **why, "flagged_at": _now(),
                                      "episode": episode, "basis": "observational"}
                    new_flags.append(o["id"])
                elif not worse and o["id"] in flags and flags[o["id"]].get("basis") == "observational":
                    del flags[o["id"]]
                    cleared.append(o["id"])
            for i in touched:  # items of the replaced run that the new run did not present: re-evaluate their flag
                if i in flags and flags[i].get("basis") == "observational" and \
                        not self._reliably_worse(ItemStats(**d["items"].get(i, {})))[0]:
                    del flags[i]
                    cleared.append(i)
            d["format"] = FORMAT
            d["applied"] = (d["applied"] + [episode])[-5000:]
            runs[episode] = {"run": run, "score": score,
                             "outcomes": [{"id": o["id"], "kind": str(o.get("kind") or ""), "outcome": o["outcome"]}
                                          for o in outcomes]}
            for e in [e for e in runs if e not in set(d["applied"])]:
                del runs[e]
            _atomic(self.path, d)
            if new_flags or cleared:
                _atomic(self.flags_path, flags)
            self._cache = None
        out = {"applied": True, "flagged": new_flags, "cleared": cleared}
        if replaced is not None:
            out["replaced_run"] = replaced
        return out

    # ------------------------------------------------------------------ causal estimates (controlled ablations)
    def record_ablation(self, item: str, arm: str, score: float, *, episode: str = "", design: str = "",
                        pair: str = "") -> None:
        """One result of a controlled A/B item ablation: the same task run with the item ``shown`` or ``withheld``
        (``pair`` names the matched pair, ``design`` the experiment). Appended to ``ablations.jsonl``; never mixed
        into ``utility.json``."""
        if arm not in ("shown", "withheld"):
            raise ValueError("arm must be 'shown' or 'withheld'")
        with self._locked():
            with open(self.ablations_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"item": item, "arm": arm, "score": max(0.0, min(1.0, float(score))),
                                    "episode": episode, "design": design, "pair": pair, "ts": _now()},
                                   sort_keys=True) + "\n")

    def ablations(self, item: str | None = None) -> list[dict[str, Any]]:
        try:
            rows = [json.loads(x) for x in self.ablations_path.read_text().splitlines() if x.strip()]
        except OSError:
            return []
        return [r for r in rows if item is None or r["item"] == item]

    def causal_estimate(self, item: str, *, min_n: int = 1) -> dict[str, Any] | None:
        """Difference of mean scores between the arms of the recorded ablations; None below ``min_n`` per arm."""
        rows = self.ablations(item)
        sh = [r["score"] for r in rows if r["arm"] == "shown"]
        wh = [r["score"] for r in rows if r["arm"] == "withheld"]
        if len(sh) < min_n or len(wh) < min_n:
            return None
        return {"item": item, "shown_n": len(sh), "withheld_n": len(wh), "shown_sum": sum(sh),
                "shown_mean": round(sum(sh) / len(sh), 4), "withheld_mean": round(sum(wh) / len(wh), 4),
                "effect": round(sum(sh) / len(sh) - sum(wh) / len(wh), 4), "basis": "controlled ablation"}


__all__ = ["FORMAT", "ItemStats", "OUTCOMES", "UtilityStore"]
