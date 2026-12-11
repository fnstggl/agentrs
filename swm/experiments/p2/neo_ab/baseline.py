"""The shared no-memory baseline: run once, cache, reuse (lead's decision, round 3).

A baseline row is one no-memory episode (``components.plain_config``: the executor alone under AB_PROTOCOL, budget
line on) of one dev task by one executor. Rows live in a cache keyed by the **protocol hash** and the **executor**;
a *result* for a task set (``result``) is keyed by the partition hash and split as well, and lists the rows it uses.

* ``protocol_record`` / ``protocol_hash``: what the executor sees and may do (AB protocol: turns, action cap,
  final-turn rule, budget line; which plugins are on; executor token limit; the env and its observation limit).
  The code of the executor path (runtime loop, AB env and adapter, system, plugins, agent types) is recorded as file
  digests beside it; an import from another snapshot must match them.
* The cache records the executor-path code digests when it is created; opening it from other code (another
  snapshot) is refused unless a reason is given (logged), so a pilot and the main run share cached rows only when
  they run the same executor code.
* ``BaselineCache.missing``: the tasks of a set with fewer than ``reps`` rows. The harness runs only those; a full
  rerun of cached tasks is refused unless forced with a reason, which is logged (``log.jsonl``).
* ``import_round2``: round 2's plain arm (``round2.run_A``, probes ``S[52:87]`` x 3, PREREG_round2.md) is the same
  protocol with the same executor. Its episodes are imported read-only from the A bundle after checking, per
  episode, that the recorded config and protocol give this protocol hash, that the bundle's executor is ds-flash
  with thinking off, and (with ``snapshot``) that the executor-path code of round 2's frozen snapshot equals ours.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from neo_ab.common import TRACK, append_jsonl, atomic_write, read_jsonl, sha256_file, sha256_obj

EXECUTOR_FIELDS = ("use_knowledge_plugin", "knowledge_push_only", "use_wm_plugin", "wm_predict_tool", "procedures",
                   "in_task_learning", "show_budget", "exec_max_tokens")
PROTOCOL_FIELDS = ("max_turns", "max_actions", "execute_final_turn", "show_budget")
EXECUTOR_PATH = ("src/swm2/runtime/loop.py", "src/swm2/envs/ab.py", "src/swm/adapters/automationbench.py",
                 "src/swm2/core/system.py", "src/swm2/core/plugins.py", "src/swm/agent.py")


def protocol_record(config: dict[str, Any], protocol: dict[str, Any], *, env: str, obs_limit: int,
                    skills: bool = False, extras: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"env": env, "obs_limit": int(obs_limit), "protocol": {k: protocol.get(k) for k in PROTOCOL_FIELDS},
            "executor_inputs": {k: config.get(k) for k in EXECUTOR_FIELDS}, "skills": bool(skills),
            "extras": sorted(extras)}


def protocol_hash(rec: dict[str, Any]) -> str:
    return sha256_obj(rec)


def code_digests(root: Path = TRACK) -> dict[str, str | None]:
    return {p: (sha256_file(root / p) if (root / p).is_file() else None) for p in EXECUTOR_PATH}


def executor_id(alias: str, *, thinking: bool = False, max_tokens: int = 4096) -> str:
    return f"{alias}|thinking={'on' if thinking else 'off'}|max_tokens={int(max_tokens)}"


def turns_of(trace: dict[str, Any]) -> int:
    """Executor responses of an episode, from its trace (``Episode2.n_turns`` is not stored in the trace): the last
    tool-call turn + 1, plus the closing response when the episode ended with a final reply or an error."""
    turns = [int(c.get("turn", -1)) for c in trace.get("tool_calls", []) or []]
    last = max(turns) + 1 if turns else 0
    stopped = trace.get("stopped")
    if stopped == "max_turns":
        return int((trace.get("protocol") or {}).get("max_turns") or last)
    return last + 1 if stopped in ("final", "error") else last


def row_from_trace(tr: dict[str, Any], **extra: Any) -> dict[str, Any]:
    fb = tr.get("feedback") or {}
    ex = (tr.get("usage_delta") or {}).get("executor") or {}
    acts = tr.get("transitions") or []
    return {"ref": tr.get("ref"), "success": bool(fb.get("success")), "score": float(fb.get("score") or 0.0),
            "cost_usd": float(ex.get("cost_usd") or 0.0), "prompt_tokens": int(ex.get("prompt_tokens") or 0),
            "completion_tokens": int(ex.get("completion_tokens") or 0), "calls": int(ex.get("calls") or 0),
            "turns": turns_of(tr), "actions": len(acts),
            "skill_actions": sum(1 for a in acts if str(a.get("source", "")).startswith("skill:")),
            "skill_calls": sum(1 for c in tr.get("tool_calls", []) or []
                               if str(c.get("name", "")).startswith("skill_")),
            "stopped": tr.get("stopped"), **extra}


class BaselineCache:
    """``<root>/<protocol hash[:16]>__<executor slug>__<fake|live>/``: protocol.json, rows.jsonl, log.jsonl,
    results/. Fake (mechanics) rows and live rows never share a cache."""

    def __init__(self, root: Path, prec: dict[str, Any], executor: str, mode: str, *, code_root: Path = TRACK,
                 allow_code_diff: str = "") -> None:
        if mode not in ("fake", "live"):
            raise ValueError(f"mode must be fake or live, not {mode!r}")
        self.prec, self.executor, self.mode = prec, executor, mode
        self.phash = protocol_hash(prec)
        slug = executor.replace("|", "_").replace("=", "-")
        self.dir = Path(root) / f"{self.phash[:16]}__{slug}__{mode}"
        self.dir.mkdir(parents=True, exist_ok=True)
        pj = self.dir / "protocol.json"
        doc = {"protocol_hash": self.phash, "protocol": prec, "executor": executor, "mode": mode}
        code = code_digests(Path(code_root))
        if pj.exists():
            have = json.loads(pj.read_text())
            if have.get("protocol_hash") != self.phash or have.get("executor") != executor \
                    or have.get("mode") != mode:
                raise ValueError(f"{pj} belongs to another protocol or executor")
            diff = sorted(k for k in code if (have.get("code") or {}).get(k) != code[k])
            if diff:
                # cached rows were produced by other executor-path code (another snapshot): reuse only with a reason
                if not allow_code_diff.strip():
                    raise SystemExit(f"refused: the cached baseline in {self.dir.name} was run with other "
                                     f"executor-path code ({diff}); reuse needs --allow-code-diff '<reason>'")
                self.log("code_diff_allowed", differs=diff, reason=allow_code_diff)
        else:
            atomic_write(pj, json.dumps({**doc, "code": code}, indent=1, sort_keys=True))

    def rows(self, refs: list[str] | None = None) -> list[dict[str, Any]]:
        rs = read_jsonl(self.dir / "rows.jsonl")
        return [r for r in rs if refs is None or r["ref"] in set(refs)]

    def reps(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.rows():
            out[r["ref"]] = out.get(r["ref"], 0) + 1
        return out

    def missing(self, refs: list[str], reps: int = 1) -> list[str]:
        have = self.reps()
        return [r for r in refs if have.get(r, 0) < reps]

    def add(self, row: dict[str, Any]) -> None:
        if row.get("protocol_hash") != self.phash or row.get("executor") != self.executor \
                or row.get("llm") != self.mode:
            raise ValueError("row does not belong to this cache (protocol hash, executor or fake/live differ)")
        append_jsonl(self.dir / "rows.jsonl", row)

    def log(self, event: str, **data: Any) -> None:
        append_jsonl(self.dir / "log.jsonl", {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                              "event": event, **data})

    def plan(self, refs: list[str], *, reps: int = 1, force: bool = False, reason: str = "") -> list[str]:
        """Tasks to run now. Cached tasks are not rerun: if every task is cached the call is refused unless
        ``force`` with a non-empty ``reason`` (then every task gets one more repetition, and the reason is
        logged)."""
        todo = self.missing(refs, reps)
        if force:
            if not reason.strip():
                raise SystemExit("refused: --force-baseline needs --reason (it is logged)")
            self.log("forced_rerun", reason=reason, tasks=len(refs), reps=reps)
            return list(refs)
        if not todo:
            self.log("refused_rerun", tasks=len(refs), reps=reps)
            raise SystemExit(f"refused: the baseline for these {len(refs)} tasks is cached ({self.dir.name}); "
                             "rerun only with --force-baseline --reason '...'")
        return todo

    def result(self, partition_sha: str, split: str, refs: list[str]) -> dict[str, Any]:
        """The cached baseline of one task set, keyed by partition hash, split, protocol hash and executor."""
        rows = self.rows(refs)
        cov = {r["ref"] for r in rows}
        res = {"partition_sha256": partition_sha, "split": split, "protocol_hash": self.phash,
               "executor": self.executor, "tasks": len(refs), "covered": len(cov & set(refs)),
               "missing": sorted(set(refs) - cov), "rows": len(rows),
               "by_source": {s: sum(1 for r in rows if r.get("source") == s) for s in sorted({r.get("source")
                                                                                         for r in rows})}}
        atomic_write(self.dir / "results" / f"{partition_sha[:16]}__{split}.json", json.dumps(res, indent=1))
        return res


def import_round2(cache: BaselineCache, bundle: Path, *, snapshot: Path | None = None,
                  allow_code_diff: str = "") -> dict[str, Any]:
    """Import round 2's plain-arm episodes from the A bundle (read-only)."""
    bundle = Path(bundle)
    s = json.loads((bundle / "summary.json").read_text())
    if s.get("llm") != cache.mode:
        raise SystemExit(f"refused: the bundle is a {s.get('llm')} run, this cache holds {cache.mode} rows")
    live = s.get("live") or {}
    model = str(live.get("model", ""))
    if s.get("llm") == "live" and not ("ds-flash" in model and "thinking off" in model):
        raise SystemExit(f"refused: round-2 bundle executor is {model!r}, not ds-flash with thinking off")
    want_exec = cache.executor.split("|", 1)[0]
    if s.get("llm") == "live" and want_exec != "ds-flash":
        raise SystemExit(f"refused: this cache is for {cache.executor}; round 2's plain arm ran ds-flash")
    code = None
    if snapshot is not None:
        theirs, ours = code_digests(Path(snapshot)), code_digests()
        diff = sorted(k for k in ours if ours[k] != theirs[k])
        code = {"snapshot": str(snapshot), "differs": diff}
        if diff and not allow_code_diff:
            raise SystemExit(f"refused: executor-path code differs from round 2's snapshot: {diff}")
    seen = {(r.get("source"), r.get("unit"), r.get("episode")) for r in cache.rows()}
    added, skipped = 0, {"protocol": 0, "duplicate": 0, "not_dev": 0, "episode_error": 0}
    from swm2.envs.ab import is_dev
    for p in sorted(bundle.glob("probe_plain_r*/episodes/ep*.json")):
        tr = json.loads(p.read_text())
        unit = p.parent.parent.name
        key = ("round2_plain", unit, tr.get("episode"))
        if key in seen:
            skipped["duplicate"] += 1
            continue
        if not is_dev(str(tr.get("ref", ""))):
            skipped["not_dev"] += 1
            continue
        if tr.get("stopped") == "error":  # an API failure ended it: missing, as in our own runs (never imputed)
            skipped["episode_error"] += 1
            continue
        prec = protocol_record(tr.get("config") or {}, tr.get("protocol") or {}, env=cache.prec["env"],
                               obs_limit=cache.prec["obs_limit"], skills=False)
        if protocol_hash(prec) != cache.phash:
            skipped["protocol"] += 1
            continue
        rep = int(unit.rsplit("_r", 1)[-1]) if "_r" in unit else 0
        cache.add(row_from_trace(tr, source="round2_plain", unit=unit, episode=tr.get("episode"), rep=rep,
                                 run_id=live.get("run_id"), llm=s.get("llm"), protocol_hash=cache.phash,
                                 executor=cache.executor, bundle=str(bundle)))
        added += 1
    out = {"bundle": str(bundle), "added": added, "skipped": skipped, "code": code,
           "allow_code_diff": allow_code_diff or None, "llm": s.get("llm")}
    cache.log("import_round2", **out)
    return out
