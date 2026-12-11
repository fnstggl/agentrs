"""``SWMv2Method``: SWM v2 as an official ServeLearnBench ``Method`` (block adapter, push-only).

Runs inside the ServeLearnBench venv (``servelearnbench`` importable). Interface and fences follow v1's adapter
(``swm/src/swm/adapters/servelearn.py``, imported, never edited):

* ``setup(bundle)`` keeps only the domain name and the tool names (v1 ``_visible``); hidden rules, task fields, the
  world, the serving stream and the test sets are never touched.
* ``context(task, phase, window)`` reads only ``task.instruction`` (timestamp line stripped for retrieval) and is pure:
  it returns the push briefing ``repo.package(task=..., scope=<domain>, budget_tokens=B, include_reach=False)``
  (``push.briefing``) and mutates nothing. ``phase`` and ``window`` are ignored; no tool is offered (push-only).
* ``update(results)`` sees only ``instruction, timestamp, reward, record`` of each served episode (``blocks.project``)
  plus the documents the agent itself read, exactly v1's learner inputs. Per block:
    - **L0** (no LLM): the records are replayed prequentially into the world model through ``extract_slb``
      (``blocks.replay_block``); one repository commit adds the episode records (evidence) and the docket items of the
      block's surprise clusters (``swm2.learner.levels.write_docket``);
    - **L2**: one learner session over the whole block (engine E2 = tool-using agent, or E1 = single call) with the
      knowledge and world-model learner tools (``swm2.learner.tools.learner_tools``); every write is a commit citing
      evidence ids that resolve to logged transitions or episode records;
    - **L3** every ``l3_every_blocks`` blocks: ``SWMv2.consolidate()`` (mechanical, no LLM);
    - checkpoint (``SWMv2.save``), then one line in ``learning_log.jsonl`` (v1 layout plus v2 fields) and a detail file
      ``blocks/bNNN.json`` (material, learner tool log, L0 slots and events). The knowledge repository's history is
      exported as a git bundle every ``bundle_every`` blocks and at the end of the run.
* L1 cannot run: the official executor is a black box inside the runner (ARCHITECTURE_V2 §4; reported, not hidden).
* Teacher/executor separation: the executor is the official agent, metered by the runner; the learner goes through
  ``swm.llm.LLMClient`` and is booked by role in ``SWMv2.usage`` (``learner_L2``) and, for this process, in
  ``self.usage``. Learner budget (equal to v1's ``--learn-max-tokens 32000``): every learner call gets at most
  ``learn_max_tokens`` output tokens (reasoning + answer), and the whole block at most ``block_learn_tokens`` output
  tokens over all its calls -- v1 spends one call of at most 32k per block.
* Restore (criterion I on SLB; v1 ``_RestoreMixin`` semantics): with ``enable_restore()`` a resumed run replays the
  logged blocks with no LLM call; each replayed block must match its logged block number and ``t_max``, and after
  the last one the state loaded from the checkpoint must reproduce the logged digests (repository tree and content,
  world-model predictions and hypotheses, the canonical briefing and the briefings for that block's own
  instructions), or the run stops. A block the rows contain but the log does not is learned normally.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any

from servelearnbench import protocol
from servelearnbench.methods import Method

from swm.adapters.servelearn import _DocsMixin, _visible, parse_record
from swm.llm import Usage
from swm2.core import SWMConfig, SWMv2
from swm2.core.system import export_repo_history
from swm2.knowledge import Entry, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.learner.engine import AgentEngine, LearnBudget, LearnSession, SingleCallEngine
from swm2.learner.levels import cluster_surprises, write_docket
from swm2.learner.tools import LearnContext, learner_tools

from . import push
from .blocks import VisibleEpisode, episode_entry_id, project, replay_block, slug
from .material import build_block_material, instructions

FORMAT = "swm2.slb/1"


class LearnerBudgetExhausted(RuntimeError):
    pass


class BlockBudgetLLM:
    """The learner as the engine sees it: clamps every call to ``per_call`` output tokens and the block to
    ``per_block`` output tokens in total; books this process's usage into ``usage``."""

    def __init__(self, llm: Any, usage: Usage, *, per_call: int, per_block: int, min_call: int = 1024) -> None:
        self.llm = llm
        self.usage = usage
        self.per_call = int(per_call)
        self.per_block = int(per_block)
        self.min_call = int(min_call)
        self.used = 0
        self.calls = 0
        self.clamped = 0

    @property
    def wants_structured(self) -> bool:
        return bool(getattr(self.llm, "wants_structured", False))

    def start(self) -> None:
        self.used = self.calls = self.clamped = 0

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        left = self.per_block - self.used
        if left < self.min_call:
            raise LearnerBudgetExhausted(f"block learner budget of {self.per_block} output tokens used up "
                                         f"({self.used} used)")
        want = int(kw.get("max_tokens") or self.per_call)
        kw["max_tokens"] = min(want, self.per_call, left)
        if kw["max_tokens"] < want:
            self.clamped += 1
        res = self.llm.chat(messages, **kw)
        self.calls += 1
        self.used += int(getattr(res.usage, "completion_tokens", 0) or 0)
        self.usage.add(res.usage)
        return res


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class SWMv2Method(_DocsMixin, Method):
    name = "swm2"
    learns = True

    def __init__(self, learn_llm: Any, store_dir: str | Path, *, block_size: int = 12, engine: str = "E2",
                 learn_max_tokens: int = 32000, block_learn_tokens: int = 32000, l2_max_turns: int = 8,
                 l2_max_tool_calls: int = 20, l2_max_writes: int = 8, l3_every_blocks: int = 4,
                 briefing_tokens: int = push.V1_MAX_CONTEXT_TOKENS["banking_l1"], label: str = "swm2",
                 bundle_every: int = 4, learn_settings: dict[str, Any] | None = None) -> None:
        if engine not in ("E1", "E2"):
            raise ValueError("engine must be E1 (single call) or E2 (tool-using agent)")
        self.learn_llm = learn_llm
        self.store_dir = Path(store_dir)
        self.block_size = block_size
        self.engine = engine
        self.learn_max_tokens = int(learn_max_tokens)
        self.block_learn_tokens = int(block_learn_tokens)
        self.l2_max_turns = l2_max_turns
        self.l2_max_tool_calls = l2_max_tool_calls
        self.l2_max_writes = l2_max_writes
        self.l3_every_blocks = l3_every_blocks
        self.briefing_tokens = int(briefing_tokens)
        self.bundle_every = bundle_every
        self.learn_settings = dict(learn_settings or {})
        self.name = label
        self.usage = Usage()  # this process's learner usage (the runner's spend cap reads it)
        self.docs_seen: dict[str, str] = {}
        self.domain = ""
        self.scope = ""
        self.tool_names: list[str] = []
        self.n_blocks = 0
        self.swm: SWMv2 | None = None
        self.l2_llm: BlockBudgetLLM | None = None
        self.log_path = self.store_dir / "learning_log.jsonl"
        self._lock = threading.Lock()
        self._ctx_lock = threading.Lock()
        self._restore = False
        self._restore_recs: list[dict[str, Any]] = []
        self._ff = 0
        self._now_t: int | None = None
        self._active = 0

    # ================================================================================================ interface
    def setup(self, bundle: dict[str, Any]) -> None:  # deliberately NOT super().setup(bundle)
        vis = _visible(bundle)
        self.domain = vis["domain"]
        self.tool_names = [t["name"] for t in vis["tools"]]
        self.scope = slug(self.domain)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        root = self.store_dir / "swm2"
        has_ckpt = any((root / n / "state.json").exists() for n in ("ckpt", "ckpt.new", "ckpt.old"))
        if has_ckpt and not self._restore:
            raise RuntimeError(f"{root} already holds a checkpoint: restore it (enable_restore) or start in a fresh "
                               "directory")
        if self._restore_recs and not has_ckpt:
            raise RuntimeError("restore: the learning log records blocks but no checkpoint exists")
        cfg = SWMConfig(engine=self.engine, l1=False, in_task_learning=False, l2=True, l3_every=0,
                        briefing_tokens=self.briefing_tokens, l2_max_turns=self.l2_max_turns,
                        l2_max_tool_calls=self.l2_max_tool_calls, l2_max_tokens=self.learn_max_tokens,
                        l2_max_writes=self.l2_max_writes, use_wm_plugin=False, wm_predict_tool=False)
        self.swm = SWMv2(root, cfg, learner_llm=self.learn_llm, skills=None)
        self.l2_llm = BlockBudgetLLM(self.swm.learner_llm, self.usage, per_call=self.learn_max_tokens,
                                     per_block=self.block_learn_tokens) if self.swm.learner_llm is not None else None
        st = self.swm.state.setdefault("slb", {"format": FORMAT, "n_blocks": 0, "docs_seen": {}, "domain": self.domain,
                                               "scope": self.scope, "config": self.config()})
        if st.get("domain") != self.domain:
            raise RuntimeError(f"checkpoint domain {st.get('domain')!r} != {self.domain!r}")
        if self._restore and st.get("config") != self.config():
            raise RuntimeError("restore refused: method configuration differs from the checkpoint's")
        self.docs_seen = st.setdefault("docs_seen", {})
        self.n_blocks = int(st.get("n_blocks", 0))
        if self.scope not in self.swm.state["scopes"]:
            self.swm.state["scopes"].append(self.scope)
        if self._restore:
            self._reconcile_log()
        self._refresh()

    def context(self, task: Any, phase: str, window: int) -> str:
        self._assert_restored()
        return self._briefing(task.instruction)[0]  # pure: depends on the learned state and the instruction only

    def update(self, results: list[Any]) -> None:
        with self._lock:
            eps = project(results)  # the only read of the results: instruction, timestamp, reward, record
            if self._fast_forward(eps):
                return
            self._learn_block(eps)

    def row_extra(self, task: Any, phase: str, window: int) -> dict:
        text, _ = self._briefing(task.instruction)
        return {"swm2_blocks": self.n_blocks, "swm2_active_entries": self._active,
                "swm2_context_tokens": approx_tokens(text) if text else 0}

    def config(self) -> dict:
        return {"method": self.name, "learner_model": getattr(self.learn_llm, "alias", type(self.learn_llm).__name__),
                "block_size": self.block_size, "engine": self.engine, "push_only": True,
                "learn_max_tokens": self.learn_max_tokens, "block_learn_tokens": self.block_learn_tokens,
                "l2_max_turns": self.l2_max_turns, "l2_max_tool_calls": self.l2_max_tool_calls,
                "l2_max_writes": self.l2_max_writes, "l3_every_blocks": self.l3_every_blocks,
                "briefing_tokens": self.briefing_tokens, **{f"learn_{k}": v for k, v in self.learn_settings.items()}}

    # ================================================================================================ briefing
    def _briefing(self, instruction: str) -> tuple[str, Any]:
        assert self.swm is not None, "setup() first"
        q = protocol.strip_timestamp(str(instruction))
        with self._ctx_lock:
            return push.briefing(self.swm.repo.view, instruction=q, scope=self.scope,
                                 budget_tokens=self.briefing_tokens, now_t=self._now_t)

    def _refresh(self) -> None:
        swm = self.swm
        assert swm is not None
        self._now_t = int(swm.state.get("t") or 0) or None
        self._active = int(swm.repo.view.stats().get("active", 0))

    # ================================================================================================ learning
    def _learn_block(self, eps: list[VisibleEpisode]) -> None:
        swm = self.swm
        assert swm is not None
        n = self.n_blocks + 1
        t0, t_max = eps[0].timestamp, eps[-1].timestamp
        cost0 = self.usage.cost_usd
        book0 = swm.usage.as_dict()
        rec: dict[str, Any] = {"block": n, "t_max": t_max, "t_min": t0, "n": len(eps),
                               "mean_reward": sum(e.reward for e in eps) / len(eps), "started": _now()}
        self._collect_docs(eps)  # v1: documents the agent read (agent-visible)
        # ---------------------------------------------------------------- L0 (no LLM)
        l0 = replay_block(swm.wm, eps, self.domain, parse_record)
        with swm.repo.transaction(f"L0 block {n} (t={t0}..{t_max})", t=t_max, author="learner/L0") as tx:
            for ep in eps:
                tids = l0["transitions"].get(ep.timestamp, [])
                req = " ".join(protocol.strip_timestamp(ep.instruction).split())[:200]
                tx.add(Entry(id=episode_entry_id(self.domain, ep.timestamp), kind="episode", status="confirmed",
                             scope=Scope(paths=[self.scope]),
                             brief=f"Episode t={ep.timestamp}: {req} -> score {round(100 * ep.reward)}/100",
                             derived_from=tids[:60], payload_type="swm2.slb.episode/1",
                             payload={"t": ep.timestamp, "reward": ep.reward, "transitions": tids,
                                      "decision": l0["decisions"].get(ep.timestamp)},
                             meta={"reward": ep.reward, "t": ep.timestamp}, first_seen_t=ep.timestamp))
            docket_ops = write_docket(tx, swm.wm, cluster_surprises(l0["events"]), scope=self.scope,
                                      episode_ev=episode_entry_id(self.domain, t_max))
            tx.note(provenance={"level": "L0", "block": n, "t": [t0, t_max]})
        rec["l0"] = {"commit": tx.result.snapshot_id if tx.result else None, "docket": docket_ops,
                     "n_transitions": sum(len(v) for v in l0["transitions"].values()),
                     "new_hypotheses": l0["new_hypotheses"], **l0["summary"]}
        # ---------------------------------------------------------------- L2 (one session for the block)
        detail: dict[str, Any] = {"block": n, "t": [t0, t_max], "l0_slots": l0["slots"], "l0_events": l0["events"]}
        if self.l2_llm is not None:
            rec["l2"], detail["l2"] = self._l2(eps, l0, n, t_max)
        else:
            rec["l2"] = {"engine": None, "stopped": "no learner"}
        # ---------------------------------------------------------------- L3 every K blocks
        if self.l3_every_blocks and n % self.l3_every_blocks == 0:
            r3 = swm.consolidate()
            rec["l3"] = {"path": r3["path"], "commit": r3["commit"], "compression": r3["compression"]["summary"],
                         "wm_revision": r3["wm_revision"]}
        # ---------------------------------------------------------------- state, digests, record, checkpoint
        swm.state["t"] = t_max
        swm.state["n_episodes"] = int(swm.state["n_episodes"]) + len(eps)
        st = swm.state["slb"]
        st["n_blocks"] = n
        self.n_blocks = n
        self._refresh()
        probes = [protocol.strip_timestamp(e.instruction) for e in eps]
        ctx_text, pkg = self._briefing("")
        rec.update({
            "learn_cost_usd": self.usage.cost_usd - cost0,
            "usage_by_role": _delta(book0, swm.usage.as_dict()),
            "budget": {"block_learn_tokens": self.block_learn_tokens, "learn_max_tokens": self.learn_max_tokens,
                       "output_tokens_used": self.l2_llm.used if self.l2_llm else 0,
                       "calls": self.l2_llm.calls if self.l2_llm else 0,
                       "clamped_calls": self.l2_llm.clamped if self.l2_llm else 0},
            "size": {**{k: v for k, v in swm.repo.view.stats().items() if k != "snapshot_id"},
                     "wm": {"transitions": len(swm.wm.store), "hypotheses": len(swm.wm.hyps),
                            "live": sum(1 for h in swm.wm.hyps.values() if h.status in ("candidate", "live",
                                                                                         "supported"))}},
            "briefing": {"budget": self.briefing_tokens, "catalog": len(pkg.catalog_ids),
                         "questions": len(pkg.question_ids), "briefing_scopes": pkg.briefing_scopes,
                         "omitted": pkg.omitted,
                         "probe_tokens": [approx_tokens(self._briefing(p)[0]) for p in probes]},
            "context_tokens": approx_tokens(ctx_text) if ctx_text else 0,
            "context_text": ctx_text,  # canonical briefing (empty task) in force until the next update
            "probe_instructions_sha": _sha("\n\x00\n".join(probes)),
            "digests": self._digests(probes),
            "commits": self._commits_since(rec["l0"]["commit"]),
            "finished": _now()})
        st["last_rec"] = rec
        st["last_probes"] = probes
        bdir = self.store_dir / "blocks"
        bdir.mkdir(exist_ok=True)
        (bdir / f"b{n:03d}.json").write_text(json.dumps(detail, default=str, indent=1))
        swm.save(note=f"slb block {n}")
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if self.bundle_every and n % self.bundle_every == 0:
            self.export_bundle()

    def _l2(self, eps: list[VisibleEpisode], l0: dict[str, Any], n: int, t_max: int
            ) -> tuple[dict[str, Any], dict[str, Any]]:
        swm, llm = self.swm, self.l2_llm
        assert swm is not None and llm is not None
        material, ex = build_block_material(eps, domain=self.domain, scope=self.scope, block=n,
                                            docs_text=self._docs_text(), wm=swm.wm, repo=swm.repo, l0=l0,
                                            parse=parse_record, strip_timestamp=protocol.strip_timestamp,
                                            now_t=t_max, structured=llm.wants_structured)
        instr = instructions(self.domain, max_writes=self.l2_max_writes, ep_example=ex["ep_example"],
                             tr_example=ex["tr_example"], feat_example=ex["feat_example"])
        lc = LearnContext(repo=swm.repo, wm=swm.wm, resolve=swm.resolve, level="L2", t=t_max, episode="",
                          scope=self.scope, session_id=f"slb-b{n:03d}", max_writes=self.l2_max_writes)
        session = LearnSession("L2", material, learner_tools(lc),
                               LearnBudget(max_turns=self.l2_max_turns, max_tool_calls=self.l2_max_tool_calls,
                                           max_tokens=self.learn_max_tokens),
                               meta={"block": n, "session": lc.session_id})
        llm.start()
        eng = AgentEngine(llm) if self.engine == "E2" else SingleCallEngine(llm)
        rep = eng.learn(session, instr)
        stopped = rep.stopped
        if any(e.get("kind") == "error" and "block learner budget" in str(e.get("error", "")) for e in rep.log):
            stopped = "block_budget"
        writes = [c for c in lc.commits]
        summary = {"engine": rep.engine, "stopped": stopped, "turns": rep.turns, "tool_calls": rep.tool_calls,
                   "ok_calls": rep.ok_calls, "writes": len(writes),
                   "ops": _count(e["tool"] for e in rep.log if e.get("kind") == "tool" and e.get("ok")),
                   "errors": [str(e.get("error"))[:200] for e in rep.log if e.get("kind") == "error"][:3],
                   "final": rep.final[:1500], "material_chars": len(material), "material_sha": _sha(material)[:16],
                   "commits": [c["sha"] for c in writes]}
        detail = {"instructions": instr, "material": material, "log": rep.log, "commits": writes,
                  "usage": rep.usage.as_dict()}
        swm._journal("L2", episode=f"slb-b{n:03d}", engine=rep.engine, stopped=stopped,  # noqa: SLF001
                     tool_calls=rep.tool_calls, ok_calls=rep.ok_calls, commits=summary["commits"],
                     usage=rep.usage.as_dict())
        return summary, detail

    def _commits_since(self, sha: str | None) -> list[str]:
        """Commits of this block (L0 commit included), oldest first."""
        assert self.swm is not None
        ids = [h.snapshot_id for h in self.swm.repo.history(limit=200)]  # newest first
        out = []
        for i in ids:
            out.append(i)
            if i == sha:
                break
        return list(reversed(out)) if sha in out else []

    # ================================================================================================ digests
    def _digests(self, probes: list[str]) -> dict[str, Any]:
        swm = self.swm
        assert swm is not None
        d = swm.digests()
        texts = [self._briefing(p)[0] for p in probes]
        return {"repo_tree": swm.repo.tree_id(), "repo_content": d["repo_content"], "predictions": d["predictions"],
                "wm_hypotheses": d["wm_hypotheses"], "context": _sha(self._briefing("")[0]),
                "probe_briefings": _sha("\n\x00\n".join(texts)), "n_transitions": d["n_transitions"],
                "repo_head": swm.repo.head}

    # ================================================================================================ restore
    def enable_restore(self) -> int:
        """Opt in to restore (call before ``setup``). Returns the number of logged blocks."""
        recs = [json.loads(x) for x in self.log_path.open()] if self.log_path.exists() else []
        self._restore_recs = [r for r in recs if isinstance(r.get("block"), int)]
        self._restore = True
        return len(self._restore_recs)

    def _reconcile_log(self) -> None:
        swm = self.swm
        assert swm is not None
        recs = self._restore_recs
        ck = int(swm.state["slb"].get("n_blocks", 0))
        if ck == len(recs) + 1 and swm.state["slb"].get("last_rec", {}).get("block") == ck:
            # killed between the checkpoint and the log line: the checkpoint holds the record; write it now
            rec = swm.state["slb"]["last_rec"]
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            recs.append(rec)
            print(f"[restore] block {ck} was checkpointed but not logged; log line written from the checkpoint",
                  flush=True)
        elif ck != len(recs):
            raise RuntimeError(f"restore: checkpoint holds {ck} blocks, the learning log {len(recs)}")
        for i, r in enumerate(recs, 1):
            if r.get("block") != i:
                raise RuntimeError(f"restore: learning log line {i} is block {r.get('block')}")

    def _fast_forward(self, eps: list[VisibleEpisode]) -> bool:
        if not self._restore or self._ff >= len(self._restore_recs):
            return False
        rec = self._restore_recs[self._ff]
        t_max = max(e.timestamp for e in eps)
        if rec.get("block") != self._ff + 1 or rec.get("t_max") != t_max:
            raise RuntimeError(f"restore: replayed block {self._ff + 1} (t_max {t_max}) does not match the logged "
                               f"block {rec.get('block')} (t_max {rec.get('t_max')})")
        self._ff += 1
        if self._ff == len(self._restore_recs):
            probes = [protocol.strip_timestamp(e.instruction) for e in eps]
            if _sha("\n\x00\n".join(probes)) != rec.get("probe_instructions_sha"):
                raise RuntimeError("restore: the replayed block's instructions differ from the logged block's")
            now = self._digests(probes)
            keys = ("repo_tree", "repo_content", "predictions", "wm_hypotheses", "context", "probe_briefings")
            bad = [k for k in keys if now.get(k) != (rec.get("digests") or {}).get(k)]
            if bad:
                raise RuntimeError(f"restore: state loaded for block {self._ff} does not reproduce the logged "
                                   f"digests {bad}")
            if self._briefing("")[0] != rec.get("context_text", ""):
                raise RuntimeError("restore: the loaded state does not render the logged context text")
            print(f"[restore] {self._ff} blocks restored from {self.store_dir} (no re-learning; digests verified)",
                  flush=True)
        return True

    def _assert_restored(self) -> None:
        if self._restore and self._ff < len(self._restore_recs):
            raise RuntimeError(f"restore: serving resumed after block {self._ff} but the log records "
                               f"{len(self._restore_recs)} blocks")

    # ================================================================================================ export
    def export_bundle(self) -> dict[str, Any]:
        assert self.swm is not None
        return export_repo_history(self.swm.root / "knowledge", self.store_dir)

    def learner_usage(self) -> dict[str, Any]:
        return self.swm.usage.as_dict() if self.swm is not None else {}


def _delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for role, u in b.items():
        out[role] = {k: round(u[k] - (a.get(role) or {}).get(k, 0), 6) for k in ("cost_usd", "calls", "prompt_tokens",
                                                                                  "cached_tokens",
                                                                                  "completion_tokens",
                                                                                  "reasoning_tokens")}
    return out


def _count(xs: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def move_aside(store_dir: str | Path) -> Path | None:
    """For a resume WITHOUT restore (v1 semantics: re-learn every block from an empty memory): move the old memory
    out of the way, keeping it."""
    p = Path(store_dir)
    if not p.exists():
        return None
    dest = p.with_name(p.name + ".prev_" + _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    shutil.move(str(p), str(dest))
    return dest
