"""ServeLearnBench adapters (Infini-AI-Lab/ServeLearnBench @ 57aa919, Apache-2.0).

Runs inside the ServeLearnBench venv. The official ``Runner``, acting agent, verifier and scoring are used
unchanged; our learners are ``Method`` subclasses (the public interface: ``context()`` returns text appended
to the system prompt, ``update()`` receives each block of 12 served episodes with their scalar scores).

Cheat fences (see archaeology/F1_servelearnbench.md §8), enforced here:
  * ``setup()`` keeps only agent-visible material (domain name, tool names) and drops the bundle reference;
    hidden rules, ground-truth task fields, the world DB and test sets are never touched.
  * ``context()`` reads only ``task.instruction`` (timestamp stripped for retrieval) and is pure: no state is
    mutated and test instructions are not cached. ``phase``/``window`` are ignored. Task ids are not used.
  * ``update()`` sees only ``EpisodeResult`` fields (instruction, timestamp, reward, record). Block sizes and
    call timing are not used.
  * The learner's prompts contain only those records (including the documentation text the agent itself
    read via ``read_docs``) and the learner's own memory. Notes baselines get exactly the same inputs.

Methods implemented:
  ``SWMMethod``   -- symbolic world model: map (LLM-free, parsed from records), rules with evidence, status,
                     validity times and an exploration agenda; prompt-only (skills rendered as procedures).
  ``NotesMethod`` -- Markdown memory notes appended after each block (expansive); with
                     ``consolidate_every`` > 0 the notes are periodically rewritten (bounded) -- the strong
                     notes baseline (G critique R4b).
"""
from __future__ import annotations

import dataclasses
import json
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from servelearnbench import protocol
from servelearnbench.methods import EpisodeResult, Method

from ..llm import LLMClient, Usage, extract_json
from ..store import RULE_KINDS, SWM, MapEntry, Rule, approx_tokens

_ACTION_RE = re.compile(r"^\s*action: ([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\s*$")
_OBS_RE = re.compile(r"^\s*observation: (.*)$")


def parse_record(record: str) -> list[dict[str, Any]]:
    """Parse protocol.episode_record text into [{action, args(dict|str), obs}] (LLM-free)."""
    steps: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in record.splitlines():
        m = _ACTION_RE.match(line)
        if m:
            try:
                args: Any = json.loads(m.group(2)) if m.group(2).strip() else {}
            except json.JSONDecodeError:
                args = m.group(2)
            cur = {"action": m.group(1), "args": args, "obs": ""}
            steps.append(cur)
            continue
        m = _OBS_RE.match(line)
        if m and cur is not None and not cur["obs"]:
            cur["obs"] = m.group(1)
    return steps


def compact_record(r: EpisodeResult, obs_chars: int = 400) -> str:
    """Record without the documentation the agent re-read (docs are agent-visible and cached in the map)."""
    steps = parse_record(r.record)
    lines = [f"[t={r.timestamp}] SCORE {round(100 * r.reward)}/100 | REQUEST: "
             f"{protocol.strip_timestamp(r.instruction)[:600]}"]
    for s in steps:
        a = json.dumps(s["args"], ensure_ascii=False) if not isinstance(s["args"], str) else s["args"]
        if s["action"] == "read_docs":
            lines.append(f"  read_docs({a[:120]})")
            continue
        lines.append(f"  {s['action']}({a[:300]}) -> {s['obs'][:obs_chars]}")
    if not steps:
        lines.append("  (no actions)\n" + r.record[-800:])
    return "\n".join(lines)


def _visible(bundle: dict[str, Any]) -> dict[str, Any]:
    meta = bundle.get("meta", {})
    tools = []
    for t in bundle.get("tools", []) or []:
        try:
            info = t.get_info()
            fn = info.get("function", info)
            tools.append({"name": fn.get("name"), "description": str(fn.get("description", ""))[:300]})
        except Exception:  # noqa: BLE001
            continue
    return {"domain": meta.get("domain", ""), "tools": tools}


class _DocsMixin:
    docs_seen: dict[str, str]

    """Documents the agent read (agent-visible); shown to the learner so it can tell where they are wrong."""

    def _collect_docs(self, results: list[EpisodeResult]) -> None:
        for r in results:
            for s in parse_record(r.record):
                if s["action"] == "read_docs" and isinstance(s["args"], dict) and s["obs"]:
                    key = f"{getattr(self, 'domain', '')}|" + json.dumps(s["args"], sort_keys=True)
                    if key not in self.docs_seen and not s["obs"].lower().startswith("error"):
                        self.docs_seen[key] = s["obs"][:1500]

    def _docs_text(self, limit: int = 9000) -> str:
        out, n = [], 0
        pre = f"{getattr(self, 'domain', '')}|"
        for k, v in sorted(self.docs_seen.items()):
            if not k.startswith(pre):
                continue  # documents of another job (multi-scenario retention runs)
            line = f"read_docs({k[len(pre):]}): {v}"
            if n + len(line) > limit:
                break
            out.append(line)
            n += len(line)
        return "\n".join(out) or "(none read yet)"


# ----------------------------------------------------------------------------- SWM method

SLB_RULE_PROMPT = """You maintain a SYMBOLIC WORLD MODEL of a customer-operations job ({domain}). The written documents the agent
reads may be WRONG or OUTDATED; the true policy is hidden and can CHANGE over time (the "t=" stream position orders
events). The only feedback is the score of each served request (100 = fully correct, 0 = wrong final decision/answer
or wrong state change). From the block of episodes below, update a SMALL set of explicit, general, checkable rules
that predict which decision/answer scores 100 in which situation.

How to reason:
- Compare episodes: what distinguishes 100s from 0s? Use concrete attributes the agent can observe with its tools
  (category, region, amount thresholds, verification, standing, tier, payment method, item type, dates...).
- A 0 tells you the chosen decision/answer was wrong for that situation, not what the right one is. When the right
  one is unknown, record an EXPERIMENT: the situation, what already failed, and which untested alternative to try next
  (enumerate the alternatives the tools allow, e.g. approve / deny(code) / escalate(code) / a different refusal code).
- If an existing rule's prediction failed on a NEWER episode after earlier support, the policy may have CHANGED.
  Claim a change ("changed": true) only when the SAME kind of situation scored 100 with the old decision earlier
  and 0 with it later; a hypothesis that was simply wrong is revised with "changed": false. Keep thresholds as
  intervals bracketed by evidence (e.g. "limit is between 600 and 650").
- State the scope of each rule: exactly when it applies AND when it does not (which attributes it depends on).
- When an episode passed by following the written documents, record nothing unless it confirms or contradicts a rule.
- Rules must be about the world (policies, thresholds, codes, how the software behaves), not about this block.
- Keep the whole rule set short: merge/generalise instead of adding near-duplicates.

WRITTEN DOCUMENTS the agent read (agent-visible; possibly wrong or outdated):
{docs}

CURRENT RULES (id | kind | status | conf | +evidence/-evidence | valid_from | text):
{rules}

CURRENT EXPERIMENTS (open questions):
{experiments}

NEW EPISODES (this block):
{episodes}

Return JSON:
{{"analysis": "<3-6 sentences>",
 "edits": [
  {{"op": "add", "kind": one of {kinds}, "statement": "...", "when": "<observable situation>", "then": "<decision / answer / code>", "confidence": 0-1, "evidence": [<t values>]}},
  {{"op": "revise", "id": "R0003", "statement": "...", "when": "...", "then": "...", "confidence": ..., "evidence": [...], "changed": true|false}},
  {{"op": "merge", "ids": ["R0001","R0004"], "statement": "...", "when": "...", "then": "...", "kind": "..."}},
  {{"op": "support", "id": "R0002", "evidence": [...]}},
  {{"op": "contradict", "id": "R0005", "evidence": [...], "reason": "..."}},
  {{"op": "retire", "id": "R0006", "reason": "..."}}
 ],
 "experiments": [{{"situation": "...", "failed": ["..."], "try_next": "...", "evidence": [<t values>]}}],
 "resolved_experiments": ["<situation text of experiments now answered by a rule>"]}}
At most 8 edits and 6 open experiments in total (replace the list of experiments entirely)."""


# swm_v2: a change claim must cite the newer failing episode and the decision the agent actually took there; the claim is
# checked mechanically against that episode's parsed actions (LLM-free) before the old rule is retired.
SLB_RULE_PROMPT_V2 = SLB_RULE_PROMPT.replace(
    '''"evidence": [...], "changed": true|false}},''',
    '''"evidence": [...], "changed": true|false, "failed_with": {{"t": <t of the NEWER episode where the old decision scored 0>, "action": "<the decision the agent actually took there, e.g. deny_case(corridor_blocked)>"}} (required when changed is true)}},''')


class _RestoreMixin:
    """Resume after a crash WITHOUT re-learning (opt-in, `enable_restore`).

    The official Runner resumes by replaying `update()` over every completed serving block, which for an LLM learner
    re-runs (and re-rolls) all of its learning. With restore enabled, replayed blocks that the learner's own log
    already records are fast-forwarded with no LLM call (only the LLM-free document collection is redone), and after
    the last logged block the learner's saved state is loaded. Each replayed block must match its logged block
    (block number and t_max), and the loaded state must render exactly the context text the log recorded for that
    block, or the run stops. Blocks the rows contain but the log does not (a crash inside update) are learned
    normally. The learner itself is unchanged; this only restores what it had already learned."""

    _restore_recs: list[dict[str, Any]] = []
    n_blocks: int
    log_path: Path

    def enable_restore(self) -> int:
        recs = [json.loads(x) for x in self.log_path.open()] if self.log_path.exists() else []
        recs = [r for r in recs if isinstance(r.get("block"), int)]  # drop learner-call error lines ("block": "t12")
        while recs and not self._restorable(recs[-1]):
            recs.pop()  # crashed between writing the log line and saving the state: learn that block again
        self._restore_recs = recs
        return len(recs)

    def _restorable(self, rec: dict[str, Any]) -> bool:
        return True

    def _load_state(self, rec: dict[str, Any]) -> None:
        raise NotImplementedError

    def _fast_forward(self, results: list[EpisodeResult]) -> bool:
        if self.n_blocks >= len(self._restore_recs):
            return False
        rec = self._restore_recs[self.n_blocks]
        t_max = max(r.timestamp for r in results)
        if rec.get("block") != self.n_blocks + 1 or rec.get("t_max") != t_max:
            raise RuntimeError(f"restore: replayed block {self.n_blocks + 1} (t_max {t_max}) does not match the "
                               f"logged block {rec.get('block')} (t_max {rec.get('t_max')})")
        self.n_blocks += 1
        self._collect_docs(results)  # type: ignore[attr-defined]
        if self.n_blocks == len(self._restore_recs):
            self._load_state(rec)
            ctx = self._restored_context()
            if ctx != rec.get("context_text", ""):
                raise RuntimeError(f"restore: state loaded for block {self.n_blocks} does not render the logged "
                                   "context text")
            print(f"[restore] {self.n_blocks} blocks restored from {self.log_path.parent} (no re-learning)",
                  flush=True)
        return True

    def _restored_context(self) -> str:
        raise NotImplementedError

    def _assert_restored(self) -> None:
        if self._restore_recs and self.n_blocks < len(self._restore_recs):
            raise RuntimeError(f"restore: serving resumed after block {self.n_blocks} but the log records "
                               f"{len(self._restore_recs)} blocks")


class SWMMethod(_RestoreMixin, _DocsMixin, Method):
    name = "swm"
    learns = True

    def __init__(self, learn_llm: LLMClient, store_dir: str | Path, *, block_size: int = 12,
                 use_map: bool = True, use_rules: bool = True, use_experiments: bool = True,
                 consolidate_every: int = 8, max_rules: int = 30, label: str = "swm", verify_changes: bool = False,
                 learn_max_tokens: int = 12000, learn_retries: int = 0) -> None:
        self.llm = learn_llm
        self.block_size = block_size
        self.store_dir = Path(store_dir)
        self.use_map = use_map
        self.use_rules = use_rules
        self.use_experiments = use_experiments
        self.consolidate_every = consolidate_every
        self.max_rules = max_rules
        self.learn_max_tokens = learn_max_tokens  # reasoning + answer budget per learner call
        self.learn_retries = learn_retries  # extra attempts for a learner call with no usable answer (0 = registered runs)
        self.retries_used = 0
        self.verify_changes = verify_changes  # swm_v2
        self._block: list[EpisodeResult] = []
        self.name = label
        self.swm = SWM()
        self._exps: dict[str, list[dict[str, Any]]] = {}  # open questions per job (domain)
        self.docs_seen: dict[str, str] = {}  # "domain|read_docs args" -> text (agent-visible documentation)
        self.usage = Usage()
        self.n_blocks = 0
        self.domain = ""
        self._lock = threading.Lock()
        self._rendered: str = ""
        self.log_path = self.store_dir / "learning_log.jsonl"

    @property
    def experiments(self) -> list[dict[str, Any]]:
        return self._exps.setdefault(self.domain, [])

    @experiments.setter
    def experiments(self, v: list[dict[str, Any]]) -> None:
        self._exps[self.domain] = v

    # -- interface ------------------------------------------------------------------
    def setup(self, bundle: dict[str, Any]) -> None:  # deliberately NOT super().setup(bundle)
        vis = _visible(bundle)
        self.domain = vis["domain"]
        self.tool_names = [t["name"] for t in vis["tools"]]
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._render()

    def context(self, task: Any, phase: str, window: int) -> str:
        self._assert_restored()
        return self._rendered  # pure: same frozen text for every episode until the next update()

    def update(self, results: list[EpisodeResult]) -> None:
        with self._lock:
            if self._fast_forward(results):
                return
            self.n_blocks += 1
            before = self.usage.cost_usd
            retries_before = self.retries_used
            rec: dict[str, Any] = {"block": self.n_blocks, "t_max": max(r.timestamp for r in results),
                                   "n": len(results), "mean_reward": sum(r.reward for r in results) / len(results)}
            ep_id = f"t{rec['t_max']}"
            for r in results:
                self.swm.episodes_seen.append(f"t{r.timestamp}")
            self._collect_docs(results)
            if self.use_map:
                self._learn_map(results, ep_id)
            if self.use_rules:
                self._learn_rules(results, ep_id, rec)
                if self.consolidate_every and self.n_blocks % self.consolidate_every == 0:
                    self._consolidate(ep_id, rec)
            rec["learn_cost_usd"] = self.usage.cost_usd - before
            if self.learn_retries:
                rec["retries"] = self.retries_used - retries_before
            rec["size"] = self.swm.size_stats()
            rec["experiments"] = len(self.experiments)
            self._render()
            rec["context_tokens"] = approx_tokens(self._rendered) if self._rendered else 0
            rec["context_text"] = self._rendered  # exact text injected until the next update (for transplants)
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self.swm.save(self.store_dir / "swm", snapshot=True)
            (self.store_dir / "swm" / "experiments.json").write_text(json.dumps(self._exps, indent=1))

    # -- restore (see _RestoreMixin) ---------------------------------------------------
    def _snapshot_path(self, rec: dict[str, Any]) -> Path:
        z = rec.get("size") or {}
        return self.store_dir / "swm" / "snapshots" / f"swm_v{z.get('version', -1):05d}_ep{z.get('episodes', -1):04d}.json"

    def _restorable(self, rec: dict[str, Any]) -> bool:
        return self._snapshot_path(rec).exists()

    def _load_state(self, rec: dict[str, Any]) -> None:
        self.swm = SWM.from_dict(json.loads(self._snapshot_path(rec).read_text()))
        ex = self.store_dir / "swm" / "experiments.json"
        self._exps = json.loads(ex.read_text()) if ex.exists() else {}
        self._render()

    def _restored_context(self) -> str:
        return self._rendered

    def row_extra(self, task: Any, phase: str, window: int) -> dict:
        return {"swm_version": self.swm.version, "swm_rules": len(self.swm.active_rules(self.domain)),
                "swm_context_tokens": approx_tokens(self._rendered) if self._rendered else 0}

    def config(self) -> dict:
        return {"method": self.name, "learner_model": self.llm.alias, "block_size": self.block_size,
                "use_map": self.use_map, "use_rules": self.use_rules, "use_experiments": self.use_experiments,
                "consolidate_every": self.consolidate_every, "max_rules": self.max_rules,
                "learn_max_tokens": self.learn_max_tokens, "learn_retries": self.learn_retries}

    # -- map (LLM-free) ----------------------------------------------------------------
    def _learn_map(self, results: list[EpisodeResult], ep_id: str) -> None:
        for r in results:
            for s in parse_record(r.record):
                a = s["action"]
                if a == "read_docs":
                    continue
                m = self.swm.map.get(a)
                if m is None:
                    m = MapEntry(action=a)
                    self.swm.apply("add", "map", a, m, episode=ep_id, reason="first observed in a record")
                m.n_calls += 1
                if isinstance(s["args"], dict):
                    for k, v in s["args"].items():
                        if k not in m.args:
                            m.args[k] = f"e.g. {json.dumps(v)[:40]}"
                obs = s["obs"].strip()
                if obs.startswith("{"):
                    try:
                        keys = list(json.loads(obs).keys())
                        m.returns = "JSON with keys: " + ", ".join(keys[:15])
                    except (json.JSONDecodeError, AttributeError):
                        pass
                low = obs.lower()
                if low.startswith("error") or '"error"' in low[:40]:
                    m.n_errors += 1
                    pat = obs[:80]
                    if not any(e["pattern"] == pat for e in m.errors):
                        m.errors = (m.errors + [{"pattern": pat, "cause": "", "fix": ""}])[-5:]
                if not m.evidence or m.evidence[-1] != ep_id:
                    m.evidence = (m.evidence + [ep_id])[-10:]
        # typical action order (workflow) from passing episodes
        seqs = Counter()
        for r in results:
            if r.reward >= 1:
                seq = tuple(s["action"] for s in parse_record(r.record) if s["action"] != "read_docs")
                if seq:
                    seqs[seq] += 1
        if seqs:
            wf = self.swm.meta.setdefault("workflows_by_domain", {}).setdefault(self.domain, {})
            for seq, n in seqs.items():
                k = " -> ".join(seq)
                wf[k] = wf.get(k, 0) + n

    # -- rules ---------------------------------------------------------------------------
    def _rules_table(self) -> str:
        rs = self.swm.active_rules(self.domain)
        return "\n".join(
            f"{r.id} | {r.kind} | {r.status} | {r.confidence:.2f} | +{len(r.evidence_for)}/-{len(r.evidence_against)} | "
            f"{r.valid_from or '-'} | {r.text()}" for r in rs) or "(none yet)"

    def _learn_rules(self, results: list[EpisodeResult], ep_id: str, rec: dict[str, Any]) -> None:
        eps = "\n\n".join(compact_record(r) for r in sorted(results, key=lambda r: r.timestamp))
        exps = "\n".join(f"- {e.get('situation')} | failed: {e.get('failed')} | try next: {e.get('try_next')}"
                         for e in self.experiments) or "(none)"
        self._block = list(results)
        tmpl = SLB_RULE_PROMPT_V2 if self.verify_changes else SLB_RULE_PROMPT
        prompt = tmpl.format(domain=self.domain, docs=self._docs_text(), rules=self._rules_table(),
                                        experiments=exps,
                                        episodes=eps[:60000], kinds=list(RULE_KINDS))
        out = self._call(prompt, "learn_rules", ep_id, max_tokens=self.learn_max_tokens)
        if not isinstance(out, dict):
            rec["error"] = "unparseable learner output"
            return
        rec["analysis"] = str(out.get("analysis", ""))[:1500]
        rec["edits"] = self._apply_edits(out.get("edits") or [], ep_id)
        if self.use_experiments and isinstance(out.get("experiments"), list):
            self.experiments = [e for e in out["experiments"] if isinstance(e, dict)][:6]
        rec["experiments_list"] = self.experiments

    def _unverified_change(self, e: dict[str, Any], old: Rule) -> str:
        """'' if the change claim is backed by this block's records, else the reason it is not (swm_v2, LLM-free).
        Checks: the cited episode is in this block and scored below 100; the agent actually took the cited decision
        there (action name, and reason code if one is given); that decision is the one the old rule prescribed."""
        fw = e.get("failed_with") if isinstance(e.get("failed_with"), dict) else {}
        try:
            t = int(str(fw.get("t", "")).lstrip("t"))
        except ValueError:
            return "no failing episode cited"
        ep = next((r for r in self._block if int(r.timestamp) == t), None)
        if ep is None:
            return f"t{t} is not in this block"
        if ep.reward >= 1.0:
            return f"t{t} scored 100"
        m = re.match(r"\s*([A-Za-z_]+)\s*(?:\((.*)\))?", str(fw.get("action", "")))
        if not m:
            return "no action named"
        name, code = m.group(1), (m.group(2) or "").split("=")[-1].strip(" '\"")
        taken = [s_ for s_ in parse_record(ep.record) if s_["action"] == name]
        if not taken:
            return f"t{t}: the agent never called {name}"
        if code and not any(code in json.dumps(s_["args"]) for s_ in taken):
            return f"t{t}: {name} was not called with {code}"
        rule_text = f"{old.statement} {old.then}"
        if name not in rule_text and (not code or code not in rule_text):
            return f"{old.id} does not prescribe {name}({code})"
        return ""

    def _mine(self, rid: Any) -> bool:
        """A rule this job may edit: it exists and belongs to the current domain (or is global)."""
        r = self.swm.rules.get(rid) if isinstance(rid, str) else None
        return r is not None and r.domain in ("", self.domain)

    def _apply_edits(self, edits: list[Any], ep_id: str) -> list[dict[str, Any]]:
        done = []
        for e in edits[:10]:
            if not isinstance(e, dict):
                continue
            op = e.get("op")
            ev = [f"t{x}" for x in (e.get("evidence") or []) if isinstance(x, (int, str))][:12]
            try:
                if op == "add":
                    rid = self.swm.new_rule_id()
                    r = Rule(id=rid, kind=e.get("kind") if e.get("kind") in RULE_KINDS else "policy",
                             statement=str(e.get("statement", ""))[:400], when=str(e.get("when", ""))[:300],
                             then=str(e.get("then", ""))[:300], confidence=_clip(e.get("confidence")),
                             evidence_for=ev, source_model=self.llm.alias, valid_from=ev[0] if ev else ep_id,
                             domain=self.domain)
                    if r.statement:
                        self.swm.apply("add", "rule", rid, r, episode=ep_id, reason="induced from block",
                                       model=self.llm.alias)
                        done.append({"op": "add", "id": rid, "text": r.text()})
                elif op == "revise" and self._mine(e.get("id")):
                    old = self.swm.rules[e["id"]]
                    if e.get("changed") and self.verify_changes:
                        why = self._unverified_change(e, old)
                        if why:
                            old.evidence_against = (old.evidence_against + ev)[-20:]
                            done.append({"op": "rejected_change", "id": old.id, "why": why})
                            continue
                    if e.get("changed"):  # policy change: keep the old version, add a dated new one
                        rid = self.swm.new_rule_id()
                        r = dataclasses.replace(old, id=rid, statement=str(e.get("statement") or old.statement)[:400],
                                                when=str(e.get("when", old.when))[:300],
                                                then=str(e.get("then", old.then))[:300],
                                                confidence=_clip(e.get("confidence", 0.6)), evidence_for=ev,
                                                evidence_against=[], status="hypothesis", version=1,
                                                supersedes=[old.id], superseded_by=None,
                                                valid_from=ev[0] if ev else ep_id)
                        self.swm.apply("add", "rule", rid, r, episode=ep_id,
                                       reason=f"policy changed; supersedes {old.id}", model=self.llm.alias)
                        old.superseded_by = rid
                        self.swm.apply("retire", "rule", old.id, None, episode=ep_id,
                                       reason=f"superseded by {rid} (change)", model=self.llm.alias)
                        done.append({"op": "change", "id": rid, "from": old.id, "text": r.text()})
                    else:
                        new = dataclasses.replace(old, statement=str(e.get("statement") or old.statement)[:400],
                                                  when=str(e.get("when", old.when))[:300],
                                                  then=str(e.get("then", old.then))[:300],
                                                  confidence=_clip(e.get("confidence", old.confidence)),
                                                  evidence_for=(old.evidence_for + ev)[-20:], version=old.version + 1)
                        self.swm.apply("update", "rule", old.id, new, episode=ep_id, reason="revised",
                                       model=self.llm.alias)
                        done.append({"op": "revise", "id": old.id, "text": new.text()})
                elif op == "merge":
                    ids = [i for i in (e.get("ids") or []) if self._mine(i)]
                    if len(ids) < 2:
                        continue
                    olds = [self.swm.rules[i] for i in ids]
                    rid = self.swm.new_rule_id()
                    r = Rule(id=rid, kind=e.get("kind") if e.get("kind") in RULE_KINDS else olds[0].kind,
                             statement=str(e.get("statement", ""))[:400], when=str(e.get("when", ""))[:300],
                             then=str(e.get("then", ""))[:300],
                             evidence_for=sorted({x for o in olds for x in o.evidence_for})[-20:],
                             evidence_against=sorted({x for o in olds for x in o.evidence_against})[-20:],
                             confidence=max(o.confidence for o in olds), supersedes=ids,
                             status="supported" if any(o.status == "supported" for o in olds) else "hypothesis",
                             source_model=self.llm.alias, valid_from=min((o.valid_from for o in olds), default=""),
                             domain=self.domain)
                    if not r.statement:
                        continue
                    self.swm.apply("add", "rule", rid, r, episode=ep_id, reason=f"merge of {ids}",
                                   model=self.llm.alias)
                    for i in ids:
                        self.swm.rules[i].superseded_by = rid
                        self.swm.apply("retire", "rule", i, None, episode=ep_id, reason=f"merged into {rid}")
                    done.append({"op": "merge", "id": rid, "from": ids, "text": r.text()})
                elif op in ("support", "contradict") and self._mine(e.get("id")):
                    r = self.swm.rules[e["id"]]
                    new = dataclasses.replace(r)
                    if op == "support":
                        new.evidence_for = (r.evidence_for + (ev or [ep_id]))[-20:]
                        new.confidence = min(0.99, r.confidence + 0.1)
                        if len(new.evidence_for) >= 2 and len(new.evidence_for) > 2 * len(new.evidence_against):
                            new.status = "supported"
                    else:
                        new.evidence_against = (r.evidence_against + (ev or [ep_id]))[-20:]
                        new.confidence = max(0.05, r.confidence - 0.25)
                        if len(new.evidence_against) >= max(2, len(new.evidence_for)):
                            new.status = "refuted"
                    self.swm.apply("update", "rule", r.id, new, episode=ep_id, reason=op, model=self.llm.alias)
                    done.append({"op": op, "id": r.id})
                elif op == "retire" and self._mine(e.get("id")):
                    self.swm.apply("retire", "rule", e["id"], None, episode=ep_id,
                                   reason=str(e.get("reason", ""))[:200], model=self.llm.alias)
                    done.append({"op": "retire", "id": e["id"]})
            except Exception as ex:  # noqa: BLE001
                done.append({"op": op, "error": str(ex)[:200]})
        return done

    def _consolidate(self, ep_id: str, rec: dict[str, Any]) -> None:
        rs = self.swm.active_rules(self.domain)
        if len(rs) < 6:
            return
        prompt = ("Compress this rule set for a customer-operations job without losing any distinct mechanism, "
                  "threshold, refusal code or exception that still has evidence. Merge duplicates and families of "
                  "specific rules into general parameterised rules; retire rules that are subsumed or whose "
                  "evidence is mostly against them. Rules are listed as id | kind | status | conf | +ev/-ev | "
                  f"valid_from | text.\n\n{self._rules_table()}\n\nReturn JSON {{\"edits\": [ ... ]}} using ops "
                  "merge (ids, statement, when, then, kind) and retire (id, reason) only.")
        out = self._call(prompt, "consolidate", ep_id, max_tokens=max(8000, self.learn_max_tokens * 2 // 3))
        if isinstance(out, dict):
            rec["consolidation"] = self._apply_edits(out.get("edits") or [], ep_id)

    # -- rendering -----------------------------------------------------------------------
    def _render(self) -> None:
        parts: list[str] = []
        if self.use_rules:
            rs = sorted(self.swm.active_rules(self.domain), key=lambda r: (-r.confidence, r.id))[: self.max_rules]
            if rs:
                parts.append("# Learned operating knowledge (from YOUR OWN past served requests and their scores)\n"
                             "The written documents can be wrong or out of date. Where a rule below is SUPPORTED "
                             "by evidence it overrides the documents; HYPOTHESES are best guesses. Otherwise follow "
                             "the documents.")
                for r in rs:
                    last = _last_t(r.evidence_for)
                    seen = f", last confirmed t{last}" if last is not None else ""
                    parts.append(f"- [{r.status}, conf {r.confidence:.2f}, since {r.valid_from or '?'}{seen}] "
                                 f"{r.text()}")
        if self.use_rules and self.use_experiments and self.experiments:
            parts.append("# Open questions (earlier choices scored 0 in these situations; when you meet one, do "
                         "NOT repeat a failed choice -- try the suggested alternative)")
            for e in self.experiments:
                parts.append(f"- When {e.get('situation')}: failed before: {e.get('failed')}; try: {e.get('try_next')}")
        if self.use_map and self.swm.map:
            parts.append("# Map of the tools (learned from use)")
            mine = [m for m in self.swm.map.values()
                    if not getattr(self, "tool_names", None) or m.action in self.tool_names or m.action == "finish"]
            for m in sorted(mine, key=lambda m: -m.n_calls)[:15]:
                bits = [f"args {list(m.args)}" if m.args else "", m.returns]
                if m.errors:
                    bits.append("errors seen: " + "; ".join(e["pattern"] for e in m.errors[:2]))
                parts.append(f"- {m.action}: " + " | ".join(b for b in bits if b))
            wf = (self.swm.meta.get("workflows_by_domain") or {}).get(self.domain) or {}
            if wf:
                top = sorted(wf.items(), key=lambda kv: -kv[1])[:3]
                parts.append("Typical successful action sequences: " + " || ".join(f"{k} (x{n})" for k, n in top))
        self._rendered = "\n".join(parts)

    # -- llm -------------------------------------------------------------------------------
    def _call(self, prompt: str, purpose: str, ep_id: str, max_tokens: int = 8000) -> Any:
        """One learner call. A call that fails or returns no parseable JSON (e.g. reasoning used the whole token
        budget) is asked again up to ``learn_retries`` times (default 0: the behaviour of every registered run)."""
        for attempt in range(1 + self.learn_retries):
            if attempt:
                self.retries_used += 1
            try:
                res = self.llm.chat([{"role": "user", "content": prompt}], purpose=purpose, max_tokens=max_tokens,
                                    json_mode=True, meta={"block": ep_id, "attempt": attempt})
            except Exception as e:  # noqa: BLE001
                with self.log_path.open("a") as f:
                    f.write(json.dumps({"error": f"{purpose}: {e}", "block": ep_id, "attempt": attempt}) + "\n")
                continue
            self.usage.add(res.usage)
            try:
                return extract_json(res.text)
            except ValueError:
                continue
        return None


# ----------------------------------------------------------------------------- notes baseline

NOTES_PROMPT = """You keep a Markdown notes file of lessons for a customer-operations job ({domain}). The written documents
may be wrong or outdated and the true policy can change over time. Below are your latest served requests with the
score each received (100 = correct, 0 = wrong). Write NEW bullet-point notes worth remembering for future requests
(what scored 0 and what scored 100, in which situations, what to do differently). Do not repeat notes already present.

WRITTEN DOCUMENTS the agent read (possibly wrong or outdated):
{docs}

CURRENT NOTES:
{notes}

NEW EPISODES:
{episodes}

Reply with only the new bullet points, or NONE."""

NOTES_REWRITE = """Rewrite these Markdown notes for a customer-operations job into a concise, organised version of at most
{limit} words. Keep every distinct lesson, threshold, code and exception; where later notes contradict earlier ones,
keep the later one and say so with its stream position. Reply with only the notes.

{notes}"""


NOTES_HEADER = "# Your notes from past served requests\n"


class NotesMethod(_RestoreMixin, _DocsMixin, Method):
    name = "notes"
    learns = True

    def __init__(self, learn_llm: LLMClient, store_dir: str | Path, *, block_size: int = 12,
                 consolidate_every: int = 0, word_limit: int = 700, scoped: bool = False,
                 learn_max_tokens: int = 6000, learn_retries: int = 0) -> None:
        self.llm = learn_llm
        self.block_size = block_size
        self.learn_max_tokens = learn_max_tokens  # reasoning + answer budget per notes call (6000 in runs before 09:10)
        self.learn_retries = learn_retries  # extra attempts for a notes call with an empty answer (0 = registered runs)
        self.retries_used = 0
        self.consolidate_every = consolidate_every
        self.word_limit = word_limit
        self.scoped = scoped  # one notes file per job (domain): the fair control for SWM's domain-scoped rules
        self.name = ("notes_consolidated" if consolidate_every else "notes") + ("_scoped" if scoped else "")
        self.store_dir = Path(store_dir)
        self._notes: dict[str, str] = {}
        self.docs_seen: dict[str, str] = {}
        self.usage = Usage()
        self.n_blocks = 0
        self.domain = ""
        self.log_path = self.store_dir / "learning_log.jsonl"

    @property
    def notes(self) -> str:
        return self._notes.get(self.domain if self.scoped else "", "")

    @notes.setter
    def notes(self, v: str) -> None:
        self._notes[self.domain if self.scoped else ""] = v

    def setup(self, bundle: dict[str, Any]) -> None:
        self.domain = _visible(bundle)["domain"]
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def context(self, task: Any, phase: str, window: int) -> str:
        self._assert_restored()
        return self._context()

    def _context(self) -> str:
        return (NOTES_HEADER + self.notes) if self.notes else ""

    # -- restore (see _RestoreMixin): unscoped notes ARE the logged context text minus its header ---------------
    def _load_state(self, rec: dict[str, Any]) -> None:
        if self.scoped:
            raise NotImplementedError("restore is implemented for unscoped notes only")
        ctx = rec.get("context_text", "")
        self.notes = ctx[len(NOTES_HEADER):] if ctx.startswith(NOTES_HEADER) else ""

    def _restored_context(self) -> str:
        return self._context()

    def update(self, results: list[EpisodeResult]) -> None:
        if self._fast_forward(results):
            return
        self.n_blocks += 1
        before = self.usage.cost_usd
        self._collect_docs(results)
        eps = "\n\n".join(compact_record(r) for r in sorted(results, key=lambda r: r.timestamp))
        retries_before = self.retries_used
        prompt = NOTES_PROMPT.format(domain=self.domain, docs=self._docs_text(), notes=self.notes or "(empty)",
                                     episodes=eps[:60000])
        added = self._ask(prompt, "learn_notes")
        if added and added.upper() != "NONE":
            self.notes = (self.notes + f"\n<!-- after t={max(r.timestamp for r in results)} -->\n" + added).strip()
        rewritten = False
        if self.consolidate_every and self.n_blocks % self.consolidate_every == 0 and self.notes:
            text = self._ask(NOTES_REWRITE.format(limit=self.word_limit, notes=self.notes), "consolidate_notes")
            if text:
                self.notes = text
                rewritten = True
        rec = {"block": self.n_blocks, "t_max": max(r.timestamp for r in results),
               "mean_reward": sum(r.reward for r in results) / len(results),
               "learn_cost_usd": self.usage.cost_usd - before, "context_tokens": approx_tokens(self.notes) if self.notes else 0,
               "rewritten": rewritten, "added": added[:3000],
               "context_text": self._context()}
        if self.learn_retries:
            rec["retries"] = self.retries_used - retries_before
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        (self.store_dir / "notes.md").write_text(self.notes if not self.scoped else
                                                 "\n\n".join(f"# {d}\n{t}" for d, t in self._notes.items()))

    def _ask(self, prompt: str, purpose: str) -> str:
        """One notes call; returns the stripped answer ("" if none). A failed call or an empty answer (e.g. reasoning
        used the whole token budget) is asked again up to ``learn_retries`` times (default 0, as in registered runs)."""
        for attempt in range(1 + self.learn_retries):
            if attempt:
                self.retries_used += 1
            try:
                res = self.llm.chat([{"role": "user", "content": prompt}], purpose=purpose,
                                    max_tokens=self.learn_max_tokens, meta={"attempt": attempt})
            except Exception as e:  # noqa: BLE001
                print(f"[notes] {purpose} call failed: {e}", flush=True)
                continue
            self.usage.add(res.usage)
            if res.text.strip():
                return res.text.strip()
        return ""

    def row_extra(self, task: Any, phase: str, window: int) -> dict:
        return {"notes_tokens": approx_tokens(self.notes) if self.notes else 0}

    def config(self) -> dict:
        return {"method": self.name, "learner_model": self.llm.alias, "block_size": self.block_size,
                "consolidate_every": self.consolidate_every, "word_limit": self.word_limit, "scoped": self.scoped,
                "learn_max_tokens": self.learn_max_tokens, "learn_retries": self.learn_retries}


class TransplantMethod(Method):
    """Analysis-only: test another run's memory, frozen, with a different executor. On window w's test set it injects
    exactly the text the SOURCE learner injected on that same test set (``context_text`` after the source's last
    serving block of window w, read from its learning log). It learns nothing and runs no serving episodes.
    Unlike the learners, it uses the window index -- only to pick which source snapshot the source itself used on that
    window's tests; the snapshot content is fixed by the source run. Measures "memory built by model X, executed by
    model Y" (G critique: builder vs executor confound)."""

    name = "transplant"
    learns = False

    def __init__(self, source_log: str | Path, label: str = "transplant", block_size: int = 12) -> None:
        self.name = label
        lines = [json.loads(line) for line in Path(source_log).read_text().splitlines() if line.strip()]
        self.contexts = [x.get("context_text", "") for x in lines if isinstance(x.get("block"), int)]  # skip error lines
        self.src_block_size = block_size
        self.cum_blocks: dict[int, int] = {}
        self.usage = Usage()

    def setup(self, bundle: dict[str, Any]) -> None:
        per_w: dict[int, int] = defaultdict(int)
        for t in bundle["serving"]:
            per_w[t.z["window"]] += 1
        c = 0
        for w in sorted(per_w):
            c += -(-per_w[w] // self.src_block_size)  # blocks restart at each window
            self.cum_blocks[w] = c
        if c != len(self.contexts):
            raise RuntimeError(f"source log has {len(self.contexts)} blocks, stream has {c}")

    def context(self, task: Any, phase: str, window: int) -> str:
        return self.contexts[self.cum_blocks[window] - 1]

    def config(self) -> dict:
        return {"method": self.name, "n_source_blocks": len(self.contexts)}


def _last_t(evidence: list[str]) -> int | None:
    ts = []
    for e in evidence:
        try:
            ts.append(int(str(e).lstrip("t")))
        except ValueError:
            continue
    return max(ts) if ts else None


def _clip(x: Any) -> float:
    try:
        return max(0.05, min(0.99, float(x)))
    except (TypeError, ValueError):
        return 0.5
