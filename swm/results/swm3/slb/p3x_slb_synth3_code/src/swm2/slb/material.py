"""Block-level L2 material and instructions for ServeLearnBench (one learner session per block of 12 episodes).

What the learner sees is what v1's learner sees -- the block's episode records with their scalar scores and the
documentation text the agent itself read -- plus what v2 derives from those same records without an LLM (world-model
surprises and rules from the L0 replay, the docket, the repository index). The episode text uses v1's
``compact_record`` truncation (request 600 chars, arguments 300, observations 400; ``read_docs`` calls shown by their
arguments only, the documents once in their own section, 9,000 chars as in v1) with evidence ids added. The whole
episode section is capped at 60,000 characters as in v1.

The instructions merge the v2 L2 instructions (``swm2.learner.levels.L2_INSTRUCTIONS``: tools, evidence, rule
language) with v1's domain-general SLB guidance (``SLB_RULE_PROMPT``: compare 100s with 0s, a 0 says what was wrong
not what is right, claim a change only on old-success/new-failure of the same situation, thresholds as intervals,
state the scope) and one protocol fact: the executor sees only one-line briefs (push-only), so a brief must state
the whole rule. Nothing in it is specific to any banking or retail policy.
"""
from __future__ import annotations

import json
from typing import Any

from swm2.knowledge import learner_index
from swm2.knowledge.schema import ACTIVE_STATUSES
from swm2.wm import WorldModel

from .blocks import VisibleEpisode, episode_entry_id

EPISODES_CHARS = 60000  # v1: episodes[:60000]
DOCS_CHARS = 9000  # v1: _docs_text(limit=9000)

SLB_L2_INSTRUCTIONS = """You maintain the knowledge repository and the world model of an agent that does a customer-operations job ({domain})
again and again. After each block of served requests you get the block as the agent saw it: each request, the agent's
actions and observations, and the score the request received (100 = fully correct, 0 = wrong final decision/answer
or wrong state change; no reasons are given). You also get the documents the agent read -- they may be WRONG or
OUTDATED: the true policy is hidden and can CHANGE over time ("t" is the stream position and orders events) -- plus
the world model's surprises in this block, its rules, the open questions and an index of the repository.

The agent will NOT see this material, entry bodies or any tool. Before each request it receives only a short briefing:
repository entries as "[id] brief" lines, and the open questions. So every fact or rule must be stated completely in
its one-line brief: the observable situation (attributes the agent can check with its tools), the decision, answer or
code to use, and where it does not apply.

How to reason (from the scores alone):
- Compare episodes: what distinguishes 100s from 0s? Use concrete attributes the agent observes with its tools.
- A 0 tells you the chosen decision/answer was wrong for that situation, not what the right one is. When the right one
  is unknown, open a question (kn_open_question) naming the situation, what already failed, and which untested
  alternative the tools allow should be tried next.
- Check claims against the record before writing them: wm_test_hypothesis scores a when/then rule on every recorded
  transition; target "reward" on the decision action predicts the score as a fraction (1.0 or 0.0). wm_add_hypotheses
  adds rules that pass the mechanical gate; a fact or rule entry may carry hypothesis_id, which makes it checkable.
- If an entry held on earlier episodes and fails on NEWER ones in the same kind of situation, the policy may have
  CHANGED: kn_supersede it (the old version is kept and linked, as dated drift) citing the newer episodes. A claim that
  was simply wrong is contradicted (kn_contradict) or superseded without claiming a change. Keep thresholds as
  intervals bracketed by evidence (e.g. "between 600 and 650").
- Confirm entries this block supports (kn_confirm) and contradict those it refutes (kn_contradict).
- When an episode passed by following the documents, record nothing unless it confirms or contradicts an entry.
- Write about the world (policies, thresholds, codes, how the software behaves), not about this block. Keep the
  repository small: confirm, supersede or merge instead of adding near-duplicates.

A world-model rule is {{"target": "reward", "when": [[op, feature, value], ...], "then": 1.0}}. Features: "action" (the
tool name), "args.<field>" (e.g. "args.reason"), and observed state "<entity>.<attr>" (e.g. "{feat_example}"); ops eq
ne le gt (feature vs constant), has hasnt (feature present), eqp nep lep gtp (feature vs feature). Targets: "reward"
(the score) on the decision step, "status" ("ok" or the error class shown) on any step.
Cite evidence ONLY with ids that appear in the material: episode ids such as {ep_example} (the episode and its score)
and transition ids such as {tr_example}. At most {max_writes} writes. When finished, reply with a one-paragraph summary
and no tool call."""


def instructions(domain: str, *, max_writes: int, ep_example: str, tr_example: str, feat_example: str) -> str:
    return SLB_L2_INSTRUCTIONS.format(domain=domain or "customer operations", max_writes=max_writes,
                                      ep_example=ep_example, tr_example=tr_example, feat_example=feat_example)


def _short(x: Any, n: int) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def episode_text(ep: VisibleEpisode, domain: str, steps: list[dict[str, Any]], tids: list[str],
                 strip_timestamp: Any) -> str:
    """v1's ``compact_record`` layout with evidence ids (same truncation)."""
    eid = episode_entry_id(domain, ep.timestamp)
    lines = [f"[{eid}] t={ep.timestamp} SCORE {round(100 * ep.reward)}/100 | REQUEST: "
             f"{strip_timestamp(ep.instruction)[:600]}"]
    for k, s in enumerate(steps):
        tid = tids[k] if k < len(tids) else "?"
        a = json.dumps(s["args"], ensure_ascii=False) if not isinstance(s["args"], str) else s["args"]
        if s["action"] == "read_docs":
            lines.append(f"  [{tid}] read_docs({a[:120]})")
            continue
        lines.append(f"  [{tid}] {s['action']}({a[:300]}) -> {s['obs'][:400]}")
    if not steps:
        lines.append("  (no actions)\n" + ep.record[-800:])
    return "\n".join(lines)


def build_block_material(episodes: list[VisibleEpisode], *, domain: str, scope: str, block: int, docs_text: str,
                         wm: WorldModel, repo: Any, l0: dict[str, Any], parse: Any, strip_timestamp: Any,
                         now_t: int | None, structured: bool = False) -> tuple[str, dict[str, Any]]:
    """The learner's material for one block, and examples for the instructions."""
    t0, t1 = episodes[0].timestamp, episodes[-1].timestamp
    head = [f"## Block {block}: {len(episodes)} served requests of the {domain or 'customer-operations'} job "
            f"(t={t0}..{t1}; mean score {round(100 * sum(e.reward for e in episodes) / len(episodes))}/100)", "",
            "WRITTEN DOCUMENTS the agent read (agent-visible; possibly wrong or outdated):", docs_text[:DOCS_CHARS] or
            "(none read yet)", "", "EPISODES (episode id = evidence for the episode and its score; [transition id] "
            "action(args) -> observation):"]
    eps_txt, used = [], 0
    for ep in episodes:
        steps = parse(ep.record)
        txt = episode_text(ep, domain, steps, l0["transitions"].get(ep.timestamp, []), strip_timestamp)
        if used + len(txt) > EPISODES_CHARS:
            eps_txt.append(f"(+{len(episodes) - len(eps_txt)} more episodes omitted: material cap)")
            break
        eps_txt.append(txt)
        used += len(txt) + 2
    lines = head + ["\n\n".join(eps_txt)]
    evs = sorted((e for e in l0["events"] if e["kind"] in ("mispredicted", "novel", "drift_suspected")),
                 key=lambda e: (-(e.get("score") or 0.0), e["id"]))
    if evs:
        lines += ["", "WORLD-MODEL SURPRISES in this block (event | transition | target | expected -> observed | bits):"]
        drift = [e for e in evs if e["kind"] == "drift_suspected"]
        for e in (drift + [e for e in evs if e["kind"] != "drift_suspected"])[:20]:
            tag = " DRIFT SUSPECTED" if e["kind"] == "drift_suspected" else ""
            lines.append(f"  {e['id']} | {e['transition_id']} | {e['target']} | {_short(e.get('predicted'), 60)} -> "
                         f"{_short(e.get('observed'), 60)} | {float(e.get('score') or 0):.1f}{tag}")
    dk = repo.view.docket(scope=scope)
    if dk:
        lines += ["", "OPEN QUESTIONS:"] + [f"  {d.line()}"[:300] for d in dk[:8]]
    used_actions = list(dict.fromkeys(s["action"] for s in l0["slots"]))
    dec_actions = list(dict.fromkeys(s["action"] for s in l0["slots"] if s["target"] == "reward"))
    hs: dict[str, Any] = {}
    for a in dec_actions:
        for h in wm.live(target="reward", action=a):
            if wm.stats[h.id].n > 0:
                hs[h.id] = h
    rew = sorted(hs.values(), key=lambda h: (-wm.stats[h.id].c, h.dl(), h.id))[:14]
    other: dict[str, Any] = {}
    for a in used_actions[:12]:
        for h in wm.live(action=a):
            if wm.stats[h.id].n > 0 and h.target != "reward" and h.action == a:
                other[h.id] = h
    oth = sorted(other.values(), key=lambda h: (-wm.stats[h.id].c, h.dl(), h.id))[:6]
    if rew or oth:
        lines += ["", "WORLD-MODEL RULES (id [status; correct/applied] rule):", wm.render(rew + oth, 20)]
    idx = learner_index(repo.view, now_t=now_t, scope=scope)
    lines += ["", f"REPOSITORY INDEX (scope {scope or '-'}; [id] t=<last confirmed> status . brief):",
              idx[:6000] if idx else "  (empty)"]
    ep_ex = episode_entry_id(domain, t1)
    tr_ex = next((tid for tid in l0["transitions"].get(t1, []) if tid.endswith(":s1")),
                 (l0["transitions"].get(t1) or [f"{ep_ex}:s0"])[0])
    feat = "<entity>.<attr>"
    dec = next((s["tid"] for s in l0["slots"] if s["target"] == "reward"), None)
    if dec is not None and dec in wm.store.by_id:  # a categorical observed attribute of this block (no domain knowledge)
        pre = wm.store.transitions[wm.store.by_id[dec]].pre
        cats = sorted(k for k, v in pre.items() if "." in k and not k.startswith(("args.", "#"))
                      and isinstance(v, str) and v and not any(c.isdigit() for c in v) and "_id" not in k)
        feat = cats[0] if cats else feat
    if structured:  # machine-readable copy for scripted fakes only (never sent to a paid model)
        lines += ["", "STRUCTURED_JSON: " + json.dumps(_structured(episodes, domain, l0, wm, repo, rew + oth),
                                                        default=str)]
    return "\n".join(lines), {"ep_example": ep_ex, "tr_example": tr_ex, "feat_example": feat,
                              "chars": sum(len(x) for x in lines)}


def _structured(episodes: list[VisibleEpisode], domain: str, l0: dict[str, Any], wm: WorldModel, repo: Any,
                hs: list[Any]) -> dict[str, Any]:
    """Shape of ``swm2.learner.levels.build_material(structured=True)`` (consumed by ``swm2.core.fakes.ScriptedL2``),
    for a whole block: the block's transitions, its feedback, the rules and the entries that reference them."""
    trs = []
    for ep in episodes:
        for tid in l0["transitions"].get(ep.timestamp, []):
            i = wm.store.by_id.get(tid)
            if i is None:
                continue
            tr = wm.store.transitions[i]
            st = tr.outcome.get("status")
            trs.append({"id": tid, "action": tr.action, "args": tr.args, "ok": st == "ok", "status": st,
                        "obs": tr.obs[:200]})
    rules = []
    ref_h = {}
    for eid in repo.view.ids(statuses=ACTIVE_STATUSES):
        e = repo.view.peek(eid)
        if (e.meta or {}).get("wm_hypothesis"):
            ref_h[eid] = e.meta["wm_hypothesis"]
    seen = set()
    for h in list(hs) + [wm.hyps[x] for x in ref_h.values() if x in wm.hyps]:
        if h.id in seen:
            continue
        seen.add(h.id)
        st = wm.stats[h.id]
        rules.append({"id": h.id, "status": h.status, "target": h.target, "action": h.action, "n": st.n, "c": st.c,
                      "text": h.text(), "support_ids": wm.store.ids(st.C, 5),
                      "counterexample_ids": wm.store.ids(st.A & ~st.C, 5)})
    mean = sum(e.reward for e in episodes) / len(episodes)
    last = episodes[-1]
    return {"episode": episode_entry_id(domain, last.timestamp),
            "feedback": {"id": episode_entry_id(domain, last.timestamp), "success": mean >= 1.0, "score": mean,
                         "text": f"block mean score {mean:.2f}"},
            "transitions": trs, "rules": rules,
            "entries": [{"id": eid, "kind": repo.view.peek(eid).kind, "status": repo.view.peek(eid).status,
                         "wm_hypothesis": hid} for eid, hid in sorted(ref_h.items())]}
