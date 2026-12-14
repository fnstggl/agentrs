"""Deterministic synthetic repository + labelled queries for retrieval measurements (H criterion).

The content is templated business rules over 8 domains x 5 jobs x 5 entities with 12 topics. Entity names are
shared across domains (an 'account' exists in banking, telecom, hr, ...), so the same words recur in many
scopes: the scope is what tells the right rule from its look-alikes. Every entry stores its ground-truth topic
in ``meta['topic']``; ``meta`` is never indexed, so the retriever cannot see the label.

Caveat (stated in the report): the generator and the retriever were written by the same team, so absolute
numbers are optimistic; the comparison that matters is scoped vs unscoped retrieval on the same queries.
"""
from __future__ import annotations

import dataclasses
import random
from typing import Any

from .schema import DriftEvent, Entry, Question, Scope, SettleCase, norm_path, scope_relation

DOMAINS = {
    "banking": ["cards", "loans", "transfers", "disputes", "accounts"],
    "retail": ["returns", "orders", "shipping", "loyalty", "payments"],
    "airline": ["bookings", "baggage", "refunds", "upgrades", "check_in"],
    "insurance": ["claims", "policies", "renewals", "underwriting", "payouts"],
    "telecom": ["plans", "billing", "devices", "roaming", "support"],
    "healthcare": ["appointments", "prescriptions", "invoicing", "referrals", "records"],
    "hr": ["payroll", "leave", "hiring", "benefits", "expenses"],
    "logistics": ["pickups", "deliveries", "customs", "warehousing", "reverse_logistics"],
}
ENTITIES = ["account", "card", "payment", "order", "refund", "claim", "invoice", "subscription", "address",
            "document", "appointment", "ticket", "transfer", "device", "package", "booking", "voucher", "contract",
            "report", "request"]

TOPICS: dict[str, dict[str, Any]] = {
    "limit": {"syn": ["limit", "cap", "maximum", "ceiling"],
              "t": ["The {entity} {syn} is {amount} {cur} per {period}; anything above needs the {role}.",
                    "Each {entity} has a {syn} of {amount} {cur} per {period}."],
              "q": ["what is the {syn} for a {entity}", "how much can one {entity} be, the {syn} per {period}"]},
    "approval": {"syn": ["approval", "sign-off", "authorization", "consent"],
                 "t": ["A {entity} change requires {syn} from the {role} before processing.",
                       "{syn} by the {role} is mandatory for every {entity} adjustment."],
                 "q": ["who gives {syn} for a {entity} change", "does a {entity} adjustment need {syn}"]},
    "deadline": {"syn": ["deadline", "cutoff", "time window", "due date"],
                 "t": ["The {syn} for a {entity} is {days} days after {event}.",
                       "A {entity} must be handled before the {syn}: {days} days from {event}."],
                 "q": ["what is the {syn} for a {entity}", "how many days until the {entity} {syn}"]},
    "fee": {"syn": ["fee", "charge", "surcharge", "cost"],
            "t": ["A {syn} of {amount} {cur} applies to each {entity} handled via {channel}.",
                  "Every {entity} through {channel} carries a {amount} {cur} {syn}."],
            "q": ["is there a {syn} on a {entity}", "how much {syn} for a {entity} via {channel}"]},
    "verification": {"syn": ["verification", "identity check", "validation", "confirmation"],
                     "t": ["{entity} requests need {syn} via {channel} with a {doc}.",
                           "Before acting on a {entity}, complete {syn} using a {doc}."],
                     "q": ["what {syn} is needed for a {entity}", "how do I do {syn} on a {entity} request"]},
    "escalation": {"syn": ["escalation", "handoff", "referral upward", "supervisor transfer"],
                   "t": ["Disputed {entity} cases go to {syn} with the {role} after {n} failed attempts.",
                         "After {n} failed tries a {entity} case needs {syn} to the {role}."],
                   "q": ["when is {syn} required for a {entity}", "who takes a {entity} case on {syn}"]},
    "documents": {"syn": ["documents", "paperwork", "proof", "receipts"],
                  "t": ["Submit a {doc} as {syn} for every {entity}.",
                        "A {entity} is only processed with {syn}: a {doc}."],
                  "q": ["which {syn} does a {entity} need", "what {syn} to collect for a {entity}"]},
    "eligibility": {"syn": ["eligibility", "qualification", "entitlement", "criteria"],
                    "t": ["{entity} {syn}: customers need {n} months of history and {status} standing.",
                          "Only {status} customers with {n} months of history meet {entity} {syn}."],
                    "q": ["who meets {entity} {syn}", "what are the {syn} for a {entity}"]},
    "notification": {"syn": ["notification", "notice", "alert", "message"],
                     "t": ["Send a {syn} by {channel} within {days} days when a {entity} changes.",
                           "Customers get a {channel} {syn} within {days} days of any {entity} update."],
                     "q": ["how should the customer get a {syn} about a {entity}", "when to send a {entity} {syn}"]},
    "cancellation": {"syn": ["cancellation", "termination", "withdrawal", "voiding"],
                     "t": ["{entity} {syn} is allowed within {days} days without penalty.",
                           "Free {syn} of a {entity} only inside {days} days."],
                     "q": ["can a {entity} {syn} be free", "until when is {entity} {syn} allowed"]},
    "region": {"syn": ["region", "country", "jurisdiction", "territory"],
               "t": ["{entity} handling differs by {syn}: {place} cases need {role} review.",
                     "For {place} {entity} cases the {syn} rule sends them to the {role}."],
               "q": ["does the {syn} change {entity} handling", "what about {place} {entity} cases by {syn}"]},
    "priority": {"syn": ["priority", "urgency", "ordering", "queue position"],
                 "t": ["{entity} {syn}: {status} customers are handled first, others within {days} days.",
                       "In the {entity} {syn}, {status} customers go first."],
                 "q": ["which {entity} has {syn}", "how is {entity} {syn} decided"]},
}
SLOTS = {
    "amount": ["50", "100", "250", "500", "1000", "2500", "5000"], "cur": ["USD", "EUR"],
    "period": ["day", "week", "month", "transaction"],
    "role": ["manager", "supervisor", "compliance officer", "team lead", "fraud desk"],
    "days": ["3", "5", "7", "10", "14", "30", "60", "90"],
    "event": ["purchase", "delivery", "the request", "the statement date"],
    "channel": ["email", "phone", "the portal", "branch visit", "SMS"],
    "doc": ["photo ID", "receipt", "invoice copy", "signed form", "bank statement"],
    "n": ["2", "3", "4", "6", "12"], "status": ["good", "premium", "gold", "verified"],
    "place": ["overseas", "EU", "domestic", "cross-border"],
}


def _fill(tmpl: str, rng: random.Random, vals: dict[str, str] | None = None, **fixed: str) -> str:
    v = {k: rng.choice(x) for k, x in SLOTS.items()}
    v.update(vals or {})
    v.update(fixed)
    s = tmpl.format(**v)
    if vals is not None:
        vals.update({k: x for k, x in v.items() if k not in fixed})
    return s[0].upper() + s[1:]


@dataclasses.dataclass
class Query:
    text: str
    scope: str
    topic: str
    entity: str
    relevant: list[str]  # active fact/rule ids with this topic whose scope applies at (or, for job queries, below) scope


@dataclasses.dataclass
class SynthRepo:
    entries: list[Entry]
    queries: list[Query]
    leaves: list[str]


def _domains(n_domains: int) -> dict[str, list[str]]:
    base = dict(DOMAINS)
    if n_domains <= len(base):
        return dict(list(base.items())[:n_domains])
    names = list(base)
    out = dict(base)
    k = 0
    while len(out) < n_domains:
        src = names[k % len(names)]
        out[f"{src}{k // len(names) + 2}"] = list(base[src])
        k += 1
    return out


def generate(seed: int = 7, *, n_domains: int = 8, entities_per_job: int = 5, topics_per_leaf: int = 9,
             n_queries: int = 400, dup_frac: float = 0.05, conflict_frac: float = 0.02,
             superseded_frac: float = 0.05, n_examples: int = 150,
             n_mechanisms: int = 60, n_skills: int = 60, n_episodes: int = 300, n_questions: int = 20) -> SynthRepo:
    rng = random.Random(seed)
    doms = _domains(n_domains)
    entries: list[Entry] = []
    leaves: list[str] = []
    topics = list(TOPICS)
    by_leaf_topic: dict[tuple[str, str], list[str]] = {}
    ep_counter = [0]

    def ev(k: int = 2) -> list[str]:
        out = []
        for _ in range(k):
            ep_counter[0] += 1
            out.append(f"e{rng.randint(1, max(10, n_episodes)):04d}")
        return sorted(set(out))

    def rule(id_: str, scope: Scope, topic: str, entity: str, where: str, status: str = "confirmed",
             syn: str | None = None, tmpl: int | None = None, vals: dict[str, str] | None = None,
             kind: str | None = None) -> Entry:
        spec = TOPICS[topic]
        syn = syn or rng.choice(spec["syn"])
        ti = rng.randrange(len(spec["t"])) if tmpl is None else tmpl
        vals = dict(vals or {})
        text = _fill(spec["t"][ti], rng, vals, entity=entity, syn=syn)
        if len(text) > 300:
            text = text[:297] + "..."
        d = ev(rng.randint(1, 3))
        t0 = rng.randint(1, 400)
        return Entry(id=id_, kind=kind or rng.choice(["rule", "rule", "fact"]), brief=text,
                     body=f"Observed in {', '.join(d)}. Holds for {where}.", scope=scope, status=status,
                     first_seen_t=t0, last_confirmed_t=t0 + rng.randint(0, 200), derived_from=d,
                     evidence_for=d if status == "confirmed" else [],
                     meta={"topic": topic, "entity": entity, "tmpl": ti, "syn": syn, "vals": vals})

    for dom, jobs in doms.items():
        for t in rng.sample(topics, 3):
            e = rule(f"r-{dom}-{t}", Scope(paths=[dom]), t, "case", f"all {dom} work")
            entries.append(e)
            by_leaf_topic.setdefault((dom, t), []).append(e.id)
        for job in jobs:
            jp = f"{dom}/{job}"
            for t in rng.sample(topics, 3):
                e = rule(f"r-{dom}-{job}-{t}", Scope(paths=[jp]), t, "item", f"{dom} {job} work")
                entries.append(e)
                by_leaf_topic.setdefault((jp, t), []).append(e.id)
            for ent in rng.sample(ENTITIES, entities_per_job):
                leaf = f"{jp}/{ent}"
                leaves.append(leaf)
                for t in rng.sample(topics, topics_per_leaf):
                    eid = f"r-{dom}-{job}-{ent}-{t}"
                    e = rule(eid, Scope(paths=[leaf]), t, ent, f"{dom} {job} work on {ent}s",
                             status=rng.choice(["confirmed", "confirmed", "confirmed", "hypothesis"]))
                    entries.append(e)
                    by_leaf_topic.setdefault((leaf, t), []).append(e.id)
    for n in range(5):
        t = topics[n]
        e = rule(f"r-global-{t}", Scope(), t, "case", "every job")
        entries.append(e)
        by_leaf_topic.setdefault(("", t), []).append(e.id)
    leaf_rules = [e for e in entries if len(e.scope.paths) == 1 and e.scope.paths[0].count("/") == 2]
    # near duplicates: the same claim learned again from other episodes, reworded (another synonym for the
    # topic word, or a trailing remark); same scope, topic and numbers
    picks = rng.sample(leaf_rules, int((dup_frac + conflict_frac) * len(leaf_rules)))
    for n, src in enumerate(picks):
        topic, ent, m = src.meta["topic"], src.meta["entity"], src.meta
        if n < int(dup_frac * len(leaf_rules)):
            other = [x for x in TOPICS[topic]["syn"] if x != m["syn"]]
            d = rule(src.id + "-dup", Scope(paths=list(src.scope.paths)), topic, ent, "the same cases",
                     syn=rng.choice(other) if rng.random() < 0.5 else m["syn"], tmpl=m["tmpl"], vals=m["vals"],
                     kind=src.kind)
            if d.brief == src.brief:
                d.brief = d.brief.rstrip(".") + " (seen again)."
            d.meta["planted"] = "dup"
        else:  # a value conflict: same wording, a different number
            vals = dict(m["vals"])
            numeric = [k for k in ("amount", "days", "n") if "{" + k + "}" in TOPICS[topic]["t"][m["tmpl"]]]
            if not numeric:
                continue
            k = numeric[0]
            vals[k] = rng.choice([x for x in SLOTS[k] if x != vals.get(k)])
            d = rule(src.id + "-conflict", Scope(paths=list(src.scope.paths)), topic, ent, "the same cases",
                     syn=m["syn"], tmpl=m["tmpl"], vals=vals, kind=src.kind, status="hypothesis")
            d.meta["planted"] = "conflict"
        d.meta["of"] = src.id
        entries.append(d)
        by_leaf_topic.setdefault((src.scope.paths[0], topic), []).append(d.id)
    # superseded older versions (retired; never relevant)
    for src in rng.sample(leaf_rules, int(superseded_frac * len(leaf_rules))):
        topic, ent = src.meta["topic"], src.meta["entity"]
        old = rule(src.id + "-v0", Scope(paths=list(src.scope.paths)), topic, ent, "earlier cases")
        old.status, old.superseded_by = "retired", src.id
        old.valid_to_t = src.first_seen_t
        src.links.setdefault("supersedes", []).append(old.id)
        src.drift.append(DriftEvent(t=src.first_seen_t, before=old.id, after=src.id, evidence=src.derived_from[:1]))
        entries.append(old)
    # worked examples, mechanisms, skills, episodes, questions
    for n in range(n_examples):
        leaf = rng.choice(leaves)
        topic = rng.choice(topics)
        ent = leaf.rsplit("/", 1)[1]
        addr = f"e{rng.randint(1, n_episodes):04d}"
        entries.append(Entry(id=f"x-{n:04d}", kind="example", brief=f"Worked example: {ent} case about "
                             f"{rng.choice(TOPICS[topic]['syn'])} ({addr})", scope=Scope(paths=[leaf]),
                             status="confirmed", body=f"input: a {ent} request\noutcome: reward 1\n"
                             f"Decisive: the {topic} rule\nSkeleton: lookup -> act\nFeedback: accepted",
                             derived_from=[addr], meta={"topic": topic}))
    jobs_all = [f"{d}/{j}" for d, js in doms.items() for j in js]
    for n in range(n_mechanisms):
        jp = rng.choice(jobs_all)
        act = rng.choice(["update", "cancel", "create", "refund", "transfer"])
        entries.append(Entry(id=f"m-{n:04d}", kind="mechanism", brief=f"Effect model: {act} on {jp} changes the "
                             f"record state and balance", scope=Scope(paths=[jp]), status="hypothesis",
                             payload={"action": act, "pre": ["exists"], "post": ["state=changed"]},
                             payload_type="wm.mechanism/v1", derived_from=ev(2), meta={"topic": "effect"}))
    for n in range(n_skills):
        jp = rng.choice(jobs_all)
        entries.append(Entry(id=f"s-{n:04d}", kind="skill", brief=f"Program: standard {jp.split('/')[1]} "
                             f"routine {n}", scope=Scope(paths=[jp]), status="confirmed",
                             payload={"source": f"def skill_{n}(env):\n    return env.call('noop')\n"},
                             payload_type="skills.program/v1", derived_from=ev(2),
                             meta={"topic": "skill", "repairs": 0, "runs": rng.randint(0, 20)}))
    for n in range(1, n_episodes + 1):
        leaf = rng.choice(leaves)
        entries.append(Entry(id=f"e{n:04d}", kind="episode", brief=f"Episode {n}: {leaf.rsplit('/', 1)[1]} "
                             f"case, reward {rng.choice([0, 1])}", scope=Scope(paths=[leaf]), status="confirmed",
                             first_seen_t=n, meta={"reward": rng.choice([0, 1]), "t": n}))
    for n in range(n_questions):
        leaf = rng.choice(leaves)
        topic = rng.choice(topics)
        entries.append(Entry(id=f"q-{n:04d}", kind="question", brief=f"Open: does the {topic} rule hold for "
                             f"{leaf}?", scope=Scope(paths=[leaf]), status="hypothesis",
                             question=Question(question=f"Does the {topic} rule hold for {leaf}?",
                                               settle=[SettleCase(description=f"a {leaf} case near the {topic} "
                                                                  f"boundary", scope=leaf)],
                                               priority=round(rng.random(), 3)), meta={"topic": topic}))
    # labelled queries
    active = {e.id: e for e in entries if e.kind in ("fact", "rule") and e.status != "retired"}
    queries: list[Query] = []
    for _ in range(n_queries):
        leaf = rng.choice(leaves)
        topic = rng.choice([t for t in topics if (leaf, t) in by_leaf_topic])
        ent = leaf.rsplit("/", 1)[1]
        spec = TOPICS[topic]
        text = _fill(rng.choice(spec["q"]), rng, entity=ent, syn=rng.choice(spec["syn"]))
        qscope = leaf if rng.random() < 0.8 else leaf.rsplit("/", 1)[0]
        rel = sorted(i for i, e in active.items() if e.meta.get("topic") == topic
                     and scope_relation(e.scope, qscope) in ("exact", "general", "global")
                     or (i in active and e.meta.get("topic") == topic and qscope != leaf
                         and scope_relation(e.scope, qscope) == "specific" and e.meta.get("entity") == ent))
        queries.append(Query(text=text, scope=norm_path(qscope), topic=topic, entity=ent, relevant=rel))
    return SynthRepo(entries=entries, queries=queries, leaves=leaves)
