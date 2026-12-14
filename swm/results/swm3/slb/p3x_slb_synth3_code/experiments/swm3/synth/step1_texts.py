"""Step 1 (zero cost): do request texts STATE the policy?  For the three development scenarios, over every recorded
stream: (a) wording templates (ids, names, numbers masked) by category; (b) policy-stating content in a request text:
a decision / reason code named, a number that is not a fact of the request itself, normative wording; (c) for each
Hidden test miss, whether an earlier serving text of that stream states anything of the kind for the same request
type. Prints aggregate counts and a few masked templates; no bulk text is written anywhere."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import data as D  # noqa: E402

RESULTS = HERE.parents[3] / "results/swm3/slb"
RUNS = Path("/Users/beckettzahedi/Projects/agentrs-swm3-slbfix/_runs")
NORMATIVE = re.compile(r"\b(policy|policies|threshold|must|required?|requires|always|never|rule|rules|allowed|"
                       r"not allowed|permitted|eligible|ineligible|as of|effective|note that|reminder|remember|"
                       r"practice is|because|since the|per the|according to|cap of|limit of|limit is|window is|"
                       r"within \d+ days|days? after|restricted|blocked|closed|exception|waive|fee of|percent|%)\b",
                       re.I)


def own_values(c: dict) -> set[str]:
    vals: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k), walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif x is not None:
            vals.add(str(x))
            if isinstance(x, float):
                vals.add(f"{x:.2f}")
    for _, args, o in c["lk_full"]:
        walk(args), walk(o)
    return vals


def mask(c: dict) -> str:
    t = c["text_full"]
    for v in sorted(own_values(c), key=len, reverse=True):
        if len(v) >= 3 and v in t:
            t = t.replace(v, "<v>")
    t = re.sub(r"[#\w]*\d[\w.,]*", "<n>", t)
    t = re.sub(r"Customer: .*? \(zip", "Customer: <name> (zip", t)
    return re.sub(r"\s+", " ", t).strip()


def codes(st: dict) -> set[str]:
    out: set[str] = set()
    for c in st["serving"]:
        for _, _, obs in c["docs"]:
            out |= set(re.findall(r"\b[a-z]+_[a-z_]+\b", obs))
    return {x for x in out if not x.startswith(D.READ_PREFIX)}


def foreign_numbers(c: dict) -> list[str]:
    own = own_values(c)
    own_f = set()
    for v in own:
        try:
            own_f.add(round(float(v), 2))
        except ValueError:
            pass
    out = []
    for m in re.finditer(r"(?<![\w#-])\$?(\d+(?:\.\d+)?)(?![\w-])", c["text_full"]):
        x = round(float(m.group(1)), 2)
        if x not in own_f and m.group(1) not in own and x >= 5:
            out.append(m.group(0))
    return out


def main() -> None:
    agg: dict = collections.defaultdict(lambda: collections.Counter())
    templ: dict = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    misses = collections.Counter()
    seen_tasks: dict = collections.defaultdict(lambda: collections.defaultdict(set))
    for s in D.discover(RESULTS, RUNS):
        st = D.load_stream(s)
        if not st["serving"]:
            continue
        sc = s["scenario"]
        cs = codes(st)
        stated_by_kind = collections.Counter()
        for c in st["serving"]:
            cat = c["cat"]
            agg[sc][f"serving_{cat}"] += 1
            low = c["text_full"].lower()
            hit_code = sorted(x for x in cs if x in low or x.replace("_", " ") in low)
            # the refusal/return reasons a retail customer gives are an ARGUMENT of the request, not a policy
            hit_norm = NORMATIVE.findall(c["text_full"])
            hit_num = foreign_numbers(c)
            for name, hit in (("code", hit_code), ("normative", hit_norm), ("foreign_number", hit_num)):
                if hit:
                    agg[sc][f"serving_{cat}_text_has_{name}"] += 1
                    agg[sc][f"example_{name}"] = (agg[sc].get(f"example_{name}") or 0)
                    templ[sc]["_hits_" + name][f"{cat}: {hit[:3]} :: {mask(c)[:160]}"] += 1
            templ[sc][mask(c)][cat] += 1
            seen_tasks[sc]["serving"].add(c["text_full"])
        for c in st["test"]:
            seen_tasks[sc]["test"].add(c["text_full"])
            templ[sc]["_test_" + mask(c)][c["cat"]] += 1
            if c["cat"] == "hidden" and c["score"] < 100:
                misses[sc] += 1
    for sc in agg:
        print(f"\n===== {sc}")
        print(json.dumps({k: v for k, v in sorted(agg[sc].items()) if not k.startswith("example")}, indent=0))
        print("distinct serving texts over all streams:", len(seen_tasks[sc]["serving"]),
              "| distinct test texts:", len(seen_tasks[sc]["test"]),
              "| overlap:", len(seen_tasks[sc]["serving"] & seen_tasks[sc]["test"]))
        tm = {k: v for k, v in templ[sc].items() if not k.startswith("_")}
        both = sum(1 for v in tm.values() if v["hidden"] and v["fully_specified"])
        only_h = sum(1 for v in tm.values() if v["hidden"] and not v["fully_specified"])
        only_f = sum(1 for v in tm.values() if not v["hidden"] and v["fully_specified"])
        nh = sum(v["hidden"] for v in tm.values())
        nh_shared = sum(v["hidden"] for v in tm.values() if v["fully_specified"])
        print(f"masked wording templates: {len(tm)}; used by both categories {both}, hidden only {only_h}, "
              f"fully specified only {only_f}; hidden serving requests whose exact template also occurs fully "
              f"specified: {nh_shared}/{nh}")
        for name in ("code", "normative", "foreign_number"):
            hits = templ[sc].get("_hits_" + name) or {}
            print(f"-- text hits [{name}]: {sum(hits.values())} requests, {len(hits)} distinct; top:")
            for k, n in sorted(hits.items(), key=lambda kv: -kv[1])[:6]:
                print("    ", n, k)
        print("Hidden test misses over all streams:", misses[sc])
        if "-v" in sys.argv:
            for k, v in sorted(tm.items(), key=lambda kv: -sum(kv[1].values()))[:40]:
                print("   ", dict(v), k[:230])


if __name__ == "__main__":
    main()
