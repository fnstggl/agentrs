"""Independent transcript audit. Run from the evidence directory."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import base64
import json
import lzma
import math
from pathlib import Path
import sys

from strata.review.inspection import (OLD, KINDS, canonical, calibrated, choice, encode,
    reading, require, same, sha, source, stream)
import numpy as np

BUYERS = ("passive", "coded", "active", "replay", "coverage", "direct", "disagree",
          "plan", "pair", "credit", "single", "early", "zero", "shifted", "blind")
FIXED = {"passive", "coded", "replay", "coverage"}
RANK = set(BUYERS[6:])
ROOT = Path("strata")
LOCAL = ROOT/".cache"
ZERO = [192]*32


def archive(path):
    data = lzma.decompress(base64.b64decode(path.read_bytes().strip(), validate=True))
    report = json.loads(data)
    require(data == canonical(report), "archive canonical encoding")
    return report


@lru_cache(1)
def weights(h):
    blocks, logs = archive(ROOT/f"lessons-{h-100}.xz.b64")
    same([z["stop"] for z in logs], [100,1000], "checkpoint lessons")
    same(logs[-1]["initial"], logs[0]["digests"], "training continuation")
    same([b["state"] for b in blocks], logs[0]["blocks"]+logs[1]["blocks"], "practice data")
    require(all(a["h"] == h-100 for a in blocks+logs), "history")
    return dict(zero=logs[0]["initial"][0], early=logs[0]["digests"][0],
                **dict(zip(("credit","shifted","blind"),logs[1]["digests"],strict=True)))


def cases(h, local=False):
    if not local:
        data = archive(ROOT/f"market-{h}.xz.b64")
        same([c["kind"] for c in data], list(KINDS), "four laws")
        for c in data:
            require(c["group"] == h, "wrong panel")
            same((c["ref"],c["head"]),source(h,c["kind"]),"reference and orientation")
            yield c
        return
    for kind in KINDS:
        paths, fits = {}, {}
        for b in BUYERS:
            record = {}
            for n, key in [(16,"before"), (32,"after")]:
                f = LOCAL/f"measure-{h}-{kind}-{b}-{n}.json"
                r = json.loads(f.read_bytes())
                record[key] = r
                paid = sha(r["paid"])
                if paid not in fits:
                    fp = LOCAL/f"mfit-{h}-{kind}-{paid}.json"
                    fits[paid] = json.loads(fp.read_bytes())["fit"]
            paths[b] = record
        yield dict(group=h, kind=kind, paths=paths, fits=fits)


@lru_cache(1)
def schedules(h):
    sites = stream(h,"start",7,16)
    starts = [ZERO]+[encode(row,[1]*16) for row in sites]
    coded = [encode(sites[0],[2]*16,False)]+[encode(row) for row in stream(h,"coded",7,4)]
    order = np.random.default_rng(881324).permutation(192).tolist()
    visits = order+order[:64]
    coverage = [visits[j:j+32] for j in range(0,256,32)]
    return dict(replay=starts, coded=coded, passive=stream(h,"passive",8),
                coverage=coverage, late=stream(h,"late",16))


def substitutions(word):
    occurrences = Counter(t for t in word if t != 192)
    target = min(occurrences, key=lambda t: (-occurrences[t], t)) if occurrences else 192
    return [word]+[[k if x == target else x for x in word] for k in range(193)]


@lru_cache(1)
def blind_prior():
    rng = np.random.default_rng(73385944)
    columns = [rng.integers(12,size=(8192,2))[:48]]
    for _ in range(15):
        delta = rng.integers(-1,2,size=(8192,2))[:48]
        columns.append(np.clip(columns[-1]+delta,0,11))
    return [[a,b,m] for a,b in np.stack(columns,axis=2).tolist() for m in (0,1)]


def polynomial(word, law):
    # Expand response as a multilinear polynomial in binary site indicators.
    # A repeated adjacent site has x*x = x. Blanks have x = 0.
    coeff = Counter((u,) for u in word if u<192)
    if law == "recovery":
        for i,j in zip(word,word[1:]):
            if max(i,j) < 192:
                coeff[(i,) if i == j else (min(i,j),max(i,j))] -= 1
    return {k:v for k,v in coeff.items() if v}


def valid_word(word):
    return (type(word) is list and len(word) == 32 and
            all(type(t) is int and 0 <= t <= 192 for t in word))


def verify_rows(h, kind, paid):
    spec, head = source(h,kind)
    plan = schedules(h)
    require(len(paid) == 32 and all(valid_word(q) and type(r) is int for q,r in paid),
            "trial format")
    same([q for q,y in paid[:8]], plan["replay"], "public opening")
    same([q for q,y in paid[16:]], plan["late"], "late schedule")
    for q,y in paid:
        z = reading(spec,q)
        require(y == (64-z if head else z), "instrument response")


def particles(s, step):
    require(s["rows"] == step and s["fast"] and s["predictions"] == 0, "fast prefix")
    require((s["populations"], s["size"], s["particles"]) == (2,512,1024), "population")
    require(s["reach"]+s["limits"] == 2 and s["capped"] == bool(s["limits"]), "stopping")
    require(s["scored"] == 1024+s["changed"]+2*s["crossed"] and
            s["readings_scored"] == 2*step*s["scored"], "scoring work")
    require(s["resampled"] == 512*s["stages"] and s["stages"] <= 62 and
            s["proposals"] == s["resampled"]*10, "sweep work")
    require(0 <= s["accepted"] <= s["changed"] <= s["proposals"] and
            0 <= s["crossed_ok"] <= s["crossed"] <= s["resampled"], "move counts")
    require(1 <= s["retained"] <= min(s["unique"],96) and
            s["compressed"] == (s["unique"] > s["retained"]), "compression")
    require((s["exact"] > 0) == (s["minimum"] == 0) and
            s["unresolved"] == bool(s["minimum"]), "residual")
    require(1-1e-10 <= s["effective"] <= s["retained"]+1e-10 and
            -1e-10 <= s["mode1_mass"] <= 1+1e-10, "bank statistics")
    if step == 8:
        require(abs(s["mode1_mass"]-.5) <= 1e-10, "unidentified mode")


def search(s, n):
    a = s["atoms"]
    require(1 <= a <= n == s["bank"] and s["menu"] == 482, "search support")
    require(0 <= s["menu_pick"] < 482 and 1 <= s["profiles"] <= 193, "search menu")
    require(s["limit"] == min(160000,12000000//a) and
            0 <= s["generated"] <= s["limit"], "search budget")
    require(0 <= s["seeds"] <= s["seed_limit"] == 5 and 482 <= s["full_words"] <= 485,
            "search starts")
    total = s["full_words"]+s["generated"]
    require(s["evaluated"] == total*a and s["check_predictions"] == 2*n and
            s["field_comparisons"] == 384*n, "forecast work")
    require(0 <= s["moves"] <= s["coordinates"] <= s["generated"] and
            s["popcounts"] == a*(2*s["coordinates"]+s["full_words"]) and
            s["native_site_queries"] == a*(32*s["full_words"]+s["generated"]+s["moves"]),
            "native operations")
    require(abs(s["entropy"] - entropy(s["expected"])) <= 2e-11 and
            s["menu_entropy"]-2e-11 <= s["entropy"] <= s["upper"]+2e-11 and
            abs(s["gain"]-s["entropy"]+s["menu_entropy"]) < 2e-11, "entropy gain")
    if s["recovery_mass"] == 1.:
        require(sum(s["expected"][17:]) <= 1e-13, "run bound")


def entropy(p):
    require(len(p) == 33 and min(p) >= 0 and abs(math.fsum(p)-1) < 1e-9, "probability")
    return -math.fsum(x*math.log2(x) for x in p if x)


def edits(c, step, b):
    require(valid_word(c["first"]), "first proposal")
    options = substitutions(c["first"])
    same(sha(options), c["edits"], "replacement set")
    choice = c["final"]
    for tag, size in [("common",579), ("final",194)]:
        r = c[tag]
        require(r["count"] == size and 0 <= r["pick"] < size and
                len(r["values"]) == 64 and len(r["plan"]) == 2, "recorded ranks")
        require(r["horizon"] == 1+int(step<15 and b not in ("plan","single")), "budget horizon")
        require(r["score"] >= r["second"]-2e-12 and
                r["entropy"] <= r["best_entropy"]+2e-11, "leader consistency")
        if b in ("plan","pair"):
            same(r["score"], r["plan"][r["horizon"]-1], "analytic score")
    same(options[choice["pick"]], c["question"], "final offer")
    require(abs(choice["entropy"]-entropy(c["expected"])) < 2.e-11, "forecast entropy")
    if b == "disagree":
        require(abs(choice["score"]-1.+math.fsum(x*x for x in c["expected"])) <= 2e-11,
                "pairwise disagreement")
    require(choice["score"] >= c["common"]["score"]-1e-6, "incumbent retained")


def verify_choice(b, h, rows, j, z):
    step = 8+j
    prior = rows[:step]
    norm, flip, old = calibrated(prior)
    actual, received = rows[step]
    d = z["decision"]
    same(sha(d), z["seal"], "decision seal")
    same((sha(prior),flip,actual), (d["prefix"],d["head"],d["question"]), "prefix and action")
    entropy(d["expected"])
    same(z["prob"], d["expected"][64-received if flip else received], "response probability")
    require(z["cpu"] >= 0, "decision timing")
    s = d["stats"]
    plan = schedules(h)
    if b in FIXED:
        same(actual, plan[b][j], "fixed choice")
    if b == "blind":
        n = 96
        require(s == {} and d["weights"] == sha([1/96]*96), "blind weights")
        same(d["bank"],sha(blind_prior()),"blind prior programs")
        response = Counter(reading(spec,actual) for spec in blind_prior())
        require(all(abs(p-response[x]/96)<1e-12 for x,p in enumerate(d["expected"])),
                "blind predictive distribution")
    elif b in FIXED or flip:
        n = 1
        require(s == {} and d["weights"] == sha([1.]) and d["bank"] == sha([OLD]),
                "fixed support")
        same(d["expected"], [float(i == reading(OLD,actual)) for i in range(33)],
             "fixed forecast")
    else:
        particles(s,step)
        n = s["retained"]+int(old)
    if b in ("passive","coded","active"):
        require(d["old"] == old and d["count"] == (482 if b == "active" else 1) and
                d["evaluated"] == d["count"]*n and 0 <= d["pick"] < d["count"], "menu work")
        require(abs(entropy(d["expected"])-d["entropy"]) < 2e-11, "menu entropy")
        if b in FIXED or flip:
            same(choice(b,prior,plan["passive"][j],plan["coded"][j],None), d, "simple policy")
    elif b in FIXED:
        require(d["count"] == d["predictions"] == 1 and d["menu"] == sha([actual]), "fixed work")
    else:
        search(d["native"],n)
        if b == "direct":
            require(d["predictions"] == 0 and d["count"] == 483, "direct work")
            same(d["expected"], d["native"]["expected"], "direct distribution")
        else:
            edits(d,step,b)
            require(d["count"] == 579+194 and d["predictions"] == n*(773+3*(2+16)), "rank work")
    return n


def agree(cache, key, value, message):
    signature = sha(value)
    if key in cache:
        require(cache[key] == signature, message)
    cache[key] = signature


def assess(path, h, law, b, fits, owners, common, meter):
    a, d = path["before"], path["after"]
    same(a["weights"], weights(h), "training state")
    same((len(a["log"]), d["paid"][:16], d["seal"]), (8,a["paid"],sha(a)), "sealed opening")
    verify_rows(h,law,d["paid"])
    for n, block, freeze in ((16,a,"lock"), (32,d,"late")):
        same((block["group"],block["kind"],block["buyer"],len(block["paid"])),
             (h,law,b,n), "case label")
        key = sha(block["paid"])
        first = owners.setdefault(key,b)
        fit = fits[key]
        same((fit["paid"],fit["head"]), (key,int(law == "code")), "fit linkage")
        same(block[freeze], dict(owner=first,paid=key,seal=sha(fit)), "fit owner and seal")
        require(block["cpu"] >= 0 and block["wall"] >= 0, "cost fields")
        meter.update(fit_reuse=int(b != first))
    require(sum(t["cpu"] for t in a["log"]) <= a["buyer_cpu"]+1.e-7 <= a["cpu"]+.000001,
            "timing consistency")
    meter.update(paths=1,paid=32,pulses=1024)
    for j,z in enumerate(a["log"]):
        n = verify_choice(b,h,a["paid"],j,z)
        c = z["decision"]
        s = c["stats"]
        prefix = c["prefix"]
        q = c["question"]
        if b == "blind":
            pure = {k:v for k,v in c.items() if k not in ("prefix","head")}
            agree(common,("blind",j),pure,"changed blind choice across laws")
        elif b not in FIXED:
            agree(common,("bank",prefix),[c["bank"],c["weights"],s], "conditional bank")
            if "native" in c:
                agree(common,("search",prefix),c["native"],"conditional entropy search")
            if b in RANK:
                agree(common,("menu",prefix),c["menu"],"common ranker menu")
                agree(common,("features",prefix,sha(c["first"])),c["inputs"],"matched features")
        agree(common,("identical",prefix,b),c,"same observations and buyer")
        meter.update(decisions=1, off_support=int(z["prob"] == 0),
                     compatibility_checks=(8+j)*int(bool(s) or b in BUYERS[:3]),
                     repeated=int(q in [u for u,v in a["paid"][:8+j]]),
                     adjacent=int(any(max(u,v)<192 for u,v in zip(q,q[1:]))),
                     menu_count=c["count"], forecasts=c.get("predictions",c.get("evaluated",0)))
        if s:
            meter.update(samples=1, particles=s["particles"], proposals=s["proposals"],
                         simulated_readings=s["readings_scored"], unresolved=int(s["unresolved"]),
                         cap_hits=int(s["capped"]), compressed=int(s["compressed"]),
                         unresolved_off_support=int(s["unresolved"] and not z["prob"]),
                         exact_off_support=int(not s["unresolved"] and not z["prob"]))
        if "native" in c:
            opt = c["native"]
            meter.update(native_forecasts=opt["evaluated"], native_checks=opt["check_predictions"],
                         profiled_words=opt["generated"], direct_cap=int(opt["cap_hit"]))
        if b in RANK:
            m = c["common"]
            meter.update(edits=193, edited=int(c["first"] != q),
                         polynomial_edit=int(polynomial(q,law) != polynomial(c["first"],law)),
                         from_original=int(m["pick"]<482),
                         from_search=int(m["pick"]==482), from_extra=int(m["pick"]>=483))
            if m["horizon"] == 2 and b != "disagree":
                anchor = schedules(h)["coded"][j+1]
                later = [x for x,y in a["paid"][9+j:]]
                terms = polynomial(anchor,law)
                meter.update(paired=1, next_anchor=int(later[0] == anchor),
                             any_anchor=int(anchor in later),
                             next_function=int(polynomial(later[0],law) == terms),
                             any_function=int(any(polynomial(t,law)==terms for t in later)))
    return a


def panel(local=False, groups=range(100,108)):
    if not local and groups == range(100,108):
        names = [ROOT/f"market-{h}.xz.b64" for h in groups]
        manifest = "".join(f"{sha(p.read_bytes())}  {p}\n" for p in names)
        same(manifest,(ROOT/"market.sha256").read_text(),"archive checksums")
    totals = Counter()
    same_paths = defaultdict(Counter)
    stats = defaultdict(lambda: defaultdict(Counter))
    overlap = defaultdict(lambda: defaultdict(Counter))
    for h in groups:
        shared, seen = {}, set()
        for case in cases(h,local):
            kind = case["kind"]
            bucket = "changed" if kind in KINDS[:2] else "controls"
            owners, sessions = {}, {}
            same(sorted(case["paths"]), sorted(BUYERS), "buyer set")
            for b in BUYERS:
                meter = Counter()
                sessions[b] = assess(case["paths"][b],h,kind,b,case["fits"],owners,shared,meter)
                stats[bucket][b].update(meter)
                totals.update(meter)
            same(sorted(owners),sorted(case["fits"]), "orphan fit")
            totals.update(distinct_fits=len(owners))
            for i,j in combinations(BUYERS,2):
                if sessions[i]["paid"] == sessions[j]["paid"]:
                    same_paths[bucket][f"{i}/{j}"] += 1
            for b in BUYERS:
                if b == "credit":
                    continue
                for j,(left,right) in enumerate(zip(sessions["credit"]["log"],sessions[b]["log"],
                                                    strict=True)):
                    l, r = left["decision"], right["decision"]
                    changed = l["question"] != r["question"]
                    shared_prefix = l["prefix"] == r["prefix"]
                    distinct = polynomial(l["question"],kind) != polynomial(r["question"],kind)
                    key = (bucket,b,l["prefix"])
                    unique = shared_prefix and key not in seen
                    if shared_prefix:
                        seen.add(key)
                    overlap[bucket][b].update(comparisons=1, changed=int(changed),
                        distinct_polynomial=int(distinct),
                        distinct_polynomial_same_prefix=int(distinct and shared_prefix),
                        unique_shared_prefix=int(unique), unique_shared_change=int(unique and changed),
                        opening_changes=int(not j and changed), on_same_prefix=int(shared_prefix),
                        changed_same_prefix=int(shared_prefix and changed))
    if groups == range(100,108):
        same([totals[k] for k in ("paths","paid","pulses","decisions","samples","edits",
                                  "compatibility_checks")],
             [480,15360,491520,3840,1920,444672,28704],"panel totals")
        require(totals["distinct_fits"]+totals["fit_reuse"] == 960,"fit uses")
    return dict(totals=totals, buyers=stats, versus_credit=overlap, identical_paid=same_paths)


if __name__ == "__main__":
    print(json.dumps(panel("--local" in sys.argv), sort_keys=True, indent=2, allow_nan=False))
