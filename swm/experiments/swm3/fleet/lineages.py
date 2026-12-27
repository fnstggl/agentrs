"""Frozen-ancestor experiment on the batched engine: 8 lineages x 14 arms in one batch, generations I0 -> I1 -> I2 -> I3.

Same recipient I(g-1) of the live line, same practice stream, same number of gradient steps, different editor. Nobody has memory unless it is said:
  live          I(g-1); its descendant carries the line on         frozen0      I0
  renamed0      a copy of I0 in another row: must equal frozen0 bit by bit
  practised     as many further practice steps as I(g-1) had, but given by the searched fixed rule, never by an improver: is SELF-editing the reason, or just more practice?
  live_mem      I(g-1) with the state it had after its last edit   frozen0_mem  I0 with that same state (nobody ever practised with a state handed over)
  adamw, searched   tuned AdamW and the best fixed editing rule, both chosen for this very job (opponents_line.py): descendants that improve researchers best
  adamwN, searchedN, practisedN, lineSN   the same four with the rules chosen for the second outcome: descendants that train networks best themselves
Own line, i.e. what a whole programme with one constant editor reaches at the same total cost:
  line0         I0 edits its own line for ever                     lineS        the searched rule edits its own line; its members are the editors of ``practised``
"No edit" needs no row: it is the worth of I(g-1), which the previous generation has stored.
Each descendant is frozen and edits four researchers R0 of its lineage (two young, two mature) with 32 steps; editors gone, those are judged on the 480 problems of the bank that
belong to the lineage alone (80 for every depth and length of the networks), and so are the descendants themselves as trainers of networks. Every problem, every applied rule and a fingerprint of everything written per tensor is
stored. No score is printed before the reader (verify_lineages.py) has all lineages. A finished record is never overwritten; an interrupted one is continued.
python lineages.py run NAME FAMILY FIRST_LINEAGE PREPARED ROW_LR DEEP M GENERATIONS BANK [MR LINEAGES]   (the last two only for trials of the code)
python lineages.py roster FAMILY PREPARED ROW_LR DEEP M GENERATIONS [BANK]      before the first lineage: settings, first editors, recipients and problems of lineages 0-47, to be committed;
                                                the runner refuses anything else on the bank of the lineages, and so does the reader
python lineages.py replay NAME GENERATION..     does the start (0) or a generation again from the stored weights and compares every number and fingerprint;
                                                everything it starts from is compared with the record before anything is judged;
                                                the registered reading needs all of 0 1 2 3 for every file"""
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

import match as MA
import opponents_line as OL
from prepare import ALONG, FEW, GUARD, START, editor, olds, recipients, world
from swm2.fleet import banks as BK, engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, supervision as SV

ARMS = ("live", "frozen0", "renamed0", "practised", "live_mem", "frozen0_mem", "adamw", "searched", "line0", "lineS", "adamwN", "searchedN", "practisedN", "lineSN")
FIXED = {"adamw": "worth adamw", "searched": "worth searched", "lineS": "worth searched", "adamwN": "networks adamw", "searchedN": "networks searched", "lineSN": "networks searched"}
LINES = {"cur": "live", "line0": "line0", "lineS": "lineS", "lineSN": "lineSN"}             # weights that are carried on -> the arm whose descendant they are
PRACTISED = {"practised": "lineS", "practisedN": "lineSN"}                                   # arm -> the line its editors come from
ROSTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "manifests", "lineages.json")
JUDGED = BK.EACH // BK.SETS * sum(F.updates(T) for _, T in BK.GRID)                          # updates behind one judging of one researcher on its lineage's problems
PORTION = 7                                                                                  # lineages x this = rows per call: 14 arms in two equal calls, so that everybody is judged in one batch shape
LIN, MR, WR, ROWS = 8, 32, 24, 56                                                            # ROWS: editors, recipients or descendants per call, the same everywhere


OWN = {"bank_trial": ("", "old", "old b"), "bank_lineage": ("confirm", "old confirm", "old confirm b"), "bank_weak": ("weak", "old weak", "old weak b")}


def names(where, first):
    """Who and what the lineages first .. first + LIN - 1 draw, apart from judging problems: the number of a lineage indexes its bank, but trial lineage 3 and registered lineage 3 share no
    recipient, no origin of a mature one, no practice stream and no practice schedule (R000012/F35). No arm appears here: all arms of a lineage draw the same."""
    own, a, b = OWN[where]
    s, L = (own,) if own else (), range(first, first + LIN)
    return {"young": [("R0", *s, l, i) for l in L for i in range(4)], "mature": [(tag, l) for l in L for tag in (a, b)], "edits of R0": [("develop", *s, l, i) for l in L for i in range(4)],
            "edits": [("gen", *s, l) for l in L], "schedules": [f"edit {own} {first}" if own else f"edit {first}", f"develop {own} {first}" if own else "practice"]}


def digest(*xs):
    """Digest of tensors as they are in memory, in their order, with type and shape, and of settings."""
    h = hashlib.sha256()
    for x in xs:
        h.update(f"{x.dtype} {tuple(x.shape)}".encode() + x.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(x) else json.dumps(x, sort_keys=True).encode())
    return h.hexdigest()[:16]


def inputs(practice, sub):
    """What editors practise on, taken from what was loaded and not from a stored digest (R000012/F36): the problems, and the researchers with the settings of their controllers."""
    return {"practice": digest(practice.names, *[y for k in sorted(practice.t) for y in (k, practice.t[k])]),
            "recipients": digest(*[y for c, P in sub for y in ({"width": c.width, "features": c.nf, "sight": c.sight, "out": c.out, "early": c.early}, c.base, P)])}


class Mixed:
    """One editor per row: learned rows read their own weights, fixed rows a constant rule."""

    def __init__(self, ctl, theta, z):
        self.who, self.z = ctl.bind(torch.nan_to_num(theta)), z
        self.early = self.who.early                                                          # R000009/F26

    def __call__(self, f, h=None):
        r, h = self.who(f, h)
        q = f.shape[0] // len(self.z)
        z = self.z.repeat_interleave(q, 0)[:, None].expand_as(r)
        return torch.where(torch.isnan(z), r, z), h


def raw(x):
    return np.round(x.cpu().numpy().astype(np.float64), 5).tolist()


def prints(P):
    """A fingerprint per row, so that a reader can tell who was edited, by whom, and what came out."""
    return [hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in P.detach().cpu().numpy()]


class Trace:
    """Fingerprint of everything an editor wrote, for every tensor and chunk."""

    def __init__(self, n):
        self.h = [hashlib.sha1() for _ in range(n)]

    def __call__(self, s):
        for h, x in zip(self.h, s["z"].cpu().numpy()):
            h.update(x.tobytes())
        SV.breathe()

    def done(self):
        return [h.hexdigest()[:12] for h in self.h]


def parent(x):
    """What generation g + 1 is made from: the descendants of generation g and the state of the live editor."""
    return {k: x[k] for k in ("who", "memory_out")}


def content(x):
    """Digest of a part of a record as it is written to disk."""
    return hashlib.sha256(json.dumps(json.loads(json.dumps(x)), sort_keys=True).encode()).hexdigest()[:16]


def source():
    """Engine and every script a lineage depends on."""
    here = os.path.dirname(os.path.abspath(__file__))
    return hashlib.sha256("".join([RD.SOURCE] + [hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() for f in ("lineages.py", "prepare.py", "match.py", "opponents_line.py")]).encode()).hexdigest()[:16]


def judge(c, th, streams, pool, fam, name):
    a, b = [], []
    for i in range(0, len(th), ROWS):
        x, k = RC.evaluate(c.bind(th[i:i + ROWS]), pool, streams[i:i + ROWS], fam, B=BK.EACH // BK.SETS, name=name, raw=True, grid=BK.GRID)
        a.append(x)
        b.append(k)
    return torch.cat(a), torch.cat(b)


class Improving:
    """The worth of an editor: it edits the R0 of its lineage; every recipient and every problem is kept."""

    def __init__(self, first, fam, practice, bank, where="bank_trial"):
        self.who = names(where, first)
        self.fam, self.p, self.u, self.first, self.c = fam, practice, bank, first, F.Controller(WR)
        self.r = self.c.fresh(*self.who["young"])
        for i in (0, 1):
            self.r[2 + i::4] = torch.stack([olds(fam, WR, tag)[l] for tag, l in self.who["mature"][i::2]])
        self.unit = lambda lin: [("lineage", first + l) for l in lin for _ in range(4)]

    def __call__(self, editor, lin):
        """``editor(rows)`` -> callable for these rows; ``lin``: lineage index per row."""
        out, rules, acts, spent = [], [], [], 0
        for lo in range(0, len(lin), ROWS):
            row = list(range(lo, lo + ROWS)) if lo + ROWS <= len(lin) else list(range(lo, len(lin)))
            pick = [4 * lin[i] + j for i in row for j in range(4)]
            q, t = RC.Pupils(self.c, self.r[pick], [self.who["edits of R0"][k] for k in pick], world(self.fam, B=FEW), self.p, MR, tag=self.who["schedules"][1]), Trace(len(pick))
            s = RC.course(editor(row), q, MR, after=t)
            spent += q.targets
            out.append(s["P"])
            rules.append(torch.stack(s["rules"], 1))
            acts += t.done()
        done, n = torch.cat(out), len(lin)
        x, _ = judge(self.c, done, self.unit(lin), self.u, self.fam, "R0")
        four = lambda v: np.reshape(v, (n, 4)).tolist()
        return {"as_improver": raw(x.reshape(n, 4, -1)), "applied": raw(torch.cat(rules).reshape(n, 4, -1, 12)), "developed": four(prints(done)), "applied_all": four(acts),
                "updates_worth": [spent // n + 4 * JUDGED] * n}


class Experiment:
    def __init__(self, fam, first, prepared, lr, deep, M, where):
        self.t0 = time.time()
        F.FAST.update(on=True, unroll=8, again=True)                                         # again: half the memory, the same numbers (tested); room for a second job on the card
        self.fam, self.first, self.deep, self.M = fam, first, deep, M
        self.practice, self.bank, self.C = PO.Pool("practice"), BK.Bank(where), editor()
        d, info = RD.load(prepared), json.load(open(f"{RD.RUNS}/{prepared}.json"))
        use = [i for i, (l, s) in enumerate(info["rows"]) if abs(l - lr) < 1e-9 and first <= s - info.get("shift", 0) < first + LIN]
        self.lesson = {k: info[k] for k in ("end", "along", "untrained", "curved", "each", "length")} | {"broad": [tuple(x) for x in info.get("broad", ())]}                    # as in the preparation of these very editors
        if info["along"] != ALONG or len(use) != LIN or d["a"] != info["planned"] or first + LIN > self.bank.units:
            raise RuntimeError(f"{len(use)} prepared editors for {LIN} lineages, {d['a']} of {info['planned']} steps, bank for {self.bank.units}")
        self.want = MA.recipe(info, lr, M, deep, RD.SOURCE)
        self.I0, (rules, o, own) = d["P"][use].cuda(), MA.rules_for(RD.load, self.want, where, OL.stream(fam), lambda s: OL.facts(fam, s))        # R000013/F40: rules searched for this recipe, not for the family
        self.rule = {f"{w} {k}": torch.tensor(x, dtype=torch.float32) for w, r in rules.items() for k, x in r.items()}
        self.sub = recipients(fam, self.lesson["untrained"])
        self.imp, self.nA = Improving(first, fam, self.practice, self.bank, where), len(ARMS)
        self.lin = [l for l in range(LIN) for _ in ARMS]
        self.z = torch.stack([self.rule[FIXED[a]] if a in FIXED else torch.full((12,), float("nan")) for _ in range(LIN) for a in ARMS]).cuda()
        self.about = {"family": fam, "lineages": list(range(first, first + LIN)), "arms": ARMS, "M": M, "MR": MR, "deep": deep, "guard": GUARD, "recipient_B": FEW, "start": START, **self.lesson, "early": True, "prepared": prepared,
                      "prepared_digest": hashlib.sha256(d["P"].cpu().numpy().tobytes()).hexdigest()[:16], "lr": lr, "pool": [where, self.bank.full], "plan": self.bank.about["plan"], "grid": BK.GRID, "rules_for_this_recipe": own, "recipe": MA.name(self.want), "rules": {k: prints(v[None])[0] for k, v in self.rule.items()}, "source": source(), "judged_updates": [F.updates(T) for _, T in BK.GRID],
                      "prepared_updates": info["target_steps"] / len(info["rows"]), "inputs": inputs(self.practice, self.sub), "draws": content([names(where, f) for f in range(0, self.bank.units, LIN)]), "prepared_total": info["total_updates"], "searched_updates": o["target_steps"], "search": MA.content({k: v for k, v in o.items() if k != "target_steps"})}

    def at(self, a):
        return torch.arange(LIN, device="cuda") * self.nA + ARMS.index(a)

    def networks(self, th, lin):
        return raw(judge(self.C, th, [("lineage", self.first + l) for l in lin], self.bank, self.fam, "networks")[0].reshape(len(lin), -1))

    def zero(self):
        """R0 before any edit and I0, judged in the same batch shapes as everybody later. The first look at the problems of these lineages; nothing before it judges anything."""
        made, r = F.MADE[0], self.imp
        before, ids = judge(r.c, r.r, r.unit(range(LIN)), self.bank, self.fam, "R0")
        n, lin = ROWS // LIN if ROWS % LIN == 0 else 1, None
        lin = [l for _ in range(n) for l in range(LIN)]
        x = self.imp(lambda row: self.C.bind(self.I0[[lin[i] for i in row]]), lin)
        nets = self.networks(self.I0[lin], lin)[:LIN]
        return {"updates_start": {"R0": LIN * 4 * JUDGED, "I0": LIN * (x["updates_worth"][0] + JUDGED), "padding": (n - 1) * LIN * (x["updates_worth"][0] + JUDGED), "made": F.MADE[0] - made},
                "R0": {"loss": raw(before.reshape(LIN, 4, -1)), "problems": ids.reshape(LIN, 4, -1).cpu().tolist(), "who": np.reshape(prints(self.imp.r), (LIN, 4)).tolist()},
                "I0": {**{k: v[:LIN] for k, v in x.items()}, "networks": nets, "who": prints(self.I0)}}

    def generation(self, g, S):
        """S: the lines (LINES) [lineage, weights] and mem (or None). Returns (record of the generation, the next S, all descendants)."""
        lin, at, C, made = self.lin, self.at, self.C, F.MADE[0]
        P, E = S["cur"].repeat_interleave(self.nA, 0), self.I0.repeat_interleave(self.nA, 0)
        for k, a in LINES.items():
            P[at(a)] = S[k]
        for a, k in {"live": "cur", "live_mem": "cur", **PRACTISED}.items():
            E[at(a)] = S[k]
        h, given = None, ["none"] * len(lin)
        if S["mem"] is not None:
            h = torch.zeros(len(lin), *S["mem"].shape[1:], device="cuda")
            h[at("live_mem")], h[at("frozen0_mem")] = S["mem"], S["mem"]
            given = [x if ARMS[i % self.nA].endswith("_mem") else "none" for i, x in enumerate(prints(h))]
        q = RC.Pupils(C, P, [(*self.imp.who["edits"][l], g) for l in lin], world(self.fam, deep=self.deep, end=self.lesson["end"], curved=self.lesson["curved"], sub_Q=self.lesson["each"], sub_steps=self.lesson["length"], broad=tuple(self.lesson["broad"]), slice=1), self.practice, self.M, self.sub, tag=f"{self.imp.who['schedules'][0]} {g}")
        t = Trace(len(lin))
        s = RC.course(Mixed(C, E, self.z), q, self.M, after=t, state=None if h is None else dict(a=0, P=q.init(1), m=P * 0, v=P * 0, old=None, L=None, l0=None, h=h, loss=[], rules=[]))
        D, who = s["P"], prints(E)
        for a in FIXED:
            for i in at(a).tolist():
                who[i] = "rule " + self.about["rules"][FIXED[a]]
        rec = {"recipient": prints(P), "editor": who, "who": prints(D), "memory_in": given, "memory_out": prints(s["h"]), "edit_all": t.done(), "edit_rules": raw(torch.stack(s["rules"], 1)), "edit_loss": raw(torch.cat(s["loss"], 1)),
               "networks": self.networks(D, lin), "steps": self.M, "updates_edit": [q.spent // len(lin)] * len(lin), "updates_networks": [JUDGED] * len(lin), "target_steps": q.spent, **self.imp(lambda row: C.bind(D[row]), lin)}
        rec["updates_made"] = F.MADE[0] - made                                               # counted where they were made, not added up from the arms
        return rec, {**{k: D[at(a)].clone() for k, a in LINES.items()}, "mem": s["h"][at("live")].clone()}, D


def roster(fam, prepared, lr, deep, M, gens, where="bank_lineage"):
    """What is fixed before the first lineage: one set of settings and, for every lineage, its first editor, its recipients and its problems."""
    out = None
    for first in range(0, 48, LIN):
        X = Experiment(fam, first, prepared, lr, deep, M, where)
        about = {k: v for k, v in X.about.items() if k != "lineages"}
        out = out or {"manifest": json.loads(json.dumps(dict(about, generations=gens))), "lineages": {}}
        r0, i0 = np.reshape(prints(X.imp.r), (LIN, 4)).tolist(), prints(X.I0)
        for l in range(LIN):
            out["lineages"][str(first + l)] = {"I0": i0[l], "R0": r0[l], "problems": BK.same(X.bank.plan[first + l])}
        del X
        gc.collect()                                                                         # pools of 2 GB each hang in cycles
        torch.cuda.empty_cache()
    out["trial"] = sorted(trial(fam)[1])                                                     # recipients that a registered lineage must not have, for the reader
    p = roster_of(where)
    if os.path.exists(p):
        raise SystemExit("the roster exists and is not made again")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print("roster of", len(out["lineages"]), "lineages")


def trial(fam):
    """Everything the trial lineages (pilot, rehearsals, positive controls) draw: names and fingerprints of recipients."""
    a, p = set(), set()
    for f in range(0, BK.UNITS["bank_trial"], LIN):
        x = Improving(f, fam, None, None, "bank_trial")
        a |= {json.dumps(v) for k, l in x.who.items() for v in l}
        p |= set(prints(x.r))
    return a, p


TAKEN = os.path.join(os.path.dirname(ROSTER), "taken")
REGISTERED = {"bank_lineage": ("lineages.json", "lineage"), "bank_weak": ("lineages_weak.json", "weak")}      # two registered experiments: a competent and a weak first editor


def roster_of(where):
    return os.path.join(os.path.dirname(ROSTER), REGISTERED[where][0])


def place(where, l):
    return os.path.join(TAKEN, f"{REGISTERED[where][1]}_{l}.json")


def allowed(X, gens):
    """Before anything is judged: settings, first editors, recipients and problem numbers of these very lineages are those of the committed roster (R000010/F29)."""
    p = roster_of(X.about["pool"][0])
    if not os.path.exists(p):
        raise SystemExit("no roster: nothing may be judged on the bank of the lineages")
    ro, now = json.load(open(p)), json.loads(json.dumps(dict(X.about, generations=gens)))
    if set(ro["manifest"]) != set(now) - {"lineages"} or any(now[k] != v for k, v in ro["manifest"].items()):
        raise SystemExit("other settings than in the roster")
    r0, i0 = np.reshape(prints(X.imp.r), (LIN, 4)).tolist(), prints(X.I0)
    seen, known = trial(X.fam)
    if seen & {json.dumps(v) for l in X.imp.who.values() for v in l} or known & {x for r in r0 for x in r}:
        raise SystemExit("recipients, origins or practice streams of the trial lineages (R000012/F35)")
    for l in range(LIN):
        if ro["lineages"].get(str(X.first + l)) != {"I0": i0[l], "R0": r0[l], "problems": BK.same(X.bank.plan[X.first + l])}:
            raise SystemExit(f"lineage {X.first + l}: not the first editor, recipients or problems of the roster")


def reserve(name, lineages, where="bank_lineage"):
    """Every lineage of the bank is taken once, by one run, whatever the name and wherever results are written: one file per lineage in the repository, made only if it is not there."""
    os.makedirs(TAKEN, exist_ok=True)
    token = os.urandom(8).hex()
    for l in lineages:
        try:
            with open(place(where, l), "x") as f:
                json.dump({"lineage": l, "name": name, "token": token, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
        except FileExistsError:
            raise SystemExit(f"lineage {l} is taken: " + open(place(where, l)).read())
    return token


def held(name, x):
    """A run that goes on is the one that took these lineages, and its weights on disk are those its record speaks of."""
    for l in x["lineages"]:
        p = place(x["pool"][0], l)
        if not os.path.exists(p) or {k: json.load(open(p))[k] for k in ("name", "token")} != {"name": name, "token": x["token"]}:
            raise SystemExit(f"lineage {l} is not held by this run")


def checkpoint(keep, x):
    """The state after the last stored generation, compared with the record."""
    g = len(x["gens"])
    d = RD.load(f"{keep}_{g}")
    S = {"mem": None, **{k: v.to("cuda" if torch.cuda.is_available() else "cpu") for k, v in d["S"].items()}}
    at = lambda k, a: [x["gens"][-1][k][l * len(ARMS) + ARMS.index(a)] for l in range(LIN)]
    want = {k: x["I0"]["who"] for k in LINES} if g == 0 else {**{k: at("who", a) for k, a in LINES.items()}, "mem": at("memory_out", "live")}
    if any(prints(S[k]) != v for k, v in want.items()):
        raise SystemExit(f"{keep}: the weights on disk are not those of the record")
    return S


class Attempt:
    """Receipt of one try at one generation, by a run or a replay: written before its first update, closed whatever happens, never overwritten (R000011/F34). A try that was killed stays
    open; the reader charges it in full."""

    def __init__(self, kind, name, g, lineages):
        self.x = {"kind": kind, "name": name, "generation": g, "lineages": lineages, "attempt": os.urandom(6).hex(), "begun": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "finished": False, "updates_made": None}
        self.file, self.made = "attempt_{kind}_{name}_{generation}_{attempt}".format(**self.x), F.MADE[0]
        RD.save(self.file, self.x)

    def __enter__(self):
        return self.x

    def __exit__(self, kind, *_):
        self.x.update(finished=kind is None, updates_made=F.MADE[0] - self.made, ended=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        RD.save(self.file, self.x)


def main(name, gens, *a):
    keep, x = f"lineages_{name}", None
    p = f"{RD.RUNS}/{keep}.json"
    if os.path.exists(p):
        x = json.load(open(p))
        if x["complete"]:
            raise SystemExit(f"{keep} is finished and is not made again")
    X = Experiment(*a)
    registered = X.about["pool"][0] in REGISTERED
    if x and any(json.loads(json.dumps(v)) != x[k] for k, v in X.about.items()):
        raise SystemExit(f"{keep} was begun under other settings")
    if registered:
        allowed(X, gens)
        held(name, x) if x else None
    if x is None:
        x = {"name": name, "generations": gens, "token": reserve(name, X.about["lineages"], X.about["pool"][0]) if registered else "development", **X.about, "attempts": [], "gens": [], "complete": False}
        RD.save(keep, x)                                                                     # from here on this run holds its lineages, also if the start is interrupted
    if "R0" not in x:
        with Attempt("run", name, 0, x["lineages"]) as t:
            x.update(X.zero())
            RD.keep(f"{keep}_0", {"S": {k: X.I0.cpu() for k in LINES}})
            x["attempts"].append(t["attempt"])
            RD.save(keep, x)
    for g in range(len(x["gens"]) + 1, gens + 1):
        S = checkpoint(keep, x)
        with Attempt("run", name, g, x["lineages"]) as t:
            rec, S, D = X.generation(g, S)
            x["gens"].append(dict(rec, wall_s=round(time.time() - X.t0)))
            x["attempts"].append(t["attempt"])
            RD.keep(f"{keep}_{g}", {"S": {k: v.cpu() for k, v in S.items()}, "D": D.cpu()})
            RD.save(keep, dict(x, complete=g == gens))
        print(name, "generation", g, "stored", round(time.time() - X.t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)


def rebuilt(x):
    return Experiment(x["family"], x["lineages"][0], x["prepared"], x["lr"], x["deep"], x["M"], x["pool"][0])


def preflight(X, x, name, gens):
    """All of a replay's inputs against the record, before anything is computed (R000011/F32): only generations that are recorded, the same settings and source, for registered runs the
    roster and the reservation, the same first editors, recipients and problems, and for every generation asked for the stored parents the record speaks of. -> parents by generation"""
    if not gens or len(set(gens)) != len(gens) or not set(gens) <= set(range(len(x["gens"]) + 1)) or "R0" not in x:
        raise SystemExit(f"{name}: recorded are the start and {len(x['gens'])} generations; only these can be replayed, each once per call")
    other = [k for k, v in json.loads(json.dumps(X.about)).items() if x.get(k) != v]
    if other:
        raise SystemExit(f"{name} was made under other settings: {other}")
    if x["pool"][0] in REGISTERED:
        allowed(X, x["generations"])
        held(name, x)
    if prints(X.I0) != x["I0"]["who"] or np.reshape(prints(X.imp.r), (LIN, 4)).tolist() != x["R0"]["who"]:
        raise SystemExit(f"{name}: other first editors or recipients than in the record")
    if any(BK.same(p) != BK.same(X.bank.plan[l]) for l, r in zip(x["lineages"], x["R0"]["problems"]) for p in r):
        raise SystemExit(f"{name}: other problems than in the record")
    return {g: checkpoint(f"lineages_{name}", dict(x, gens=x["gens"][:g - 1])) for g in gens if g}


def replay(name, *gens):
    """The stored parents, the same code: does everything come out again? The start (0) stores the digest of its own numbers, which the reader compares with the record."""
    global MR, LIN, ROWS
    x = json.load(open(f"{RD.RUNS}/lineages_{name}.json"))
    if len(x["lineages"]) != LIN:                                                            # a trial
        MR, LIN, ROWS, F.FAST["again"] = x["MR"], len(x["lineages"]), PORTION * len(x["lineages"]), True
    X = rebuilt(x)
    S = preflight(X, x, name, gens)
    for g in gens:
        with Attempt("replay", name, g, x["lineages"]) as t:
            rec = json.loads(json.dumps(X.generation(g, S.pop(g))[0] if g else X.zero()))
            was = {k: v for k, v in x["gens"][g - 1].items() if k != "wall_s"} if g else {k: x[k] for k in ("updates_start", "R0", "I0")}
            out = {k: v == was.get(k) for k, v in rec.items()}
            out["nothing else in the record"] = set(was) == set(rec)
            t.update(source=X.about["source"], parent="start" if g < 2 else content(parent(x["gens"][g - 2])), same=out, content=content(rec))
        print(name, "generation", g, "again:", all(out.values()), [k for k, v in out.items() if not v], flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "replay":
        replay(a[0], *map(int, a[1:]))
        sys.exit()
    if sys.argv[1] == "roster":
        roster(a[0], a[1], float(a[2]), float(a[3]), int(a[4]), int(a[5]), *a[6:])
        sys.exit()
    if len(a) > 9:
        MR, LIN = int(a[9]), int(a[10])
        ROWS = LIN * PORTION
        F.FAST["again"] = True
    main(a[0], int(a[7]), a[1], int(a[2]), a[3], float(a[4]), float(a[5]), int(a[6]), a[8])
