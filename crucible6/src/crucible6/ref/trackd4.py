"""Track D (scripted, privileged design, honest perception) designed experiments on the REFERENCE v4 transition:
MEASURE, INSCRIBE and READ carry the information the identifiability gate (gen.identify, contract v4 4.3) assumes.

The science relay, on a world admitted by the gate:
  1. a scientist (slot 0) runs the gate's first selected trial in the lab (RELEASE the kit, heat, MEASURE the
     product) and keeps only what it perceives: its own ``agent_reading`` stream;
  2. it dictates its readings at the designed informative ticks (two symbols per reading: the base-S digits of
     min(value, S^2 - 1), each + 1) through its parallel speech (v3 utterances) and INSCRIBEs its speech buffer on the lab cell (which holds the
     experiment's matter);
  3. at a publication cell (RELEASE one unit there, then INSCRIBE), a reader (slot 1) that never measured READs
     the record from the other side;
  4. the reader's decoder compares the decoded values with each candidate program's predicted values (the
     designer simulates the same scenario once per candidate: privileged design) and names the candidates that
     match. Success = the true program alone.
Conditions: "intact"; "no_record" (the scientist WAITs instead of INSCRIBE: the reader reads a blank cell);
"no_measure" (the scientist WAITs instead of every MEASURE: it has nothing to dictate). Track D shows the world
affords identification by experiment and transmission by records; it is never evidence that a learner does it.
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..gen import identify, schema3, schema4
from ..schema import A_WAIT, DIRS, TERRAIN_ROCK
from .invariants import invariants
from .step import step


def publication_site(cfg, params, state):
    """(scientist cell, heading), the record cell L, (reader cell, heading): L empty and non-ROCK, both neighbours
    non-ROCK, non-solid and not sources (hash order, as the lab sites)."""
    H, W = cfg.height, cfg.width
    terrain, matter = np.asarray(state["cell_terrain"]), np.asarray(state["cell_matter"])
    mass = np.asarray(params["species_mass"]).astype(np.int64)
    src = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}

    def ok(y, x):
        return (0 <= y < H and 0 <= x < W and terrain[y, x] != TERRAIN_ROCK and (y, x) not in src and
                int(matter[y, x].astype(np.int64) @ mass) < cfg.solid_mass)

    for c in range(H * W):
        ly, lx = divmod((c * 7919 + int(params["seed"])) % (H * W), W)
        if not ok(ly, lx) or matter[ly, lx].any():
            continue
        stands = [((ly - dy, lx - dx), d) for d, (dy, dx) in enumerate(DIRS) if ok(ly - dy, lx - dx)]
        if len(stands) >= 2:
            return stands[0], (ly, lx), stands[1]
    return None


def _two_agents(cfg, warm, sci, reader, carry: dict, energy: int):
    s = {k: np.array(v, copy=True) for k, v in warm.items()}
    for slot, ((y, x), d) in ((0, sci), (1, reader)):
        s["agent_alive"][slot] = 1
        s["agent_pos"][slot] = (y, x)
        s["agent_dir"][slot] = d
        s["agent_energy"][slot] = energy
        s["agent_carry"][slot] = 0
    for k, n in carry.items():
        s["agent_carry"][0, k] += n
    return s


def _run(cfg, params, s, script, s0=None):
    """Run a two-agent script [(scientist action, reader action, scientist utterance or None)]; returns (final
    state, scientist readings per tick, invariant failures)."""
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    s0 = s if s0 is None else s0
    readings, fails = [], 0
    for a0, a1, u0 in script:
        a = np.full(A, A_WAIT, np.int32)
        a[0], a[1] = a0, a1
        u = np.zeros((A, B), np.int32)
        if u0 is not None:
            u[0, :len(u0)] = u0
        s, ev = step(cfg, params, s, a, utter=u)
        fails += 0 if invariants(cfg, params, s0, s)["ok"] else 1
        readings.append(int(s["agent_reading"][0, 1]) if int(ev["measure_q"][0]) >= 0 else None)
    return s, readings, fails


def science_relay(cfg, params, state0, gate: dict, condition: str = "intact") -> dict:
    """One relay episode on an admitted world (``gate`` = gen.identify.identifiable's report): the gate's selected
    trials (each a rebuild of the lab from the warmed-up world, as in the gate), then the publication: at a
    readable cell the scientist RELEASEs one unit, dictates the informative readings and INSCRIBEs; the reader,
    standing on the other side, READs."""
    tr = next(t for t in gate["targets"] if t.get("trials"))
    r = tr["target"]
    S, L = cfg.n_symbols, schema4.record_len(cfg)
    Bw = schema3.bandwidth(cfg)
    warm = identify.warm_state(cfg, params, state0)
    alts, lib, sites, _ = identify.trial_library(cfg, params, r, gate["k"], warm,
                                                 identify.lab_sites(cfg, params, warm))
    trials = [lib[t["index"]] for t in tr["trials"]]      # the gate's selection (reports carry indices only)
    pub = publication_site(cfg, params, warm)
    if pub is None:
        return {"ok": False, "reason": "no_publication_site"}
    cands = [params] + [identify.with_program(params, r, a) for a in alts]
    S2 = S * S

    def code(v):                                         # two symbols per reading: base-S digits of min(v, S^2 - 1)
        if v is None:
            return [0, 0]
        v = min(max(int(v), 0), S2 - 1)
        return [v // S + 1, v % S + 1]

    plans = [identify.plan(cfg, params, r, t) for t in trials]
    labs = [identify.lab_state(cfg, params, warm, sites[t["site"]], kit) for t, (kit, _) in zip(trials, plans)]
    # designer: every candidate's predicted readings in each trial (the gate's own simulation)
    preds = [[_run(cfg, c, lab, [(a, A_WAIT, None) for a in acts])[1] for c in cands]
             for lab, (_, acts) in zip(labs, plans)]
    idx = []                                             # (trial, tick): first coded difference per alternative
    for j in range(1, len(cands)):
        for i, pr in enumerate(preds):
            diff = [t for t, (x, y) in enumerate(zip(pr[0], pr[j])) if x is not None and code(x) != code(y)]
            if diff:
                if (i, diff[0]) not in idx:
                    idx.append((i, diff[0]))
                break
    idx = sorted(idx)[:L // 2]
    # the experiments on the TRUE world, as the scientist perceives them
    meas, Q = schema4.a_measure(cfg, 0), schema4.n_quantities(cfg)
    readings, fails = [], 0
    for lab, (_, acts) in zip(labs, plans):
        run_acts = [A_WAIT if (condition == "no_measure" and meas <= a < meas + Q) else a for a in acts]
        _, rd, f = _run(cfg, params, lab, [(a, A_WAIT, None) for a in run_acts])
        readings.append(rd)
        fails += f
    # publication
    message = [c for i, t in idx for c in code(readings[i][t])]
    frames = [message[k:k + Bw] for k in range(0, len(message), Bw)]
    sci, _, reader = pub
    k0 = int(np.argmax(np.asarray(params["species_mass"]) < cfg.solid_mass))
    s0 = _two_agents(cfg, warm, sci, reader, {k0: 1}, 300)
    inscribe = schema4.a_inscribe(cfg) if condition != "no_record" else A_WAIT
    script = ([(schema.a_release(cfg, k0), A_WAIT, None)] + [(A_WAIT, A_WAIT, f) for f in frames] +
              [(inscribe, A_WAIT, None), (A_WAIT, schema4.a_read(cfg), None)])
    s3, _, f3 = _run(cfg, params, s0, script)
    got = [int(v) for v in s3["agent_read"][1]]
    F = schema4.speech_frames(cfg)                       # decoder: the message is the last frames of the buffer
    decoded = got[(F - len(frames)) * Bw:F * Bw][:len(message)] if any(got) else []
    matches = [j for j in range(len(cands)) if decoded and
               [c for i, t in idx for c in code(preds[i][j][t])] == decoded]
    return {"ok": True, "condition": condition, "target": int(r), "trials": len(trials),
            "informative_readings": len(idx), "record_symbols": int((np.asarray(got) > 0).sum()),
            "matches": matches, "identified": matches == [0], "invariant_failures": fails + f3}
