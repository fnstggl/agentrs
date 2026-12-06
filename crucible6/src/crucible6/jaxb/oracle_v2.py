"""Contract oracle for v2 worlds (NOT the reference backend; that is crucible6.ref, workstream CD).

A loop-level reading of INTERFACE_CONTRACTS_v2 section 3 with the lead rulings, derived from the architect's prototype
(docs/research/M2_PROTOTYPES/m2world.py, a transcription of the draft) with the rulings applied:
L1 contact conduction (weight 1 across unbonded edges of two conducting cells), L2 DETACH refunds bond_energy to the
agent (cap, excess heat at the agent's cell), L5 firing needs heat >= ex_energy + 1 and sends 1 unit to the sink,
L6 per-cell threshold, L11/L12 EXEC and disabled layers are charged and fail, L14 most specific agent REACT.
Used to test jaxb v2 until ref v2 lands, and as a second reading (disagreements with ref = contract ambiguities).
v1 phases are the v1 oracle's; agents use Python integers, grid phases numpy int64.
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from . import m2spec

ROCK = schema.TERRAIN_ROCK
REL_OFF = (3, 0, 1)
I64 = np.int64


def _shift(f, dy, dx, fill=0):
    out = np.full_like(f, fill)
    H, W = f.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = f[ys, xs]
    return out


def _sat_dot(m, coef):
    return np.minimum(m, 3).astype(I64) @ np.asarray(coef, I64)


def _degree(B):
    d = B[:, :, 0].astype(I64) + B[:, :, 1]
    d[:, 1:] += B[:, :-1, 0]
    d[1:, :] += B[:-1, :, 1]
    return d


def _bond_slot(fy, fx, gy, gx):
    if gy == fy and gx == fx + 1:
        return fy, fx, 0
    if gy == fy and gx == fx - 1:
        return gy, gx, 0
    if gx == fx and gy == fy + 1:
        return fy, fx, 1
    return gy, gx, 1


def _flood(B, sy, sx, N):
    be, bs = B[:, :, 0] > 0, B[:, :, 1] > 0
    M = np.zeros(be.shape, bool)
    M[sy, sx] = True
    for _ in range(N):
        D = M.copy()
        D[:, :-1] |= M[:, 1:] & be[:, :-1]
        D[:, 1:] |= M[:, :-1] & be[:, :-1]
        D[:-1, :] |= M[1:, :] & bs[:-1, :]
        D[1:, :] |= M[:-1, :] & bs[:-1, :]
        if np.array_equal(D, M):
            break
        M = D
    return M, int(M.sum()) <= N


def _edge_flows(field, gv, gh, s):
    delta = np.zeros_like(field)
    d = field[:-1, :] - field[1:, :]
    f = np.sign(d) * ((np.abs(d) * gv) >> s)
    delta[:-1, :] -= f
    delta[1:, :] += f
    d = field[:, :-1] - field[:, 1:]
    f = np.sign(d) * ((np.abs(d) * gh) >> s)
    delta[:, :-1] -= f
    delta[:, 1:] += f
    return delta


def step(cfg, P: dict, st: dict, actions, coverage: dict | None = None):
    m2 = m2spec.m2_of(cfg)
    H, W, A, K = cfg.height, cfg.width, cfg.n_agents, cfg.chemistry.n_species
    NA = cfg.chemistry.n_atoms

    def bump(key, n=1):
        if coverage is not None and n:
            coverage[key] = coverage.get(key, 0) + int(n)

    t = int(st["tick"])
    terrain = np.asarray(st["cell_terrain"])
    m = np.asarray(st["cell_matter"]).astype(I64).copy()
    heat = np.asarray(st["cell_heat"]).astype(I64).copy()
    alive = [int(v) for v in st["agent_alive"]]
    alive0 = alive[:]
    pos = [[int(v) for v in r] for r in st["agent_pos"]]
    dirs = [int(v) for v in st["agent_dir"]]
    energy = [int(v) for v in st["agent_energy"]]
    carry = [[int(v) for v in r] for r in st["agent_carry"]]
    B = np.asarray(st["cell_bond"]).astype(I64).copy()
    ex = np.asarray(st["cell_excite"]).astype(I64).copy()
    mark = np.asarray(st["cell_mark"]).astype(I64).copy()
    mass = np.asarray(P["species_mass"], I64)
    origin = np.arange(H * W, dtype=I64).reshape(H, W)
    stim = np.zeros((H, W), I64)
    e_before = energy[:]
    reac = np.asarray(P["rx_reactants"], I64)
    prod = np.asarray(P["rx_products"], I64)
    R = reac.shape[0]
    cat = [int(v) for v in P["rx_catalyst"]]
    de = [int(v) for v in P["rx_delta_e"]]
    cap = cfg.agent_energy_cap
    acts = [int(v) for v in np.asarray(actions).reshape(-1)]
    b = m2spec.v1_n_actions(cfg)
    a_react, a_heat, a_emit0 = schema.a_react(cfg), schema.a_heat(cfg), schema.a_emit(cfg, 0)
    costs = m2spec.action_cost_table(cfg)
    ev = {"ok": [0] * A, "act_front": [[-1, -1] for _ in range(A)], "act_dir": [-1] * A,
          "rx_agent_count": [0] * R, "push_mass": [0] * A, "bond_units_made": 0}

    def inb(y, x):
        return 0 <= y < H and 0 <= x < W

    def solid(y, x):
        return terrain[y, x] == ROCK or int(m[y, x] @ mass) >= cfg.solid_mass

    def occupied(y, x, me=-1):
        return any(alive[j] and j != me and pos[j][0] == y and pos[j][1] == x for j in range(A))

    def holds(y, x):
        return int(m[y, x].sum()) > 0

    def aff(y, x):
        return int(_sat_dot(m[y, x], P["species_bond_aff"]))

    # 1 basal
    for i in range(A):
        if alive[i]:
            c = min(cfg.basal_cost, energy[i])
            energy[i] -= c
            heat[pos[i][0], pos[i][1]] += c
    # 2 actions
    order = [int(v) for v in rng.agent_order(np, P["seed"], np.int64(t), A)]
    last_a = [int(v) for v in st["agent_last_action"]]
    last_ok = [int(v) for v in st["agent_last_ok"]]
    sig = [0] * A
    for i in order:
        if not alive[i]:
            continue
        a = acts[i]
        cost = costs[a]
        y, x = pos[i]
        d = dirs[i]
        fy, fx = y + schema.DIRS[d][0], x + schema.DIRS[d][1]
        ev["act_front"][i] = [fy, fx]
        ev["act_dir"][i] = d
        ok = 0
        if energy[i] >= cost:
            energy[i] -= cost
            heat[y, x] += cost
            if a == schema.A_WAIT:
                ok = 1
            elif a == schema.A_MOVE:
                if inb(fy, fx) and not solid(fy, fx) and not occupied(fy, fx, i):
                    pos[i] = [fy, fx]
                    ok = 1
            elif a == schema.A_TURN_L:
                dirs[i] = (d + 3) % 4
                ok = 1
            elif a == schema.A_TURN_R:
                dirs[i] = (d + 1) % 4
                ok = 1
            elif 4 <= a < 4 + K:
                k = a - 4
                if inb(fy, fx) and terrain[fy, fx] != ROCK:
                    n = min(cfg.grasp_units, int(m[fy, fx, k]), cfg.carry_cap - sum(carry[i]))
                    if n > 0:
                        m[fy, fx, k] -= n
                        carry[i][k] += n
                        ok = 1
            elif 4 + K <= a < 4 + 2 * K:
                k = a - 4 - K
                if inb(fy, fx) and terrain[fy, fx] != ROCK and not occupied(fy, fx, i):
                    n = min(cfg.grasp_units, carry[i][k])
                    if n > 0:
                        carry[i][k] -= n
                        m[fy, fx, k] += n
                        ok = 1
            elif a == a_react:                           # L14: most reactant units, then lowest index
                applicable = [r for r in range(R)
                              if all(carry[i][k] >= reac[r, k] for k in range(K))
                              and (cat[r] == -1 or carry[i][cat[r]] >= 1) and energy[i] + de[r] >= 0]
                if applicable:
                    r = max(applicable, key=lambda rr: (int(reac[rr].sum()), -rr))
                    bump("agent_react")
                    bump("agent_react_specific_over_first", r != applicable[0])
                    for k in range(K):
                        carry[i][k] += int(prod[r, k] - reac[r, k])
                    energy[i] += de[r]
                    ev["rx_agent_count"][r] += 1
                    ok = 1
                if energy[i] > cap:
                    heat[y, x] += energy[i] - cap
                    energy[i] = cap
            elif a == a_heat:
                n = min(cfg.heat_units, energy[i])
                if inb(fy, fx) and terrain[fy, fx] != ROCK and n > 0:
                    energy[i] -= n
                    heat[fy, fx] += n
                    ok = 1
            elif a_emit0 <= a < b:
                sig[i] = a - a_emit0 + 1
                ok = 1
            elif b <= a < b + 6:
                if m2.bonds:
                    is_att = a < b + 3
                    rel = (a - b) % 3
                    gd = (d + REL_OFF[rel]) % 4
                    gy, gx = fy + schema.DIRS[gd][0], fx + schema.DIRS[gd][1]
                    if inb(fy, fx) and inb(gy, gx):
                        oy, ox, ch = _bond_slot(fy, fx, gy, gx)
                        s_ = int(B[oy, ox, ch])
                        if is_att:
                            if (terrain[fy, fx] != ROCK and terrain[gy, gx] != ROCK and holds(fy, fx)
                                    and holds(gy, gx) and aff(fy, fx) + aff(gy, gx) >= int(P["bond_threshold"])
                                    and s_ < m2.bond_max and energy[i] >= m2.bond_energy):
                                B[oy, ox, ch] = s_ + 1
                                energy[i] -= m2.bond_energy
                                ev["bond_units_made"] += 1
                                ok = 1
                                bump("attach")
                        elif s_ >= 1:                    # L2: refund to the agent, cap, excess heat at the agent
                            B[oy, ox, ch] = s_ - 1
                            energy[i] += m2.bond_energy
                            if energy[i] > cap:
                                heat[y, x] += energy[i] - cap
                                energy[i] = cap
                            ok = 1
                            bump("detach")
            elif a == b + 6:
                if m2.push and inb(fy, fx) and terrain[fy, fx] != ROCK and (holds(fy, fx) or _degree(B)[fy, fx] > 0):
                    dy, dx = schema.DIRS[d]
                    deg = _degree(B)
                    C, small = _flood(B, fy, fx, m2.push_max_cells)
                    good = small
                    if not small:
                        bump("push_too_large")
                    if good:
                        for cy, cx in zip(*np.nonzero(C)):
                            if occupied(cy, cx):
                                good = False
                                bump("push_blocked_agent_on_component")
                                break
                            ty, tx = cy + dy, cx + dx
                            if not inb(ty, tx) or terrain[ty, tx] == ROCK:
                                good = False
                                bump("push_blocked_rock_or_border")
                                break
                            if not C[ty, tx] and (holds(ty, tx) or deg[ty, tx] > 0 or ex[ty, tx] != 0
                                                  or occupied(ty, tx)):
                                good = False
                                bump("push_blocked_target")
                                break
                    if good:
                        Mc = int((m[C] @ mass).sum())
                        w = 1 + (Mc >> m2.push_mass_shift)
                        if Mc <= m2.push_force and energy[i] >= w:
                            energy[i] -= w
                            heat[y, x] += w
                            ev["push_mass"][i] = Mc
                            Cd = _shift(C, dy, dx, False)
                            vac = C & ~Cd
                            for arr, fill in ((m, 0), (B, 0), (ex, 0), (mark, 0), (origin, -1)):
                                Cx = C[..., None] if arr.ndim == 3 else C
                                Cdx = Cd[..., None] if arr.ndim == 3 else Cd
                                vx = vac[..., None] if arr.ndim == 3 else vac
                                movedv = _shift(np.where(Cx, arr, fill), dy, dx, fill)
                                arr[...] = np.where(Cdx, movedv, np.where(vx, fill, arr))
                            ok = 1
                            bump("push")
                            bump("push_multi_cell", int(C.sum()) > 1)
                        else:
                            bump("push_blocked_mass_or_energy")
            elif a == b + 7:
                if m2.excitation and inb(fy, fx) and terrain[fy, fx] != ROCK and energy[i] >= m2.spark_energy:
                    energy[i] -= m2.spark_energy
                    heat[fy, fx] += m2.spark_energy
                    stim[fy, fx] += m2.act_stim
                    ok = 1
                    bump("activate")
            elif b + 8 <= a <= b + 8 + m2.n_marks:
                if m2.marks and inb(fy, fx) and terrain[fy, fx] != ROCK and holds(fy, fx):
                    mark[fy, fx] = a - b - 8
                    ok = 1
                    bump("mark")
            # EXEC (b + 9 + n_marks): charged and fails in jaxb's domain (L11 / L12)
        last_a[i] = a
        last_ok[i] = ok
        ev["ok"][i] = ok
    # 3 signals, 4 deaths
    died = [0] * A
    for i in range(A):
        if alive[i] and energy[i] == 0:
            alive[i] = 0
            died[i] = 1
            for k in range(K):
                m[pos[i][0], pos[i][1], k] += carry[i][k]
                carry[i][k] = 0
    # 5 environment
    not_rock = terrain != ROCK
    heat += np.asarray(P["sun"], I64)
    e_in = int(np.asarray(P["sun"], I64).sum())
    atoms_in = np.zeros(NA, I64)
    for q in range(len(P["src_species"])):
        if (t + int(P["src_phase"][q])) % int(P["src_period"][q]) != 0:
            continue
        sy_, sx_, sk_ = int(P["src_y"][q]), int(P["src_x"][q]), int(P["src_species"][q])
        if terrain[sy_, sx_] == ROCK:
            continue
        m[sy_, sx_, sk_] += 1
        atoms_in += np.asarray(P["species_comp"][sk_], I64)
        e_in += int(P["species_mu"][sk_])
    fire_cost = 0
    ex_fired = 0
    if m2.excitation:                                    # 5.3
        exv = _sat_dot(m, P["species_excit"])
        ihv = _sat_dot(m, P["species_inhib"])
        src = np.where(ex == 1, np.where(ihv >= int(P["ih_min"]), -1, 1), 0)
        bE, bS = B[:, :, 0], B[:, :, 1]
        nb = ((_shift(bS, 1, 0), _shift(src, 1, 0)), (bE, _shift(src, 0, -1)), (bS, _shift(src, -1, 0)),
              (_shift(bE, 0, 1), _shift(src, 0, 1)))
        inp = stim.copy()
        for bnd, sn in nb:
            inp += bnd * sn
        if m2.contact_conduction:
            cc = _sat_dot(m, P["species_econd"]) >= int(P["econd_min"])
            ccn = (_shift(cc, 1, 0, False), _shift(cc, 0, -1, False), _shift(cc, -1, 0, False), _shift(cc, 0, 1, False))
            for (bnd, sn), cn in zip(nb, ccn):
                add = np.where((bnd == 0) & cc & cn, sn, 0)
                inp += add
                bump("contact_conduction_input", int((add != 0).sum()))
        th = np.maximum(1, int(P["ex_threshold_base"]) - _sat_dot(m, P["species_excitability"]))
        exe = int(P["ex_energy"])
        excitable = not_rock & (exv >= int(P["ex_min"]))
        fired = ((ex == 0) & excitable & (heat >= exe + 1)
                 & ((inp >= th) | ((heat >= int(P["ex_fire_heat"])) & (inp >= 0))))
        refr = -int(P["ex_refractory"])
        new = np.where(fired, 1, np.where(ex == 1, refr, np.where((ex <= 0) & (inp < 0), refr,
                                                                    np.where(ex < 0, ex + 1, 0))))
        bump("inhibition_rearm", int(((ex <= 0) & (inp < 0) & ~fired).sum()))
        heat = heat - np.where(fired, exe + 1, 0) + np.where(ex == 1, exe, 0)
        ex = new
        ex_fired = int(fired.sum())
        fire_cost = ex_fired
        bump("ex_fired", ex_fired)
    cond_all = None                                      # L15 / amendment v2.1 1.2: snapshot at the start of 5.4
    code = P.get("rx_cond")
    if code is not None and np.any(np.asarray(code) != 0):
        from .. import law
        exs = ex if m2.excitation else np.zeros((H, W), I64)
        degs = (law.bond_degree(np, B.astype(np.int32)) if m2.bonds else np.zeros((H, W), np.int32))
        fields = law.cell_fields(np, heat.astype(np.int32), exs.astype(np.int32), degs,
                                 np.moveaxis(m.astype(np.int32), -1, 0))
        cond_all = law.eval_np(np.asarray(code, np.int32), fields) != 0
    rx_cell = [0] * R                                    # 5.4
    for r in range(R):
        act = np.full((H, W), int(P["rx_activation"][r]), I64)
        if m2.ex_chem:
            act = np.where(ex == 1, np.maximum(0, act - int(P["rx_ex_drop"][r])), act)
        f = not_rock.copy()
        for k in range(K):
            f &= m[:, :, k] >= reac[r, k]
        if cat[r] != -1:
            f &= m[:, :, cat[r]] >= 1
        f &= (heat >= act) & (heat + de[r] >= 0)
        if cond_all is not None:
            bump("condition_blocked", int((f & ~cond_all[r]).sum()))
            bump("condition_passed", int((f & cond_all[r]).sum()))
            f &= cond_all[r]
        if f.any():
            m[f] += prod[r] - reac[r]
            heat[f] += de[r]
        rx_cell[r] = int(f.sum())
        if m2.ex_chem:
            bump("ex_coupled_firings", int((f & (ex == 1) & (heat - np.where(f, de[r], 0)
                                                               < int(P["rx_activation"][r]))).sum()))
    g = np.minimum(16, np.asarray(P["terrain_cond"], I64)[terrain] + _sat_dot(m, P["species_cond"]))   # 5.5
    heat = heat + _edge_flows(heat, np.minimum(g[:-1], g[1:]), np.minimum(g[:, :-1], g[:, 1:]), cfg.cond_shift)
    free = not_rock & (_degree(B) == 0)                  # 5.6
    fv = (free[:-1] & free[1:]).astype(I64)
    fh = (free[:, :-1] & free[:, 1:]).astype(I64)
    for k in range(K):
        mk = int(P["species_mobility"][k])
        if mk > 0:
            m[:, :, k] = m[:, :, k] + _edge_flows(m[:, :, k], fv * mk, fh * mk, cfg.mobility_shift)
    hold = m.sum(-1) > 0                                 # 5.7 (every v2 world)
    rel = np.zeros((H, W), I64)
    broken = 0
    if True:
        affv = _sat_dot(m, P["species_bond_aff"])
        for ch, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
            s_ = B[:, :, ch]
            hb = _shift(hold, -dy, -dx, False)
            ab = _shift(affv, -dy, -dx, 0)
            hn = _shift(heat, -dy, -dx, 0)
            valid = hold & hb & (affv + ab >= int(P["bond_threshold"]))
            brk = (s_ > 0) & ~valid
            melt = (s_ > 0) & valid & (np.maximum(heat, hn) >= int(P["bond_melt_heat"]))
            rel += np.where(brk, s_ * m2.bond_energy, 0) + np.where(melt, m2.bond_energy, 0)
            broken += int(np.where(brk, s_, 0).sum() + melt.sum())
            bump("bond_dissolved", int(brk.sum()))
            bump("bond_melted", int(melt.sum()))
            B[:, :, ch] = np.where(brk, 0, np.where(melt, s_ - 1, s_))
    empty = ~hold
    rel += np.where(empty & (ex == 1), int(P["ex_energy"]), 0)
    ex = np.where(empty, 0, ex)
    mark = np.where(empty, 0, mark)
    heat = heat + rel
    loss = heat >> cfg.rad_shift                         # 5.8
    heat = heat - loss
    e_out = int(loss.sum()) + fire_cost
    out = {
        "tick": np.int64(t + 1),
        "cell_terrain": terrain.astype(np.int32),
        "cell_matter": m.astype(np.int32),
        "cell_heat": heat.astype(np.int32),
        "agent_alive": np.asarray(alive, np.int32),
        "agent_pos": np.asarray(pos, np.int32).reshape(A, 2),
        "agent_dir": np.asarray(dirs, np.int32),
        "agent_energy": np.asarray(energy, np.int32),
        "agent_carry": np.asarray(carry, np.int32).reshape(A, K),
        "agent_signal": np.asarray(sig, np.int32),
        "agent_last_action": np.asarray(last_a, np.int32),
        "agent_last_ok": np.asarray(last_ok, np.int32),
        "agent_last_denergy": np.asarray([energy[i] - e_before[i] if alive0[i] else 0 for i in range(A)], np.int32),
        "agent_age": np.asarray([int(st["agent_age"][i]) + (1 if alive[i] else 0) for i in range(A)], np.int32),
        "ledger_energy_in": np.int64(int(st["ledger_energy_in"]) + e_in),
        "ledger_energy_out": np.int64(int(st["ledger_energy_out"]) + e_out),
        "ledger_atoms_in": (np.asarray(st["ledger_atoms_in"], I64) + atoms_in).astype(np.int64),
        "ledger_atoms_out": np.asarray(st["ledger_atoms_out"], np.int64).copy(),
        "cell_bond": B.astype(np.int32),
        "cell_excite": ex.astype(np.int32),
        "cell_mark": mark.astype(np.int32),
    }
    events = {
        "actions": np.asarray(acts, np.int32),
        "ok": np.asarray(ev["ok"], np.int32),
        "died": np.asarray(died, np.int32),
        "rx_cell_count": np.asarray(rx_cell, np.int32),
        "rx_agent_count": np.asarray(ev["rx_agent_count"], np.int32),
        "energy_in": np.int64(e_in),
        "energy_out": np.int64(e_out),
        "atoms_in": atoms_in,
        "act_front": np.asarray(ev["act_front"], np.int32).reshape(A, 2),
        "act_dir": np.asarray(ev["act_dir"], np.int32),
        "origin": origin.astype(np.int32),
        "ex_fired": np.int32(ex_fired),
        "bond_units_made": np.int32(ev["bond_units_made"]),
        "bond_units_broken": np.int32(broken),
        "push_mass": np.asarray(ev["push_mass"], np.int32),
        "vm_steps": np.zeros(A, np.int32),
        "vm_status": np.zeros(A, np.int32),
    }
    return out, events
