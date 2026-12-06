"""Metered VM (INTERFACE_CONTRACTS_v2 section 7, L11; reference backend only): programs are strips of marked bonded
cells; EXEC runs them with metered fuel; results act through marks and the port."""
import numpy as np
import pytest

from crucible6 import ref
from crucible6.gen import schema2
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema2 import VM_STATUS, M2Config
from crucible6.ref.vm import OPS

OP = {name: i for i, name in enumerate(OPS)}
COMP = [[1, 0], [0, 1], [1, 1]]


def vm_world(program, port_units=(1, 0, 0), bond_port=False, energy=1000, m2_kw=None, v2=None, extra=None):
    """Agent at (2, 0) facing east; program marks on (2, 1..L) (bonded), port (2, L+1) holding port_units."""
    m2 = M2Config(contact_conduction=False, vm=True, n_marks=16, **(m2_kw or {}))
    W = len(program) + 4 + (len(extra) + 1 if extra else 0)
    cfg = tiny_config(H=5, W=W, n_agents=1, m2=m2)
    laws = {"species_bond_aff": [3, 3, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 0, 0]}
    laws.update(v2 or {})
    p = tiny_params(cfg, COMP, v2=laws)
    m = np.zeros((5, W, 3), np.int32)
    mark = np.zeros((5, W), np.int32)
    L = len(program)
    for j, op in enumerate(program):
        m[2, 1 + j] = (0, 1, 0)
        mark[2, 1 + j] = op
    if port_units is not None:
        m[2, 1 + L] = port_units
    if extra:                                                   # a second strip after the port (for CALL)
        for j, op in enumerate(extra):
            m[2, 1 + L + j] = (0, 1, 0)
            mark[2, 1 + L + j] = op
    heat = np.full((5, W), 20, np.int32)
    s = tiny_state(cfg, matter=m, mark=mark, heat=heat, agents=[{"pos": (2, 0), "dir": 1, "energy": energy}])
    for j in range(L - 1):
        set_bond(s, (2, 1 + j), (2, 2 + j), 1)
    if bond_port:
        set_bond(s, (2, L), (2, L + 1), 1)
    if extra:
        for j in range(len(extra) - 1):
            set_bond(s, (2, 1 + L + j), (2, 2 + L + j), 1)
    return cfg, p, s


def exec_once(cfg, p, s):
    s1, ev = ref.step(cfg, p, s, [schema2.a_exec(cfg)])
    rep = ref.invariants(cfg, p, s, s1)
    assert rep["ok"], rep
    return s1, ev


def test_program_computes_and_writes_to_the_port():
    prog = [OP["LIT"], 5, OP["LIT"], 3, OP["ADD"], OP["LIT"], 8, OP["WR"]]   # port index L = 8
    cfg, p, s = vm_world(prog)
    s1, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and ev["vm_status"][0] == VM_STATUS["end"] and ev["vm_steps"][0] == 5
    assert s1["cell_mark"][2, 9] == 8
    assert s1["agent_energy"][0] == 1000 - cfg.basal_cost - cfg.m2.exec_cost - 5 * cfg.m2.vm_instr_cost


def test_halt_fuel_limit_and_error_statuses():
    cfg, p, s = vm_world([OP["NOP"], OP["HALT"], OP["NOP"]])
    _, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and ev["vm_status"][0] == VM_STATUS["halt"] and ev["vm_steps"][0] == 2
    cfg, p, s = vm_world([OP["NOP"]] * 6, energy=5)              # 5 - basal - exec = 3 instructions of fuel
    s1, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 0 and ev["vm_status"][0] == VM_STATUS["fuel"] and ev["vm_steps"][0] == 3
    cfg, p, s = vm_world([OP["JMP"], 8])                         # offset 8 - 8 = 0: loops until the step cap
    _, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 0 and ev["vm_status"][0] == VM_STATUS["limit"] and ev["vm_steps"][0] == cfg.m2.vm_max_steps
    cfg, p, s = vm_world([OP["DROP"]])                           # stack underflow
    _, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 0 and ev["vm_status"][0] == VM_STATUS["error"]
    cfg, p, s = vm_world([OP["LIT"]])                            # operand off the strip
    assert exec_once(cfg, p, s)[1]["vm_status"][0] == VM_STATUS["error"]


def test_conditional_jump_and_compare():
    # LIT 2, LIT 3, LT (-> 1), JZ +3 (not taken), LIT 9, LIT 12 (= L, the port), WR (mark port = 9)
    prog = [OP["LIT"], 2, OP["LIT"], 3, OP["LT"], OP["JZ"], 8 + 3, OP["LIT"], 9, OP["LIT"], 12, OP["WR"]]
    cfg, p, s = vm_world(prog)
    s1, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and s1["cell_mark"][2, 13] == 9
    prog[4] = OP["EQ"]                                           # 2 == 3 -> 0: JZ taken to pc 5 + 3 = 8 ...
    prog[8] = OP["HALT"]                                         # ... which halts before the write
    cfg, p, s = vm_world(prog)
    s1, ev = exec_once(cfg, p, s)
    assert ev["vm_status"][0] == VM_STATUS["halt"] and s1["cell_mark"][2, 13] == 0


def test_sense_and_excite_the_port():
    # sense matter[port, 0]; if it is exactly 1 jump (+3) to EXC, else HALT
    prog = [OP["LIT"], 0, OP["SNS"], OP["LIT"], 1, OP["SUB"], OP["JZ"], 8 + 3, OP["HALT"], OP["EXC"]]
    cfg, p, s = vm_world(prog, port_units=(1, 0, 0))             # port holds 1 unit of species 0 (excitable)
    s1, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and s1["cell_excite"][2, 11] == 1    # sensed 1 unit, then excited the port
    cfg, p, s = vm_world(prog, port_units=(2, 0, 0))             # 2 units: no excitation, halt
    s1, ev = exec_once(cfg, p, s)
    assert ev["vm_status"][0] == VM_STATUS["halt"] and s1["cell_excite"][2, 11] == 0


def test_call_runs_the_strip_beyond_an_unbonded_gap():
    prog = [OP["LIT"], 4, OP["CALL"], OP["LIT"], 0, OP["WR"]]    # the subroutine leaves 7; WR it to p_0
    sub = [OP["DROP"], OP["LIT"], 7]                             # drops 4, pushes 7, runs off: return
    cfg, p, s = vm_world(prog, port_units=None, extra=sub)
    s1, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and ev["vm_steps"][0] == 6        # LIT CALL (DROP LIT) LIT WR
    assert s1["cell_mark"][2, 1] == 7                            # main program wrote 7 over its own first cell
    cfg, p, s = vm_world(prog, port_units=None, extra=sub, m2_kw={"vm_call_depth": 0})
    assert exec_once(cfg, p, s)[1]["vm_status"][0] == VM_STATUS["error"]


def test_material_bootstrap_requires_vm_material_in_the_head():
    m2_kw = {"vm_bootstrap": "material"}
    cfg, p, s = vm_world([OP["HALT"]], m2_kw=m2_kw, v2={"vm_material": 2})
    assert exec_once(cfg, p, s)[1]["vm_status"][0] == VM_STATUS["error"]
    s["cell_matter"][2, 1, 2] = 1
    _, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 1 and ev["vm_status"][0] == VM_STATUS["halt"]


def test_exec_without_program_fails():
    cfg, p, s = vm_world([OP["HALT"]])
    s["cell_matter"][2, 1] = 0
    s["cell_mark"][2, 1] = 0
    _, ev = exec_once(cfg, p, s)
    assert ev["ok"][0] == 0 and ev["vm_status"][0] == VM_STATUS["error"] and ev["vm_steps"][0] == 0


def test_vm_worlds_conserve_energy_under_random_programs():
    """Generated vm worlds; agents scribble marks, bond strips and EXEC at random; invariants every tick."""
    from crucible6 import gen, schema
    from crucible6.gen.schema2 import WorldConfigV2
    cfg = WorldConfigV2(height=10, width=10, n_agents=4, deposit_fraction=0.4,
                        m2=M2Config(vm=True, n_marks=16))
    statuses = set()
    for seed in (1, 2):
        p = gen.generate(cfg, seed)
        s0 = gen.initial_state(cfg, p, seed)
        s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 3))
        r = np.random.default_rng(seed)
        s = s0
        choices = ([schema2.a_exec(cfg)] * 6 + [schema2.a_mark(cfg, v) for v in range(17)] +
                   [schema2.a_attach(cfg, k) for k in range(3)] * 2 + [schema.a_release(cfg, k) for k in range(6)] +
                   [1, 2, 3, schema2.a_activate(cfg)])
        for _ in range(300):
            a = r.choice(choices, cfg.n_agents).astype(np.int32)
            s, ev = ref.step(cfg, p, s, a)
            rep = ref.invariants(cfg, p, s0, s)
            assert rep["ok"], rep
            statuses |= {int(v) for v, act in zip(ev["vm_status"], a) if act == schema2.a_exec(cfg)}
    assert {VM_STATUS["end"], VM_STATUS["error"]} <= statuses
