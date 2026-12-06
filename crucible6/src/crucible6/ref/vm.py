"""The metered VM (INTERFACE_CONTRACTS_v2 section 7, ruling L11): abstract computation started by EXEC, reference
backend only. Reported as Track B (an engineered tool) whenever used.

A program is a strip of marked, bonded cells headed at the agent's front cell f and running away from the agent:
``p_0 = f``; ``p_j = f + j*d`` while p_j is in bounds, non-ROCK, holds matter, ``bond(p_{j-1}, p_j) >= 1`` and
``j < vm_max_len``. The port is ``q = p_L`` (absent when out of bounds). Opcode = cell_mark of the current cell.

Readings fixed here (docs/status/CD.json, contract issues V*):
  * ok = the program stopped by HALT or by running off its strip ("end") after at least one instruction; fuel,
    step limit and errors give ok = 0 (side effects so far persist).
  * Binary ops pop b then a and push ``a op b`` (SUB = a - b, LT = a < b, EQ = a == b), results clamped to
    [-32768, 32767]. JZ pops v and jumps iff v == 0. Jump targets are ``pc + offset`` (relative to the jump
    instruction), offset = ``mark(p_{pc+1}) - (n_marks >> 1)``; a non-taken JZ continues at pc + 2.
  * LIT / JZ / JMP whose operand cell is not on the strip, RD / WR / SNS / EXC / CALL needing an absent port, an
    address outside [0, L], a stack over/underflow, a CALL deeper than vm_call_depth or into a port that heads no
    strip, an EXC that cannot deliver its spark (port ROCK or agent energy < spark_energy), or an SNS index outside
    [0, K+1] are errors.
  * WR on a cell without matter is a no-op (marks need matter). Fuel and EXC sparks are charged as ACTIVATE /
    metering in the contract: instruction cost -> heat at f; spark -> heat at the port, stimulus at the port.
  * vm_bootstrap "material": only the main program's head cell must contain vm_material.
"""
from __future__ import annotations

from ..gen.schema2 import VM_STATUS
from ..schema import DIRS, TERRAIN_ROCK

OPS = ("NOP", "HALT", "LIT", "DUP", "DROP", "SWAP", "CALL", "ADD", "SUB", "LT", "EQ", "JZ", "JMP", "RD", "WR",
       "SNS", "EXC")
CLAMP_LO, CLAMP_HI = -32768, 32767


class _Stop(Exception):
    def __init__(self, status: str):
        self.status = status


def _clamp(v: int) -> int:
    return max(CLAMP_LO, min(CLAMP_HI, int(v)))


def strip(w, head: tuple, d: int, max_len: int, material: int = -1):
    """(cells, port) of the strip headed at ``head`` running in direction d; cells empty if head is invalid."""
    dy, dx = DIRS[d]
    y, x = head
    if not w.in_bounds(y, x) or w.terrain[y, x] == TERRAIN_ROCK or not w.holds(y, x):
        return [], None
    if material >= 0 and w.matter[y, x, material] < 1:
        return [], None
    cells = [head]
    while len(cells) < max_len:
        py, px = cells[-1]
        ny, nx = py + dy, px + dx
        if not w.in_bounds(ny, nx) or w.terrain[ny, nx] == TERRAIN_ROCK or not w.holds(ny, nx):
            break
        if w.bond_get((py, px), (ny, nx)) < 1:
            break
        cells.append((ny, nx))
    ly, lx = cells[-1]
    port = (ly + dy, lx + dx)
    return cells, (port if w.in_bounds(*port) else None)


def execute(w, params: dict, i: int) -> int:
    """EXEC for agent i (cost already charged). Sets w.vm_steps[i], w.vm_status[i]; returns ok."""
    m2 = w.m2
    d = int(w.dir[i])
    head = (int(w.pos[i, 0]) + DIRS[d][0], int(w.pos[i, 1]) + DIRS[d][1])
    material = int(params["vm_material"]) if m2.vm_bootstrap == "material" else -1
    cells, port = strip(w, head, d, m2.vm_max_len, material)
    if not cells:
        w.vm_status[i] = VM_STATUS["error"]
        return 0
    stack: list[int] = []
    steps = [0]

    def push(v):
        if len(stack) >= m2.vm_stack:
            raise _Stop("error")
        stack.append(_clamp(v))

    def pop():
        if not stack:
            raise _Stop("error")
        return stack.pop()

    def cell_at(prog, prt, idx):
        """Address idx of a program: 0..L-1 strip cells, L the port."""
        if 0 <= idx < len(prog):
            return prog[idx]
        if idx == len(prog) and prt is not None:
            return prt
        raise _Stop("error")

    def run(prog, prt, depth):
        pc = 0
        while True:
            if pc < 0 or pc >= len(prog):
                if pc == len(prog):
                    return                                  # ran off the strip: end / return from CALL
                raise _Stop("error")
            if steps[0] >= m2.vm_max_steps:
                raise _Stop("limit")
            if w.energy[i] < m2.vm_instr_cost:
                raise _Stop("fuel")
            w.energy[i] -= m2.vm_instr_cost                 # metering: work dissipated at the head cell
            w.heat[head] += m2.vm_instr_cost
            steps[0] += 1
            op_id = int(w.mark[prog[pc]])
            op = OPS[op_id] if 0 <= op_id < len(OPS) else "NOP"
            if op == "NOP":
                pc += 1
            elif op == "HALT":
                raise _Stop("halt")
            elif op == "LIT":
                if pc + 1 >= len(prog):
                    raise _Stop("error")
                push(int(w.mark[prog[pc + 1]]))
                pc += 2
            elif op == "DUP":
                v = pop()
                push(v)
                push(v)
                pc += 1
            elif op == "DROP":
                pop()
                pc += 1
            elif op == "SWAP":
                b, a = pop(), pop()
                push(b)
                push(a)
                pc += 1
            elif op == "CALL":
                if prt is None or depth + 1 > m2.vm_call_depth:
                    raise _Stop("error")
                sub, sub_port = strip(w, prt, d, m2.vm_max_len)
                if not sub:
                    raise _Stop("error")
                run(sub, sub_port, depth + 1)
                pc += 1
            elif op in ("ADD", "SUB", "LT", "EQ"):
                b, a = pop(), pop()
                push({"ADD": a + b, "SUB": a - b, "LT": int(a < b), "EQ": int(a == b)}[op])
                pc += 1
            elif op in ("JZ", "JMP"):
                if pc + 1 >= len(prog):
                    raise _Stop("error")
                offset = int(w.mark[prog[pc + 1]]) - (m2.n_marks >> 1)
                take = True if op == "JMP" else pop() == 0
                if take:
                    target = pc + offset
                    if not 0 <= target < len(prog):
                        raise _Stop("error")
                    pc = target
                else:
                    pc += 2
            elif op == "RD":
                push(int(w.mark[cell_at(prog, prt, pop())]))
                pc += 1
            elif op == "WR":
                idx, v = pop(), pop()
                c = cell_at(prog, prt, idx)
                if w.holds(*c):
                    w.mark[c] = max(0, min(m2.n_marks, v))
                pc += 1
            elif op == "SNS":
                k = pop()
                if prt is None:
                    raise _Stop("error")
                K = w.matter.shape[2]
                if 0 <= k < K:
                    push(min(int(w.matter[prt][k]), 255))
                elif k == K:
                    push(min(int(w.heat[prt]), 255))
                elif k == K + 1:
                    push(int(w.excite[prt]))
                else:
                    raise _Stop("error")
                pc += 1
            elif op == "EXC":
                if prt is None or w.terrain[prt] == TERRAIN_ROCK or w.energy[i] < m2.spark_energy:
                    raise _Stop("error")
                w.energy[i] -= m2.spark_energy
                w.heat[prt] += m2.spark_energy
                w.stim[prt] += m2.act_stim
                pc += 1

    try:
        run(cells, port, 0)
        status = "end"
    except _Stop as stop:
        status = stop.status
    w.vm_steps[i] = steps[0]
    w.vm_status[i] = VM_STATUS[status]
    return int(status in ("halt", "end") and steps[0] >= 1)
