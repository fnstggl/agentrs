"""Law-expression language: encoding, typed validation, stack bound, pretty-printing (contract v2.1 sections 2-3)."""
import numpy as np
import pytest

from crucible6 import law
from crucible6.config import WorldConfig
from crucible6.law import lang
from crucible6.law.lang import (ADD, AND, CONST, EQ, ITE, LT, MAX, MIN, MUL, NOP, NOT, OR, READ, SHR, SUB, node)

K = 6
HEAT = lang.field_index("heat", K)
M2 = lang.field_index("matter", K, 2)
NB = lang.field_index("bond", K, nsum=True)


def test_word_layout_and_field_layout():
    for op in range(lang.N_OPS):
        for arg in (-(2 ** 25), -7, -1, 0, 1, 31, 2 ** 25):
            w = np.int32(lang.word(op, arg))
            assert lang.split_word(w) == (op, arg)
            assert (int(w) & 31, int(w) >> 5) == (op, arg)
    assert lang.n_fields(K) == 18
    assert [lang.field_name(j, K) for j in (0, 1, 2, 3, 8, 9, 17)] == [
        "heat", "excite", "bond", "matter[0]", "matter[5]", "nsum(heat)", "nsum(matter[5])"]
    for j in range(lang.n_fields(K)):
        fam, k, nsum = lang.field_info(j, K)
        assert lang.field_index(fam, K, max(k, 0), nsum) == j


def test_encode_decode_round_trip_and_postfix_order():
    t = node(LT, 0, node(SUB, 0, node(READ, HEAT), node(CONST, -12)),
             node(ITE, 0, node(EQ, 0, node(READ, M2), node(CONST, 0)), node(READ, NB), node(SHR, 3, node(READ, HEAT))))
    bc = lang.encode(t, 12)
    assert bc.dtype == np.int32 and bc.shape == (12,)
    ops = [int(w) & 31 for w in bc]
    assert ops[:10] == [READ, CONST, SUB, READ, CONST, EQ, READ, READ, SHR, ITE] and ops[10] == LT
    assert ops[11] == NOP
    assert lang.decode(bc, K) == t
    assert law.pretty(bc, K) == ("((heat - -12) < (if (matter[2] == 0) then nsum(bond) else (heat >> 3)))")
    assert lang.size(t) == 11 and lang.depth(t) == 4


@pytest.mark.parametrize("words,why", [
    ([lang.word(READ, HEAT)], "root has type I"),
    ([lang.word(READ, HEAT), lang.word(READ, HEAT)], "2 values left"),
    ([lang.word(LT)], "underflow"),
    ([lang.word(READ, HEAT), lang.word(CONST, 3), lang.word(LT), lang.word(NOT), lang.word(CONST, 1), lang.word(AND)],
     "AND expects"),
    ([lang.word(READ, 99), lang.word(CONST, 3), lang.word(LT)], "field 99"),
    ([lang.word(READ, HEAT), lang.word(SHR, 0), lang.word(CONST, 3), lang.word(LT)], "shift 0"),
    ([lang.word(READ, HEAT), lang.word(CONST, 3), lang.word(LT, 5)], "takes no argument"),
    ([lang.word(READ, HEAT), 0, lang.word(CONST, 3), lang.word(LT)], "after NOP"),
    ([lang.word(READ, HEAT), lang.word(CONST, 3), 17 + 0], "undefined opcode"),
    ([32], "NOP with argument"),
])
def test_invalid_programs_are_rejected(words, why):
    with pytest.raises(lang.InvalidProgram, match=why):
        lang.decode(np.array(words, dtype=np.int64), K)


def test_empty_program_is_no_condition():
    assert lang.decode(np.zeros(8, np.int32), K) is None
    assert law.pretty(np.zeros(8, np.int32), K) == "true"
    f = np.zeros((lang.n_fields(K), 3, 3), np.int32)
    assert (law.eval_np(np.zeros((2, 8), np.int32), f) == 1).all()


def _max_depth(row):
    d = m = 0
    for w in row:
        op = int(w) & 31
        if op == NOP or op >= lang.N_OPS:
            continue
        d = d - int(lang.POPS[op]) + 1
        m = max(m, d)
    return m


def test_stack_bound_holds_and_is_tight():
    """No valid program of length L needs more than (2L + 1) // 3 slots (a ternary chain reaches it); generated
    programs also respect the budget's stack_max, and the machine keeps every value within M slots."""
    cfg = WorldConfig()
    for budget in (law.LawBudget(), law.LawBudget(depth_max=6, size_max=16), law.LawBudget(depth_max=8, size_max=32)):
        M = lang.machine_slots(budget.size_max, budget.stack_max)
        for seed in range(30):
            for row in law.generate(cfg, seed, 8, budget):
                assert _max_depth(row) == lang.stack_depth(row) <= min(M, lang.stack_bound(budget.size_max))
    for n_ite in range(1, 8):
        L = 3 * n_ite + 1                       # 2 n + 1 leaves then n ITE words
        words = [lang.word(READ, HEAT)] * (2 * n_ite + 1) + [lang.word(ITE)] * n_ite
        assert _max_depth(words) == lang.stack_bound(L) == 2 * n_ite + 1
        # the machine keeps every value: heat > 0 everywhere, so each ITE selects its middle operand = heat
        f = np.zeros((lang.n_fields(K), 2, 2), np.int32)
        f[HEAT] = 5
        assert (law.eval_np_machine(np.array(words, np.int32), f, stack_max=64) == 5).all()
    # the budget's stack bound is part of validity
    deep = np.array([lang.word(READ, HEAT)] * 9 + [lang.word(MIN)] * 8 + [lang.word(CONST, 3), lang.word(LT)],
                    np.int32)
    law.validate(deep, K, stack_max=64)
    with pytest.raises(lang.InvalidProgram, match="stack depth"):
        law.validate(deep, K, stack_max=8)


def test_generated_programs_valid_by_construction():
    cfg = WorldConfig()
    for budget in (law.LawBudget(), law.LawBudget(depth_max=6, size_max=16), law.LawBudget(depth_max=3, size_max=5)):
        for seed in range(40):
            bc = law.generate(cfg, seed, 8, budget)
            assert bc.dtype == np.int32 and bc.shape == (8, budget.size_max)
            law.validate(bc, K, budget.size_max, budget.depth_max, budget.stack_max)
            for row in bc:
                t = lang.decode(row, K)
                assert t is not None and lang.tree_type(t) == lang.BOOL
                for op, arg, _ in lang.iter_nodes(t):
                    if op == CONST:
                        assert abs(arg) < 2 ** budget.const_bits
                    if op == SHR:
                        assert 1 <= arg <= budget.shift_max


def test_budget_validation_and_config_hook():
    with pytest.raises(ValueError):
        law.LawBudget(depth_max=1)
    with pytest.raises(ValueError):
        law.LawBudget(family_weights=(0, 0, 0, 0))
    assert law.LawBudget().length == 8
    assert law.budget_of(WorldConfig()) == law.LawBudget()
    assert not law.conditions_enabled(WorldConfig())          # v1 world: no conditions

    class M2:
        law = law.LawBudget(depth_max=5, size_max=10)
        law_conditions = True

    class Cfg:
        m2 = M2()
        chemistry = WorldConfig().chemistry

    assert law.budget_of(Cfg()).size_max == 10 and law.conditions_enabled(Cfg())
    bc = law.generate(Cfg(), 3, 4)
    assert bc.shape == (4, 10)


def test_all_operators_are_reachable_by_the_generator():
    """Every production occurs. ITE needs size >= 8 inside a comparison (ITE(CMP(x, x), x, x) under LT/EQ), so at the
    default budget (S = 8) it is feasible but rare; the OOD budget uses it routinely."""
    cfg = WorldConfig()
    seen = {}
    for name, budget in (("default", law.LawBudget()), ("ood", law.LawBudget(depth_max=6, size_max=16))):
        seen[name] = set()
        for seed in range(60):
            for row in law.generate(cfg, seed, 8, budget):
                for op, _, _ in lang.iter_nodes(lang.decode(row, K)):
                    seen[name].add(op)
    every = {CONST, READ, ADD, SUB, MUL, MIN, MAX, SHR, LT, EQ, AND, OR, NOT, ITE}
    assert seen["default"] >= every - {ITE}
    assert seen["ood"] == every
