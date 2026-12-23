"""Logic functions as sets: reading PLA tables, inputs as atoms, and an adder whose carries are shared."""
from swm2.sl import bools as B

PLA = """# two-bit adder with a don't care
.i 3
.o 2
000 00
001 10
010 10
011 01
1-1 -1
100 10
110 01
.e
"""


def test_inputs_and_operations():
    D = B.domain(3)
    for i in range(3):
        assert D.ATOMS[f"x{i + 1}"] == sum(1 << k for k in range(8) if k >> i & 1)
    assert D.value(("xor", ("x1",), ("not", ("x2",))), D.View(), {}) == sum(1 << k for k in range(8) if (k & 1) ^ (1 - (k >> 1 & 1)))


def test_read_pla():
    n, out = B.read_pla(PLA)
    assert n == 3 and len(out) == 2
    row = lambda s: sum(int(c) << i for i, c in enumerate(s))                  # first character is x1
    assert out[0][0] == sum(1 << row(s) for s in ("001", "010", "100")) and out[0][1] == sum(1 << row(s) for s in ("101", "111"))
    assert out[1][0] == sum(1 << row(s) for s in ("011", "101", "111", "110")) and out[1][1] == 0


def test_a_lower_sum_bit_makes_the_next_one_cheaper():
    n = 6                                                                      # a = x1..x3, b = x4..x6, lowest bit first
    D = B.domain(n)
    s = [sum(1 << k for k in range(64) if ((k & 7) + (k >> 3)) >> j & 1) for j in range(4)]

    def cost(target, names):
        return D.search([D.View()], D.costs(D.INNATE, names), names, 300000, lambda e, v, ev: v[0] == target)
    assert cost(s[0], {})[1]
    carry = {"r1": ("and", ("x1",), ("x4",))}
    alone, helped = cost(s[1], {}), cost(s[1], carry)
    assert helped[1] and helped[0] < alone[0]


BLIF = """.model adder
.inputs a0 a1 b0 \\
 b1
.outputs s0 s1 c
.names a0 b0 s0
10 1
01 1
.names a0 b0 k
11 1
.names a1 b1 h
11 0
00 0
.names h k s1
10 1
01 1
.names a1 b1 k c
11- 1
1-1 1
-11 1
.end
"""


def test_read_and_simulate_gates():
    net = B.read_blif(BLIF)
    assert net[0] == ["a0", "a1", "b0", "b1"] and net[1] == ["s0", "s1", "c"]
    D = B.domain(4)
    out = B.simulate(net, [D.ATOMS[f"x{i + 1}"] for i in range(4)], D.FULL)
    for j in range(3):
        assert out[j] == sum(1 << k for k in range(16) if ((k & 3) + (k >> 2)) >> j & 1)
