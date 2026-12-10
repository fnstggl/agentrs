"""8x8 binary-grid primitives as bitboards packed into one Python int.

A state holding n grids is an int of 64*n bits: grid b occupies bits [64b, 64b+64), pixel (r, c) is bit 8r+c of
its block. All primitives act block-wise (no bit ever crosses a block boundary) so one int op transforms all n
grids at once. `test_grids.py` checks every primitive against a numpy reference implementation.
"""
import numpy as np

G = 8
MAXB = 64  # masks are replicated over up to 64 grids


def _rep(m64):
    v = 0
    for b in range(MAXB):
        v |= m64 << (64 * b)
    return v


ROW0 = _rep(0xFF)
ROW7 = _rep(0xFF << 56)
COL0 = _rep(0x0101010101010101)
COL7 = _rep(0x8080808080808080)
NOT_ROW0 = _rep(0xFFFFFFFFFFFFFFFF ^ 0xFF)
NOT_ROW7 = _rep(0xFFFFFFFFFFFFFFFF ^ (0xFF << 56))
NOT_COL0 = _rep(0xFFFFFFFFFFFFFFFF ^ 0x0101010101010101)
NOT_COL7 = _rep(0xFFFFFFFFFFFFFFFF ^ 0x8080808080808080)
NOT_ROW01 = _rep(0xFFFFFFFFFFFFFFFF ^ 0xFFFF)
NOT_ROW0123 = _rep(0xFFFFFFFFFFFFFFFF ^ 0xFFFFFFFF)
K1 = _rep(0x5500550055005500)
K2 = _rep(0x3333000033330000)
K4 = _rep(0x0F0F0F0F00000000)
REV = bytes(int('{:08b}'.format(i)[::-1], 2) for i in range(256))


class Ctx:
    """Per-arity context: number of grids n, full mask, byte length."""

    def __init__(self, n):
        self.n = n
        self.full = (1 << (64 * n)) - 1
        self.nb = 8 * n


def sh_u(x, C):  # row r <- row r+1
    return (x >> 8) & NOT_ROW7 & C.full


def sh_d(x, C):  # row r <- row r-1
    return (x << 8) & NOT_ROW0 & C.full


def sh_l(x, C):  # col c <- col c+1
    return (x >> 1) & NOT_COL7 & C.full


def sh_r(x, C):  # col c <- col c-1
    return (x << 1) & NOT_COL0 & C.full


def flip_h(x, C):  # col c <- col 7-c
    return int.from_bytes(x.to_bytes(C.nb, 'little').translate(REV), 'little')


def flip_v(x, C):  # row r <- row 7-r
    b = x.to_bytes(C.nb, 'big')  # big-endian: block order reversed, bytes within block reversed
    # restore block order: reverse the sequence of 8-byte chunks
    chunks = [b[i:i + 8] for i in range(0, C.nb, 8)]
    return int.from_bytes(b''.join(reversed(chunks)), 'little')


def transp(x, C):  # (r, c) <- (c, r)
    t = K4 & (x ^ (x << 28))
    x ^= t ^ (t >> 28)
    t = K2 & (x ^ (x << 14))
    x ^= t ^ (t >> 14)
    t = K1 & (x ^ (x << 7))
    x ^= t ^ (t >> 7)
    return x & C.full


def rot90(x, C):  # numpy rot90 (counter-clockwise): out[i,j] = x[j, 7-i]
    return flip_v(transp(x, C), C)


def invert(x, C):
    return x ^ C.full


def dilate(x, C):
    return x | sh_u(x, C) | sh_d(x, C) | sh_l(x, C) | sh_r(x, C)


def erode(x, C):
    return x & sh_u(x, C) & sh_d(x, C) & sh_l(x, C) & sh_r(x, C)


def outline(x, C):
    return x & ~erode(x, C)


def grav(x, C):  # out[r,c] = OR_{r' <= r} x[r', c]   (paint downward)
    x |= (x << 8) & NOT_ROW0
    x |= (x << 16) & NOT_ROW01
    x |= (x << 32) & NOT_ROW0123
    return x & C.full


def sym_h(x, C):
    return x | flip_h(x, C)


def sym_v(x, C):
    return x | flip_v(x, C)


def xor_h(x, C):
    return x ^ flip_h(x, C)


OPS = [sh_u, sh_d, sh_l, sh_r, flip_h, flip_v, transp, rot90, invert, dilate, erode, outline, grav, sym_h, sym_v,
       xor_h]
OP_NAMES = [f.__name__ for f in OPS]
NOPS = len(OPS)


def run(seq, x, C):
    for o in seq:
        x = OPS[o](x, C)
    return x


# ---------------------------------------------------------------- encoding helpers
def encode(grids):
    """list of (8,8) bool arrays -> int"""
    bs = b''.join(np.packbits(np.asarray(g, dtype=bool).reshape(-1), bitorder='little').tobytes() for g in grids)
    return int.from_bytes(bs, 'little')


def decode(x, n):
    b = np.frombuffer(x.to_bytes(8 * n, 'little'), dtype=np.uint8)
    return np.unpackbits(b, bitorder='little').reshape(n, G, G).astype(bool)


def rand_grid(rng):
    g = np.zeros((G, G), dtype=bool)
    for _ in range(rng.integers(2, 5)):
        h, w = rng.integers(1, 5, size=2)
        r, c = rng.integers(0, G - h + 1), rng.integers(0, G - w + 1)
        g[r:r + h, c:c + w] = True
    for _ in range(rng.integers(0, 4)):
        g[rng.integers(0, G), rng.integers(0, G)] = True
    return g
