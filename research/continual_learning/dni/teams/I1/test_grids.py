"""Check every bitboard primitive against a numpy reference on random grids (n = 1, 3, 5 grids)."""
import numpy as np

import grids as g


def ref_ops():
    def shu(x):
        y = np.zeros_like(x); y[:, :-1] = x[:, 1:]; return y

    def shd(x):
        y = np.zeros_like(x); y[:, 1:] = x[:, :-1]; return y

    def shl(x):
        y = np.zeros_like(x); y[:, :, :-1] = x[:, :, 1:]; return y

    def shr(x):
        y = np.zeros_like(x); y[:, :, 1:] = x[:, :, :-1]; return y

    def er(x):
        return x & shu(x) & shd(x) & shl(x) & shr(x)

    return [shu, shd, shl, shr,
            lambda x: x[:, :, ::-1], lambda x: x[:, ::-1, :], lambda x: x.transpose(0, 2, 1),
            lambda x: np.rot90(x, 1, axes=(1, 2)), lambda x: ~x,
            lambda x: x | shu(x) | shd(x) | shl(x) | shr(x), er, lambda x: x & ~er(x),
            lambda x: np.logical_or.accumulate(x, axis=1),
            lambda x: x | x[:, :, ::-1], lambda x: x | x[:, ::-1, :], lambda x: x ^ x[:, :, ::-1]]


def test_all():
    rng = np.random.default_rng(0)
    R = ref_ops()
    assert len(R) == g.NOPS
    for n in (1, 3, 5):
        C = g.Ctx(n)
        for _ in range(200):
            arr = np.stack([rng.random((8, 8)) < rng.uniform(0.1, 0.9) for _ in range(n)])
            x = g.encode(arr)
            assert np.array_equal(g.decode(x, n), arr)
            for k, (f, r) in enumerate(zip(g.OPS, R)):
                out = g.decode(f(x, C), n)
                assert np.array_equal(out, r(arr)), (g.OP_NAMES[k], n)
    print('all', g.NOPS, 'primitives match the numpy reference')


if __name__ == '__main__':
    test_all()
