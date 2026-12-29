import numpy as np

from peak3d.warp import TableWarp, coarse_shift

T = 5.0
DT = 0.005
GRID = np.arange(0, T + DT / 2, DT)


def true_warp(t):
    return t + 0.2 * np.sin(2 * np.pi * t / T) + 0.01 * t


def test_table_warp_forward_inverse_and_extrapolation():
    g = GRID
    w = TableWarp(g, true_warp(g))
    t = np.linspace(-1, T + 1, 1000)
    assert np.allclose(w.inverse(w.forward(t)), t, atol=1e-9)
    assert np.allclose(w.forward(np.array([-0.5])), -0.5 + w.shift_lo)
    assert np.allclose(w.forward(np.array([T + 0.5])), T + 0.5 + w.shift_hi)
    assert TableWarp.identity(g).is_identity
    gs = TableWarp.global_shift(g, 0.1)
    assert np.allclose(gs.shift(t), 0.1)


def test_isolation_matches_the_pairwise_definition():
    from peak3d.anchors import _isolated
    rng = np.random.default_rng(1)
    mz = rng.uniform(100, 110, 3000)
    rt = rng.uniform(0, 10, 3000)
    cand = rng.choice(3000, 500, replace=False)
    got = _isolated(mz, rt, cand, 10.0, 0.2)
    for k, i in enumerate(cand):
        n = np.sum((np.abs(mz - mz[i]) <= mz[i] * 10e-6) & (np.abs(rt - rt[i]) <= 0.2))
        assert got[k] == (n <= 1)


def test_coarse_shift_finds_the_common_shift():
    rng = np.random.default_rng(2)
    mz, rt = rng.uniform(100, 900, 200), rng.uniform(0.5, 4.5, 200)
    delta, support, _ = coarse_shift(mz, rt, mz, rt + 0.12, 5.0, 0.5, 2 * DT)
    assert abs(delta - 0.12) < DT and support >= 100
