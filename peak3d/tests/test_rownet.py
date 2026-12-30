"""rownet: the traces it is shown, the network's arithmetic"""
import numpy as np
import pytest

from peak3d import rownet
from peak3d.io import from_scans

W = 0.05                 # min, peak width
RT = np.arange(0, 4, 0.006)


def run(rng, peak=0.0, at=2.0, mz=300.0, grass=100.0, width=W):
    """one ion: grass at every scan, with a Gaussian peak on it"""
    y = grass * rng.uniform(0.2, 1.8, len(RT)) + peak * np.exp(-4 * np.log(2) * ((RT - at) / width) ** 2) + 1.0
    return from_scans("f", RT, [np.array([mz])] * len(RT), [np.array([v]) for v in y])


def rows(files, picked, at=2.0, height=3e3):
    r = rownet.Rows(1)
    for c, p in zip(files, picked):
        r.add(rownet.look(c, RT, [300.0], [at], 5.0, W, [height]), [p], rownet.course(c, RT, [300.0], [at], [height], 5.0, W))
    return r


def prob(r, n, ripple, far, loud=0.05, near=0.0, before=0.0, after=0.0):
    w = rownet.load()
    return float(rownet.real(rownet.network(r, w), [ripple], [far], [0.8], [n], [[loud, near, before, after]], w)[0])


def test_traces_are_centred_and_relative():
    rng = np.random.default_rng(0)
    r = rows([run(rng, 1e5, at=2.03)], [True], height=1e5)
    k = int(r.rise[0].argmax())
    assert k < rownet.PICKED and r.rise[0, k] > 0.9
    assert r.shown()[0, k].argmax() == rownet.MID and r.shown()[0, k].max() == 1.0


def test_snapshot_is_the_files_without_a_pick_on_the_scale_of_the_pick():
    rng = np.random.default_rng(5)
    quiet = rows([run(rng, 1e5)] + [run(rng, grass=100)] * 9, [True] + [False] * 9, height=1e5).snapshot()[0]
    loud = rows([run(rng, 1e5)] + [run(rng, grass=5e4)] * 9, [True] + [False] * 9, height=1e5).snapshot()[0]
    assert quiet[0].max() < 0.01 and quiet[2].max() == 0
    assert loud[0].mean() == pytest.approx(0.5, abs=0.05) and loud[2].mean() > 0.8
    # not moved: a peak half a width late in the others stays where it is
    late = rows([run(rng, 1e5)] + [run(rng, 1e5, at=2.0 + 0.8 * W)] * 3, [True] + [False] * 3, height=1e5).snapshot()[0]
    assert late[0].argmax() == rownet.MID + 4


def test_files_shown_are_the_tallest_and_picked_ones_stay_apart():
    rng = np.random.default_rng(1)
    heights = np.linspace(1e4, 3e5, 30)
    pick = np.arange(30) % 3 == 0
    r = rows([run(rng, h) for h in heights], pick, height=1e5)
    got = np.sort(r.rise[0, :rownet.PICKED])
    assert np.allclose(got, np.sort(heights[pick])[-rownet.PICKED:] / 1e5, rtol=0.05)
    got = np.sort(r.rise[0, rownet.PICKED:])
    assert np.allclose(got, np.sort(heights[~pick])[-rownet.OTHERS:] / 1e5, rtol=0.05)
    assert r.count[0] == 20


def test_network_same_as_plain_numpy():
    rng = np.random.default_rng(2)
    r = rows([run(rng, h) for h in (2e3, 1e3, 0, 500, 0)], [True, True, False, False, False])
    w = rownet.load()

    def conv(x, k, b):
        h = k.shape[2] // 2
        p = np.pad(x, ((0, 0), (h, h)))
        v = np.lib.stride_tricks.sliding_window_view(p, k.shape[2], axis=1)
        return np.maximum(np.einsum("cmk,ock->om", v, k) + b[:, None], 0)

    def halve(x):
        m = x.shape[1] // 2
        return x[:, :2 * m].reshape(len(x), m, 2).max(axis=2)
    def pool(y):
        return np.r_[y.mean(axis=1), y.max(axis=1), y[:, 17:23].mean(axis=1)]
    want = []
    for i in range(int(w["n_nets"])):
        c = lambda x, a, b: conv(x, w[f"{a}_{i}"], w[f"{b}_{i}"])
        x = rownet._channels(r.shown()[0], r.rise[0] > 0)[r.rise[0] > 0]
        y = [halve(c(t, "w1", "b1")) for t in x]
        z = [pool(c(halve(c(t, "w2", "b2")), "w3", "b3")) for t in y]
        over = np.concatenate([np.mean(y, axis=0), np.max(y, axis=0), np.sqrt(np.var(y, axis=0) + 1e-6)])
        snap = halve(c(halve(c(r.snapshot()[0], "s1", "t1")), "s2", "t2"))
        z = np.r_[np.mean(z, axis=0), np.max(z, axis=0), pool(c(halve(c(over, "m2", "n2")), "m3", "n3")),
                  pool(c(snap, "s3", "t3"))]
        want.append(np.maximum(w[f"h_{i}"] @ z + w[f"hb_{i}"], 0) @ w[f"o_{i}"] + w[f"ob_{i}"])
    assert rownet.network(r, w)[0] == pytest.approx(np.mean(want), abs=1e-3)


def test_peak_against_grass():
    rng = np.random.default_rng(3)
    peak = rows([run(rng, 3e3 if k < 3 else 0) for k in range(20)], np.arange(20) < 3)
    grass = rows([run(rng) for k in range(20)], np.arange(20) < 1)
    a, b = prob(peak, 3, 60.0, 0.03), prob(grass, 1, 2.0, 0.6)
    assert a > 0.8 and b < 0.2


def test_a_good_peak_as_tall_as_the_background_of_the_other_files():
    """the same pick, once with the ion silent in the other files, once drowned in noise as tall as the pick"""
    rng = np.random.default_rng(6)
    pick = run(rng, 3e3, grass=20)
    silent = rows([pick] + [run(rng, grass=20) for _ in range(29)], np.arange(30) < 1)
    drowned = rows([pick] + [run(rng, grass=2e3) for _ in range(29)], np.arange(30) < 1)
    a, b = prob(silent, 1, 100.0, 0.01), prob(drowned, 1, 100.0, 0.01)
    assert a > b + 0.2


def test_what_the_ion_does_over_the_run():
    """course() against counting slot by slot, with rows out of m/z order, ions closer than the tolerance, one absent
    and one row at the end of the run"""
    rng = np.random.default_rng(7)
    mz = np.array([500.0, 100.0, 300.0, 300.0006, 700.0, 100.0])
    at = np.array([1.0, 2.0, 2.5, 3.0, 2.0, RT[-1]])
    height = np.full(6, 100.0)
    scans, inten = [], []
    for t in RT:
        x = np.sort(np.array([m * (1 + rng.uniform(-6e-6, 6e-6)) for m, q in zip(mz[:4], (0.02, 0.5, 0.9, 0.05))
                              if rng.random() < q and not (m == 300.0 and t > 2.5)]))
        scans.append(x)
        inten.append(rng.uniform(5, 25, len(x)))
    c = from_scans("f", RT, scans, inten)
    got = rownet.course(c, RT, mz, at, height, 5.0, W)
    for g, m, r in zip(got, mz, at):
        slot = np.floor((RT - r) / (2 * W) + 0.5).astype(int)
        best = {d: 0.0 for d in slot}
        for d, x, y in zip(slot, scans, inten):
            best[d] = max([best[d], *y[np.abs(x / m - 1) <= 5e-6]])
        share = lambda f, a, b: np.mean([f(v) for d, v in best.items() if a <= abs(d) <= b] or [0])
        side = [np.mean([v > 0 for d, v in best.items() if 2 <= s * d <= rownet.SIDE] or [np.nan]) for s in (-1, 1)]
        side = [b if np.isnan(a) else a for a, b in (side, side[::-1])]
        want = [share(lambda v: v > 0, 0, 999), share(lambda v: v > 20, 2, rownet.NEAR), *side]
        assert g == pytest.approx(want, abs=1e-6)
    assert got[4].max() == 0 and got[2, 2] > 0.9 and got[2, 3] < 0.8 and got[5, 2] == got[5, 3] > 0.9
    assert rownet.course(c, RT, [], [], [], 5.0, W).shape == (0, 4)
    r = rownet.Rows(1)
    for there in (0.2, 0.6):
        r.add(np.zeros((1, rownet.L), np.float16), [False], np.full((1, 4), there, np.float32))
    assert r.course()[0] == pytest.approx(np.full(4, 0.4))


def test_an_ion_that_is_always_there_needs_a_better_peak():
    rng = np.random.default_rng(8)
    r = rows([run(rng, 3e3 if k < 3 else 0) for k in range(20)], np.arange(20) < 3)
    assert prob(r, 3, 60.0, 0.03, loud=0.9) < prob(r, 3, 60.0, 0.03, loud=0.01)


def test_nothing_shown_is_no_error():
    w = rownet.load()
    assert np.isfinite(rownet.network(rownet.Rows(2), w)).all()
    assert len(rownet.network(rownet.Rows(0), w)) == 0


def test_a_background_that_is_switched_off_leaves_a_spike_not_a_peak():
    rng = np.random.default_rng(9)
    r = rows([run(rng, 3e3 if k < 3 else 0) for k in range(20)], np.arange(20) < 3)
    steady, off = (prob(r, 3, 60.0, 0.03, loud=0.5, before=0.9, after=a) for a in (0.9, 0.1))
    assert off < steady
    assert prob(r, 3, 60.0, 0.03, loud=0.5, near=0.9) < prob(r, 3, 60.0, 0.03, loud=0.5)
