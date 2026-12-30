"""The single steps of the repair."""

import numpy as np
import pytest
import torch

from sorting_repair import cluster as Cl
from sorting_repair import detect, metal, preprocess, pursuit
from sorting_repair import motion as Mo
from sorting_repair import outcome as C
from sorting_repair import templates as Tp
from sorting_repair.match import Matcher, Spilled, _pursue
from sorting_repair.preprocess import Recording, artifacts
from sorting_repair.repairer import _pair_job

FS = 30000


def test_valley_separates_two_units_but_not_one():
    rng = np.random.default_rng(0)
    for n in (100, 1000, 10000):
        assert Cl.valley(rng.standard_normal(n))[0] < 0.1
        assert Cl.valley(np.r_[rng.standard_normal(n), rng.standard_normal(n) + 6])[0] > 0.6


def test_refractory_ratio():
    rng = np.random.default_rng(0)
    t = np.cumsum(90 + rng.exponential(1500, 40000)).astype("i8")
    a, b = t[::2], t[1::2]
    assert Cl.refractory(a, b, 30000)[0] < 0.1
    c = np.sort(rng.integers(0, t[-1], 20000))
    q, x = Cl.refractory(a, c, 30000)
    assert 0.8 < q < 1.2 and x > 50


def test_split_unit_only_when_structure_exceeds_noise():
    rng = np.random.default_rng(0)
    E = rng.standard_normal((4000, 64))
    assert Cl.split_unit(E, None, np.random.default_rng(0)) is None
    E[:1000, 3] += 7
    lab = Cl.split_unit(E, None, np.random.default_rng(0))
    assert lab is not None and (np.bincount(lab) >= 900).sum() == 2


def test_template_fit_recovers_translating_field():
    g = np1_geometry(48)
    ch = Tp.neighbors(g, 24)[[20]]
    bins = np.arange(-20, 21, 2.0)
    grid = np.arange(-20, 21, 1.0)
    f = lambda d: 8 * np.exp(-((g[ch[0], 0] - 35) ** 2 + (g[ch[0], 1] + d - g[20, 1]) ** 2) / (2 * 25**2))
    rng = np.random.default_rng(0)
    d = rng.uniform(-12, 12, 3000)
    F = np.stack([f(x) for x in d])[:, :, None] + rng.standard_normal((3000, 24, 1))
    db = np.round((d + 20) / 2).astype(int)
    S, N = Tp.bin_stats(F.astype("f4"), np.zeros(3000, int), db, 1, len(bins))
    T = Tp.fit(S, N, ch, g, bins, grid)[0]
    k = np.abs(grid) <= 12
    assert np.sqrt(np.mean((T[k, :, 0] - np.stack([f(x) for x in grid[k]])) ** 2)) < 0.25


def test_motion_interpolates_in_depth():
    m = Mo.Motion(np.array([[0, 10], [5, 15]]), [100, 200], 1000)
    assert np.allclose(m.at([0, 1500], [150, 200]), [5, 15])
    assert np.allclose(m.at([10**6], [0]), [5])


def np1_geometry(n):
    """Channel positions of a Neuropixels 1.0 probe."""
    i = np.arange(n)
    return np.stack([np.array([43.0, 11.0, 59.0, 27.0])[i % 4], (i // 2) * 20.0], 1)


def _pursue_pair(gap):
    nt, T = 21, 2048
    w = np.hanning(nt)
    s = np.stack([3 * w, 9 * w * np.linspace(-1, 1, nt)]).astype("f4")
    N = (s**2).sum(1)[None]
    assert N.min() > 20  # both well above threshold
    true = [(500, 0), (500 + gap, 1), (1200, 0)]
    x = np.zeros(T, "f4")
    for t, k in true:
        x[t : t + nt] += s[k]
    B = np.stack([np.correlate(x, u, "valid") for u in s]).astype("f4")
    G = np.stack([np.correlate(s[k], s[j], "full") for k in range(2) for j in range(2)]).astype(
        "f4"
    )  # correlation of j with a spike of k, by lag
    st, cl, am, _ = _pursue(
        B,
        N,
        100.0,
        np.full((2, 58), 6.0, "f4"),
        np.array([0, 2, 4]),
        np.array([0, 1, 0, 1], "i4"),
        G[None],
        np.zeros(58, int),
        np.zeros((1, 2, 1, 1), "f4"),
        np.zeros((2, 1), int),
        np.zeros((2, 1), "i4"),
        np.zeros((1, 1, 2 * nt - 1), "f4"),
        nt,
        64,
        64 + 32 * 58,
        5,
        100,
    )
    return sorted(zip(st.tolist(), cl.tolist())), true, am


def test_pursuit_resolves_overlaps():
    for gap in (10, 14, 18):
        got, true, am = _pursue_pair(gap)
        assert got == true and np.allclose(am, 1, atol=0.1)


def test_pursuit_near_coincident_overlap():
    got, true, am = _pursue_pair(7)
    assert got == true and np.allclose(am, 1, atol=0.1)


def test_matching_is_stable_when_units_span_the_probe():
    """Units wider than the probe interact with every other unit; residual energy must fall and amplitudes stay near 1."""
    rng = np.random.default_rng(0)
    g = np1_geometry(64) * [1, 2]
    n = 65536 * 2
    x = rng.normal(0, 20, (n, 64)).astype("i2")
    rec = Recording(x, g, device=torch.device("cpu"))
    P = 4
    q, _ = np.linalg.qr(rng.normal(size=(61, P)) * np.hanning(61)[:, None])
    W = q.T.astype("f4")
    K = 30
    ch = Tp.neighbors(g)
    pk = rng.choice(64, K)
    c = g[pk, 1]
    TT = np.zeros((K, 1, 32, P), "f4")
    for k in range(K):
        TT[k, 0] = 25 * np.exp(-np.abs(g[ch[pk[k]], 1] - c[k]) / 150)[:, None] * rng.normal(size=P)
    grid = np.array([0.0, 1.0])
    m = Matcher(rec, W, np.repeat(TT, 2, 1), ch[pk], grid, lambda i, z, f: np.zeros(len(z)), c)
    X = rec.chunk
    t = np.sort(rng.choice(np.arange(3000, 60000, 25), 1500, False))
    u = rng.integers(0, K, len(t))
    V = np.einsum("klp,pt->ktl", TT[:, 0], W)

    def chunk(i, raw=None):
        y = X(i, raw).numpy().copy()
        for a, k in zip(t, u):
            y[a : a + 61, ch[pk[k]]] += V[k]
        return torch.from_numpy(y)

    rec.chunk = chunk
    r = m.run([0])
    assert np.isfinite(r["am"]).all() and r["am"].max() < 2 and len(r["st"]) < 1.2 * len(t)


def test_spilled_features(tmp_path):
    x = np.random.default_rng(0).normal(size=(50, 4, 3)).astype("f2")
    x.tofile(tmp_path / "f")
    s = Spilled(str(tmp_path / "f"), x.shape, "f2")
    j = np.array([7, 3, 40])
    k = np.arange(50) % 3 != 0
    assert np.array_equal(s[j], x[j]) and s.shape == x.shape
    i = np.array([9, 0, 30])
    assert np.array_equal(s.view(i)[np.arange(3)], x[i])
    v = s[k]
    y = x[k]
    assert len(v) == k.sum() and np.array_equal(v[np.array([5, 1])], y[[5, 1]])
    import pickle

    old = pickle.dumps(s)
    open(tmp_path / "f", "ab").write(b"abc")  # a saved state, then an interrupted append
    v[np.array([2, 9])] = 1.0
    assert np.array_equal(pickle.loads(old)[np.arange(50)], x)
    y[[2, 9]] = 1.0
    assert np.array_equal(v[np.arange(len(v))], y)


def test_spikes_are_not_artifacts():
    """A unit of 50 noise s.d. that fires every 3 ms, and an artifact some time later."""
    x = np.random.default_rng(0).standard_normal((30000, 8)).astype("f4")
    t = np.arange(-20, 41) / 30.0
    w = 50 * (-np.exp(-((t / 0.2) ** 2)) + 0.5 * np.exp(-(((t - 0.5) / 0.3) ** 2)))
    for s in range(1000, 12000, 90):
        x[s - 20 : s + 41, 3] += w
    near = np.ones((8, 8), bool)
    assert artifacts(torch.from_numpy(x), near, FS) is None
    x[15000:15600] += 300
    m = artifacts(torch.from_numpy(x), near, FS).numpy()
    assert m[15000:15600].all() and m.mean() < 0.05


def test_values_stay_finite():
    assert np.isfinite(detect.half(np.array([1e9, -1e9, 3.0], "f4"))).all()


@pytest.mark.parametrize("rare", [1, 3])
def test_rare_contaminated_spikes_do_not_distort_a_template(rare):
    i = np.arange(16)
    geom = np.stack([(i % 2) * 32.0, (i // 2) * 20.0], 1).astype("f4")
    bins, grid = np.arange(-40, 41, 2.0), np.arange(-40, 40.5, 1.0)
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (16, 8)) * 30 / np.sqrt(128)
    S, N = np.zeros((1, len(bins), 16, 8), "f4"), np.zeros((1, len(bins)), "f4")
    N[0, 20], S[0, 20] = 400, 400 * w
    N[0, 30], S[0, 30] = rare, rare * rng.normal(0, 100, (16, 8))
    T = Tp.fit(S, N, np.arange(16)[None], geom, bins, grid)
    assert np.sqrt((T**2).sum((2, 3))).max() < 4.5 * np.linalg.norm(w)


@pytest.mark.parametrize("channels", [4, 6, 8, 16])
def test_equal_units_are_candidates_for_merging(channels):
    P, G = 4, 5
    rng = np.random.default_rng(0)
    T = np.repeat(rng.normal(0, 3, (1, 1, channels, P)), G, 1).astype("f4")
    TG = np.concatenate([T, T * 0.98])
    nrg = np.sqrt((TG**2).sum((2, 3)))
    res = _pair_job(
        0,
        TG,
        np.tile(np.arange(channels), (2, 1)),
        np.zeros(2),
        nrg,
        np.full((2, G), 1 / G),
        np.array([100, 100]),
        np.eye(P, dtype="f4")[None],
        8.0,
        channels,
    )
    pairs = [(k, j, bool(close)) for _, k, j, _, _, close, _ in res]
    assert pairs == [(0, 1, True)]


def test_lost_units():
    """A neuron without a new unit is put back. Noise, repeats of a larger spike, short trains and neurons that are still there are not."""
    rng = np.random.default_rng(0)
    n = 600 * FS
    neuron = lambda: (lambda t: t[t < n])(np.cumsum(((0.003 + rng.exponential(0.1, 7000)) * FS).astype(int)))
    noise = np.sort(rng.integers(0, n, 6000))
    a, b, c = neuron(), neuron(), neuron()
    short = neuron()[:200]

    def join(*x):
        st = np.concatenate(x)
        cl = np.repeat(np.arange(len(x)), [len(y) for y in x])
        o = np.argsort(st, kind="stable")
        return st[o], cl[o]

    st0, cl0 = join(a, b, noise, c + 20, short)
    st1, cl1 = join(a, c)  # c + 20: 0.7 ms after each spike of c
    assert C.lost(st0, cl0, st1, cl1, 5, 2, FS).tolist() == [1]
    assert C.lost(st0, cl0, st1[:0], cl1[:0], 5, 0, FS).tolist() == [0, 1, 3]
    fate, _ = C.compare(st0, cl0, st1, cl1, 5, 2, 12)
    assert [f[0] for f in fate] == ["kept", "left out", "left out", "left out", "left out"]


def test_repeats():
    assert C.repeats(
        np.array([10, 20, 21, 50, 12]), np.array([0, 0, 0, 0, 1]), np.array([1.0, 3, 2, 1, 1]), 15
    ).tolist() == [True, False, True, False, False]


@pytest.fixture(scope="module")
def small():
    """A matcher for 6 units on 32 channels, a recording that contains their spikes, and the spikes."""
    rng = np.random.default_rng(0)
    g = np1_geometry(32)
    n = 120000
    W = np.linalg.qr(rng.normal(size=(61, 8)) * np.hanning(61)[:, None])[0].T.astype("f4")
    ch = Tp.neighbors(g)
    pk = np.arange(2, 32, 5)
    K = len(pk)
    near = np.exp(-np.linalg.norm(g[ch[pk]] - g[pk][:, None], axis=2) / 25)
    TT = (12 * near[:, None, :, None] * rng.normal(size=(K, 1, 1, 8))).astype("f4")
    st = np.sort(rng.choice(np.arange(500, n - 500, 40), 2000, False))
    cl = rng.integers(0, K, len(st)).astype("i4")
    x = np.zeros((n, 32), "f4")
    V = np.einsum("klp,pt->ktl", TT[:, 0], W)
    for a, k in zip(st, cl):
        x[a - detect.PRE : a - detect.PRE + 61, ch[pk[k]]] += V[k]
    x += rng.standard_normal(x.shape)

    def matcher(device, gpu=True):
        rec = Recording(rng.standard_normal((n, 32)).astype("f4"), g, device=torch.device(device))
        data = np.pad(x, ((rec.PAD, rec.NFFT), (0, 0)))
        rec.chunk = lambda i, raw=None: torch.from_numpy(data[i * rec.STEP : i * rec.STEP + rec.NFFT]).to(device)
        still = lambda i, z, f: np.zeros(len(z))
        return Matcher(rec, W, np.repeat(TT, 2, 1), ch[pk], np.array([0.0, 1.0]), still, g[pk, 1], gpu=gpu)

    return matcher, st, cl


def pairs(r):
    return set(zip(r["st"].tolist(), r["cl"].tolist()))


def test_matching_finds_spikes_and_measures_given_ones_alike(small):
    matcher, st, cl = small
    m = matcher("cpu")
    r = m.run(features=True)
    true = set(zip(st.tolist(), cl.tolist()))
    assert len(pairs(r) & true) > 0.99 * len(true) and len(r["st"]) < 1.01 * len(true)
    o = np.lexsort((r["cl"], r["st"]))
    g = m.run(features=True, given=(r["st"][o], r["cl"][o]))
    assert np.array_equal(g["st"], r["st"][o]) and np.array_equal(g["cl"], r["cl"][o])
    assert np.allclose(g["am"], r["am"][o], atol=0.02) and np.abs(g["F"] - r["F"][o]).max() < 0.5


GPU = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None


@pytest.mark.parametrize(
    "device, own",
    [
        ("cpu", pursuit.Pursuit),
        pytest.param("cuda", pursuit.Pursuit, marks=pytest.mark.skipif(GPU != "cuda", reason="needs an NVIDIA GPU")),
        pytest.param("mps", metal.Pursuit, marks=pytest.mark.skipif(GPU != "mps", reason="needs an Apple GPU")),
    ],
)
def test_taking_many_spikes_at_once_finds_the_same_spikes(small, monkeypatch, device, own):
    matcher, st, _ = small
    b = matcher("cpu").run(features=True)
    monkeypatch.setattr("sorting_repair.match.GPU_UNITS", dict(cpu=1, cuda=1, mps=1))
    m = matcher(device)
    assert isinstance(m.gpu, own)
    a = m.run(features=True)
    both = pairs(a) & pairs(b)
    assert len(both) > 0.99 * len(st) and max(len(a["st"]), len(b["st"])) < 1.01 * len(both)


def test_rows_of_a_file(tmp_path):
    x = np.arange(600, dtype="int16").reshape(-1, 3)
    (tmp_path / "x").write_bytes(b"1234" + x.tobytes())
    y = np.memmap(tmp_path / "x", "int16", "r", offset=4).reshape(-1, 3)
    for a, b in ((0, 200), (60, 80), (199, 200)):
        assert np.array_equal(preprocess.rows(y, a, b), x[a:b])
