"""Regression tests from an independent audit of cd0bb40. All data are synthetic."""

from types import SimpleNamespace

import numpy as np
import pytest
import spikeinterface.core as sc
import torch
from probeinterface import Probe

import test_rejoin

from sorting_repair import match, metal, motion, pursuit, repair_sorting
from sorting_repair.preprocess import Recording

FS = 30_000
NC = 16


def recording(*parts, fs=FS):
    p = Probe(ndim=2, si_units="um")
    p.set_contacts(positions=np.c_[np.zeros(NC), 20 * np.arange(NC)], shapes="circle", shape_params={"radius": 5})
    p.set_device_channel_indices(np.arange(NC))
    rec = sc.NumpyRecording(list(parts), fs)
    return rec.set_probe(p) or rec


def noise(n):
    return np.random.default_rng(77).normal(0, 5, (n, NC)).astype("f4")


def test_trailing_segment():
    x = noise(FS)
    rec = recording(x, x)
    s = sc.NumpySorting.from_unit_dict([{"a": np.array([500])}, {"a": np.array([900])}], FS)
    new = repair_sorting(s, rec, device="cpu")
    assert new.get_num_segments() == rec.get_num_segments()


def test_keep_small_unit():
    x = noise(4 * FS)
    times = np.arange(1000, 118000, 3000)
    x[times, 6] -= 150
    s = sc.NumpySorting.from_unit_dict({"a": times}, FS)
    new = repair_sorting(s, recording(x), keep_spikes=True, device="cpu")
    assert len(new.to_spike_vector()) == len(times)


def test_keep_merged_times():
    x = noise(8 * FS)
    times = np.arange(1000, len(x) - 500, 1000)
    for d in range(-10, 11):
        x[times + d, 6] -= 100 * np.exp(-((d / 4) ** 2))
    s = sc.NumpySorting.from_unit_dict({"a": times[::2], "b": times[1::2] + 3}, FS)
    new = repair_sorting(s, recording(x), keep_spikes=True, device="cpu")
    old_t = s.to_spike_vector()["sample_index"]
    new_t = new.to_spike_vector()["sample_index"]
    np.testing.assert_array_equal(new_t, old_t)


def test_restoration_across_segments():
    # Well separated within each segment. Concatenation introduces a false pair.
    t0 = np.arange(995, 4 * FS, 1000)
    t1 = np.arange(5, 4 * FS, 1000)
    s = sc.NumpySorting.from_unit_dict([{"a": t0}, {"a": t1}], FS)
    x = noise(8 * FS)
    rec = recording(x[: 4 * FS], x[4 * FS :])
    new, details = repair_sorting(s, rec, extra_outputs=True, device="cpu")
    assert list(details["original_units"]["result"]) == ["unchanged"]
    assert len(new.to_spike_vector()) == len(t0) + len(t1)


def test_flat_recording():
    s = sc.NumpySorting.from_unit_dict({"a": np.array([500])}, FS)
    rec = recording(np.zeros((2 * FS, NC), "int16"))
    # A clear data validation error or an empty result is reasonable.
    try:
        new = repair_sorting(s, rec, device="cpu")
    except ValueError as exc:
        assert any(word in str(exc).lower() for word in ("variance", "flat", "signal", "noise"))
    else:
        assert len(new.to_spike_vector()) == 0


def test_fitted_overlap_across_motion_states():
    # Two units sharing one channel, each scaling from 10 to 20 between states.
    # A unit-norm 2-sample boxcar has autocorrelation 0.5 at lag 1.
    # The clean superposition at unit amplitude projects to 10 + 20/2 and 20 + 10/2.
    tt = np.array([[10, 10], [20, 20]], "f4")[:, :, None, None]
    f = np.array([20, 25], "f4")[:, None, None]
    am, _ = match._fit_given(
        f,
        np.array([5999, 6000]),
        np.array([0, 1], "i4"),
        np.array([0, 1]),
        tt,
        (tt**2).sum((2, 3)),
        np.float32(100),
        np.zeros((2, 1), int),
        np.zeros((2, 1), "i4"),
        np.array([0.5, 1, 0.5], "f4")[:, None, None],
        2,
        32,
    )
    np.testing.assert_allclose(am, [1, 1], atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_one_winner_for_identical_templates(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires Apple GPU")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires NVIDIA GPU")
    impl = metal.Pursuit if device == "mps" else pursuit.Pursuit
    ww = np.zeros((8, 8, 121), "f4")
    ww[:, :, 60] = np.eye(8)
    p = impl(
        np.zeros((2, 1), int),
        np.array([0, 2, 4]),
        np.array([0, 1, 0, 1]),
        np.array([0, 0, 1, 1]),
        np.zeros((2, 1), int),
        ww,
        1,
        100.0,
        20,
        61,
        torch.device(device),
    )
    tt = torch.zeros((1, 2, 1, 8), device=device)
    tt[..., 0] = 10
    b = torch.zeros((2, 256), device=device)
    b[:, 128] = 100
    n, spikes, _, _ = p.run(
        b,
        p.gram(tt),
        tt,
        torch.zeros(4, dtype=torch.int32, device=device),
        torch.full((2, 4), 20.0, device=device),
        64,
        4,
    )
    assert n == 1


def test_motion_bins_at_29999_hz():
    fs = 29_999
    x = noise(4 * fs)
    times = np.arange(1000, len(x) - 500, 1000)
    for d in range(-10, 11):
        x[times + d, 6] -= 100 * np.exp(-((d / 4) ** 2))
    s = sc.NumpySorting.from_unit_dict({"a": times}, fs)
    new = repair_sorting(s, recording(x, fs=fs), device="cpu")
    assert len(new.to_spike_vector()) > 0


def test_quiet_calibration_window():
    x = noise(6 * FS)
    x[55000:130000] = 0
    times = np.arange(1000, 54000, 1000)
    for d in range(-10, 11):
        x[times + d, 6] -= 100 * np.exp(-((d / 4) ** 2))
    s = sc.NumpySorting.from_unit_dict({"a": times}, FS)
    new = repair_sorting(s, recording(x), device="cpu", keep_spikes=True)
    assert len(new.to_spike_vector()) > 0


def test_match_near_motion_boundary():
    """Move a noiseless event one sample within the same motion state."""
    rec = SimpleNamespace(n_chunks=1, nc=1, dev=torch.device("cpu"), STEP=60000, NFFT=65536, PAD=2768, n=60000)
    rec.read = lambda i: None
    rec.noise = lambda i, n, ch: np.ones((1, n), "f4")
    x = torch.zeros((rec.NFFT, 1))
    rec.chunk = lambda i, raw: x
    # An impulse at the reference sample and two possible template amplitudes.
    w = np.zeros((1, 61), "f4")
    w[0, 25] = 1
    tt = np.array([10.0, 20.0], "f4").reshape(1, 2, 1, 1)

    def displacement(i, z, f):
        return np.full(len(z), 4.0 if f * rec.STEP + rec.PAD >= 12000 else 0.0)

    m = match.Matcher(
        rec, w, tt, np.array([[0]]), np.array([0.0, 4.0]), displacement, np.array([0.0]), thr=20.0, gpu=False
    )
    for start in range(11900, 12100):
        x.zero_()
        x[start + 25, 0] = 10.0 if m.edges(11, 6000)[2] > start else 20.0
        expected = start + 25 - rec.PAD
        assert m.run()["st"].tolist() == [expected], f"window start {start}"


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_equal_spikes_apart_are_all_found(device):
    """Equal scores at the same time on separate channels, and at distant times on one channel: no spike may be lost to the rule for ties."""
    if device == "mps" and not torch.backends.mps.is_available() or device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires this GPU")
    impl = metal.Pursuit if device == "mps" else pursuit.Pursuit
    ww = np.zeros((8, 8, 121), "f4")
    ww[:, :, 60] = np.eye(8)
    inv = np.array([[0, -1], [-1, 0]])
    p = impl(
        np.array([[0], [1]]), np.array([0, 1, 2]), np.array([0, 1]), np.array([0, 1]), inv, ww, 2, 100.0, 20, 61,
        torch.device(device),
    )  # fmt: skip
    tt = torch.zeros((1, 2, 1, 8), device=device)
    tt[..., 0] = 10
    b = torch.zeros((2, 1024), device=device)
    b[:, [128, 180, 700]] = 100
    bs, low = torch.zeros(28, dtype=torch.int32, device=device), torch.full((2, 28), 20.0, device=device)
    n, spikes, _, _ = p.run(b, p.gram(tt), tt, bs, low, 64, 28)
    assert sorted(map(tuple, spikes.tolist())) == [(k, t) for k in (0, 1) for t in (128, 180, 700)]


@pytest.mark.parametrize("segments", [1, 2])
def test_fixed_spikes_are_exactly_those_of_the_input(segments):
    """Also spikes that two units share, that one unit has twice, at both ends of the recording, and in units that are too small to repair."""
    x = noise(8 * FS)
    times = np.arange(1000, len(x) - 500, 1000)
    for d in range(-10, 11):
        x[times + d, 6] -= 100 * np.exp(-((d / 4) ** 2))
    a, b = np.sort(np.r_[0, times[::2], times[:9]]), np.sort(np.r_[times[1::2] + 3, times[:5], len(x) - 1])
    units = {"a": a, "b": b, "small": np.array([7, 7, 90000])}
    cut = len(x) // segments
    cuts = [(k * cut, (k + 1) * cut) for k in range(segments)]
    s = sc.NumpySorting.from_unit_dict([{u: t[(t >= p) & (t < q)] - p for u, t in units.items()} for p, q in cuts], FS)
    new, d = repair_sorting(
        s, recording(*[x[p:q] for p, q in cuts]), keep_spikes=True, device="cpu", extra_outputs=True
    )
    old, v = s.to_spike_vector(), new.to_spike_vector()
    for q in ("segment_index", "sample_index"):
        np.testing.assert_array_equal(v[q], old[q])
    r = d["original_units"]
    assert r["result"].tolist() == ["merged", "merged", "unchanged"]
    assert len(d["amplitudes"]) == len(v) and np.isfinite(d["amplitudes"]).all()
    k = v["unit_index"] == r["new_unit_id"][2]
    assert np.array_equal(v["sample_index"][k], old["sample_index"][old["unit_index"] == 2])
    assert new.get_property("main_original_unit")[r["new_unit_id"][2]] == "small"


def test_mostly_silent_recording():
    """Neurons are found in a recording that is constant for two thirds of its time."""
    x = noise(12 * FS)
    x[4 * FS :] = 0
    times = np.arange(1000, 4 * FS - 500, 1000)
    for d in range(-10, 11):
        x[times + d, 6] -= 100 * np.exp(-((d / 4) ** 2))
    s = sc.NumpySorting.from_unit_dict({"a": times[::2]}, FS)
    new = repair_sorting(s, recording(x), device="cpu").to_spike_vector()["sample_index"]
    assert len(new) == len(times) and np.ptp(new - times) <= 2


# ---- errors found by a review of tidesort, which has the same steps


@pytest.mark.parametrize("depths", [(10, 64, 130), (130, 64, 10), (10, 130, 10)])
def test_shifts_beyond_the_search_range_stay_bounded(depths):
    rec = SimpleNamespace(n=180000, fs=30000, dev="cpu", geom=np.array([[0, 0], [0, 200]], "f4"))
    m = motion.estimate(np.arange(180) * 1000, np.repeat(depths, 60), np.full(180, 10.0), rec)
    assert np.isfinite(m.disp).all() and np.ptp(m.disp) <= 2 * 50


@pytest.mark.parametrize("shift", [-55, -20.4, 20.4, 55])
def test_a_step_of_the_probe_is_measured(shift):
    """Inside the search range of 50 um to a fraction of a um, and slightly beyond it still closely."""
    rng = np.random.default_rng(0)
    T = 30
    n = rng.poisson(12, (T, 90))
    b, u = np.repeat(np.indices(n.shape).reshape(2, -1), n.ravel(), 1)
    depth = rng.uniform(-100, 1100, 90)[u] + shift * (b >= T // 2) + rng.normal(0, 4, len(u))
    amp = rng.lognormal(2.7, 0.5, 90)[u]
    k = (depth > -20) & (depth < 1020)
    rec = SimpleNamespace(n=T * 60000, fs=30000, dev="cpu", geom=np.array([[0, 0], [0, 1000]], "f4"))
    d = motion.estimate((b * 60000 + rng.integers(0, 60000, len(b)))[k], depth[k], amp[k], rec).disp
    step = np.median(d[T // 2 :], 0) - np.median(d[: T // 2], 0)
    assert np.abs(np.median(step) + shift) < (1 if abs(shift) < 50 else 10)


@pytest.mark.parametrize("n", [5000, 29999, 59999, 60000, 60001, 76000, 89999, 90000, 120001, 180001])
def test_noise_level_does_not_depend_on_the_length(n):
    x = np.random.default_rng(0).normal(0, 20, (n, 8)).astype("i2")
    rec = Recording(x, np.stack([np.zeros(8), 20 * np.arange(8)], 1), device=torch.device("cpu"))
    y = rec.chunk(0)[rec.PAD + 500 : rec.PAD + min(n, rec.STEP) - 500].numpy()
    assert np.allclose(np.median(np.abs(y), 0) / 0.6745, 1, atol=0.1) and not rec.masked


def test_a_channel_without_signal_stays_silent():
    x = (np.random.default_rng(0).normal(0, 20, (90000, 8)) * (np.arange(8) < 7)).astype("i2")
    rec = Recording(x, np.stack([np.zeros(8), 20 * np.arange(8)], 1), device=torch.device("cpu"), cmr=False)
    y = rec.chunk(0)[rec.PAD : -rec.PAD].numpy()
    assert np.isfinite(y).all() and np.abs(y[:, 7]).max() == 0 and np.allclose(y[:, :6].std(0), 1, atol=0.1)


@pytest.mark.parametrize("fs", [24000, 30000, 32000])
@pytest.mark.parametrize("lag, joined", [(0.0015, 0), (0.0025, 1), (0.014, 1), (0.017, 0)])
def test_joining_depends_on_time_not_samples(fs, lag, joined):
    s = test_rejoin.sorter()
    s.rec.fs = fs
    a = np.arange(1, 201) * (fs // 5)
    assert s.rejoin(test_rejoin.result(a, a + round(lag * fs))) == joined


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("version", ["serial", "cpu", "mps", "cuda"])
def test_matching_across_a_state_change_equals_direct_subtraction(version, seed):
    """After the search, the correlations must be those of the signal minus the spikes found, on both sides of the change."""
    if (
        version == "mps"
        and not torch.backends.mps.is_available()
        or version == "cuda"
        and not torch.cuda.is_available()
    ):
        pytest.skip("requires this GPU")
    rng = np.random.default_rng(seed)
    BL, nt, P, C, K, T, t0, nb, lam = 32, 21, 4, 4, 3, 1024, 64, 28, 100.0
    W = np.linalg.qr(rng.normal(size=(nt, P)) * np.hanning(nt)[:, None])[0].T.astype("f4")
    chans = np.tile(np.arange(C), (K, 1))
    TT = (rng.normal(size=(2, K, C, P)) * 5).astype("f4")
    V = np.einsum("uklp,pt->uktl", TT, W)
    bs = (np.arange(nb) >= nb // 2).astype("i8")
    x = rng.normal(0, 0.3, (T, C))
    edge = t0 + nb // 2 * BL
    for t, k in ((edge - 40, 0), (edge - 12, 1), (edge - 3, 2), (edge + 9, 0), (edge + 30, 1)):
        x[t : t + nt] += V[bs[(t - t0) // BL], k]
    n = T - nt + 1
    sb = bs[np.clip((np.arange(n) - t0) // BL, 0, nb - 1)]
    corr = lambda y: np.array([[(y[t : t + nt] * V[sb[t], k]).sum() for t in range(n)] for k in range(K)], "f4")
    WW = np.stack([[np.correlate(W[q], W[p], "full") for q in range(P)] for p in range(P)]).astype("f4")
    ptr, idx = np.arange(K + 1) * K, np.tile(np.arange(K), K).astype("i4")
    B, thr = corr(x), np.full((K, nb), 20.0, "f4")
    if version == "serial":
        G = [[np.einsum("lp,lq,pqd->d", X[j], X[k], WW) for k in range(K) for j in range(K)] for X in TT]
        N, G = (TT**2).sum((2, 3)), np.array(G, "f4")
        st, cl, am, _ = match._pursue(
            B, N, lam, thr, ptr, idx, G, bs, TT, chans, chans.astype("i4"), WW, nt, t0, t0 + nb * BL, 5, 200
        )
    else:
        dev = torch.device(version)
        own = metal.Pursuit if version == "mps" else pursuit.Pursuit
        p = own(chans, ptr, idx, np.repeat(np.arange(K), K), chans, WW, C, lam, 5, nt, dev)
        put = lambda a, d="f4": torch.tensor(np.asarray(a).astype(d), device=dev)
        A, b = put(TT), put(B)
        G = torch.cat([p.gram(A), p.gram(A[1:], A[:1]), p.gram(A[:1], A[1:])])
        _, s, r, _ = p.run(b, G, A, put(bs, "i4"), put(thr), t0, nb, table=put([[0, 2], [3, 1]], "i4"))
        (cl, st), am, B = s.cpu().numpy().T, r[:, 0].cpu().numpy(), b.cpu().numpy()
    assert len(st) >= 5
    for t, k, a in zip(st, cl, am):
        x[t : t + nt] -= a * V[bs[(t - t0) // BL], k]
    d = (B - corr(x))[:, t0 : t0 + nb * BL]
    assert np.abs(d[np.isfinite(d)]).max() < 0.02
