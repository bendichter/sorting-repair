"""Movements of the probe beyond the usual range, and motion measured by another method."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import spikeinterface.core as sc
import torch
from conftest import FS, SECONDS, UNITS, simulate, with_probe
from spikeinterface.core.motion import Motion as SIMotion

from sorting_repair import motion as Mo
from sorting_repair import repair_sorting
from sorting_repair.repairer import GRID, Repairer


def test_sign_agrees_with_spikeinterface():
    from spikeinterface.sortingcomponents.motion.motion_interpolation import correct_motion_on_peaks

    rng = np.random.default_rng(0)
    n = FS * 100
    t, z = np.arange(100) + 0.5, np.array([0.0, 1000.0])
    m = SIMotion([np.stack([60 * np.sin(t / 15), 30 * np.sin(t / 15)], 1)], [t], z)
    rec = with_probe(sc.NumpyRecording([np.zeros((n, 2), "int16")], FS), np.array([[0.0, 0.0], [0.0, 1000.0]]))
    peaks = np.zeros(500, [("sample_index", "i8"), ("segment_index", "i8")])
    peaks["sample_index"] = np.sort(rng.integers(FS, n - FS, 500))
    loc = np.zeros(500, [("x", "f8"), ("y", "f8")])
    loc["y"] = rng.uniform(0, 1000, 500)
    theirs = correct_motion_on_peaks(peaks, loc, m, rec)["y"]
    ours = Mo.sampled(m, [0, n], [n], FS)
    ours = loc["y"] + ours.at(peaks["sample_index"], loc["y"])
    gap = ours - theirs  # the usual position is zero here: a constant remains, which can change with depth
    line = np.polyval(np.polyfit(loc["y"], gap, 1), loc["y"])
    assert np.abs(gap - line).max() < 1.5


def test_segments_and_start_times():
    t = np.arange(10) + 0.5
    a, b = np.zeros((10, 1)), np.full((10, 1), 20.0)
    m = SIMotion([a, b], [t, t + 500], np.array([100.0]))
    n = 10 * FS
    d = Mo.sampled(m, [0, n, 2 * n], [n, n], FS, [0, 500]).disp[:, 0]
    assert np.allclose(d[:20] - d[20:], 20)


def shares(new, true):
    """The share of the spikes of each neuron that its best new unit has, minus wrong ones."""
    v, w = new.to_spike_vector(), true.to_spike_vector()
    out = []
    for u in range(UNITS):
        s = w["sample_index"][w["unit_index"] == u]
        best = 0
        for q in range(len(new.unit_ids)):
            x = v["sample_index"][v["unit_index"] == q]
            i = np.clip(np.searchsorted(s, x), 1, len(s) - 1)
            hit = (np.minimum(np.abs(s[i] - x), np.abs(s[i - 1] - x)) <= 9).sum()
            best = max(best, hit / (len(s) + len(x) - hit)) if len(x) else best
        out.append(best)
    return np.array(out)


@pytest.fixture(scope="module")
def far():
    drift = 70.0
    x, geom, st, cl = simulate(1, drift)
    rec = with_probe(sc.NumpyRecording([x], FS), geom)
    true = sc.NumpySorting.from_samples_and_labels([st], [cl], FS)
    t = np.arange(SECONDS) + 0.5
    d = drift * np.sin(2 * np.pi * t / SECONDS)[:, None]
    off = 8 * np.sin(2 * np.pi * t / 25)[:, None]  # the outside method is not exact
    return rec, true, SIMotion([d + off], [t], np.array([150.0]))


def test_known_motion_beyond_the_usual_range(far, monkeypatch):
    rec, true, m = far
    seen = []
    start = Repairer.start
    monkeypatch.setattr(Repairer, "start", lambda s: (start(s), seen.append(s))[0])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The probe moves")
        new, x = repair_sorting(true, rec, motion=m, device="cpu", extra_outputs=True)
    s = seen[0]
    assert x["used_motion"] == (s.source == "given")
    assert s.source != "usual"
    assert s.grid[-1] == 80 and Repairer.grid is GRID
    at = (np.arange(1, SECONDS - 1) + 0.5) * FS
    d = -70 * np.sin(2 * np.pi * at / (SECONDS * FS))
    err = s.motion.at(at, np.full(len(at), 150.0)) - d
    assert np.median(np.abs(err - np.median(err))) < 3  # the error of the outside method was reduced
    q = shares(new, true)
    print(np.round(q, 2))
    assert (q > 0.8).sum() >= UNITS - 3  # neurons at the ends leave the probe


def spikes_and_recording(jump):
    """Spikes of 40 units, all moved by `jump` um in the middle of the recording."""
    rng = np.random.default_rng(0)
    n = 120 * FS
    geom = np.stack([np.zeros(60), np.arange(60) * 20.0], 1)
    rec = SimpleNamespace(fs=FS, n=n, geom=geom, dev=torch.device("cpu"))
    st = np.sort(rng.integers(0, n, 40000))
    unit = rng.integers(0, 40, len(st))
    z = rng.uniform(100, 1000, 40)[unit] + rng.normal(0, 4, len(st))
    amp = rng.uniform(8, 30, 40)[unit] * rng.normal(1, 0.05, len(st))
    return st, z + jump * (st >= n // 2), amp, rec


def size_of_jump(m, rec):
    at = (np.arange(4, 116) + 0.5) * FS
    d = m.at(at, np.full(len(at), 600.0))
    return -np.median(d[at > rec.n // 2 + 4 * FS]) + np.median(d[at < rec.n // 2 - 4 * FS])


@pytest.mark.parametrize("jump", [70, 120, -120])
def test_a_jump_that_the_usual_estimate_cannot_see(jump):
    st, z, amp, rec = spikes_and_recording(jump)
    assert abs(size_of_jump(Mo.estimate(st, z, amp, rec), rec) - jump) > 20
    m, name, _ = Mo.choose(st, z, amp, rec)
    assert name == "wide"
    assert abs(size_of_jump(m, rec) - jump) < 6  # refine_motion corrects what is left


@pytest.mark.parametrize("jump", [0, 25])
def test_ordinary_movement_is_estimated_as_before(jump):
    st, z, amp, rec = spikes_and_recording(jump)
    m, name, _ = Mo.choose(st, z, amp, rec)
    assert name == "usual"
    assert np.array_equal(m.disp, Mo.estimate(st, z, amp, rec).disp)


def test_a_wrong_given_motion_is_not_used():
    t, z0 = np.arange(120) + 0.5, np.array([600.0])
    st, z, amp, rec = spikes_and_recording(0)
    given = Mo.sampled(SIMotion([90.0 * (t > 60)[:, None]], [t], z0), [0, rec.n], [rec.n], FS)
    _, name, score = Mo.choose(st, z, amp, rec, given)
    assert name == "usual" and score["usual"] > score["given"] + 0.05


def test_wrong_motion_is_refused(far):
    rec, true, m = far
    bad = SIMotion(m.displacement * 2, m.temporal_bins_s * 2, m.spatial_bins_um)
    with pytest.raises(ValueError, match="segments"):
        repair_sorting(true, rec, motion=bad, device="cpu")
    x = SIMotion([np.full_like(m.displacement[0], np.nan)], m.temporal_bins_s, m.spatial_bins_um)
    with pytest.raises(ValueError, match="finite"):
        repair_sorting(true, rec, motion=x, device="cpu")


def test_differences_along_the_probe_survive_the_refinement():
    """Spikes that say nothing about the motion leave it as it was, also where it differs along the probe."""
    n, z = FS * 60, np.arange(0, 800, 200.0)
    t = np.arange(30)[:, None]
    before = Mo.Motion(np.sin(t / 5) * np.array([0, 5, 15, 30.0]) + t * 0.2, z, 2 * FS)
    rng = np.random.default_rng(0)
    s = Repairer.__new__(Repairer)
    s.rec, s.rng, s.motion = SimpleNamespace(n=n, fs=FS, dev=torch.device("cpu")), rng, before
    s.depth, s.grid = z.astype("f4"), GRID
    s.TT = np.repeat(rng.normal(0, 2, (4, 1, 8, 3)), len(GRID), 1).astype("f4")  # the same at each displacement
    cl = rng.integers(0, 4, 2000)
    r = dict(st=np.sort(rng.integers(0, n // 2, 2000)), cl=cl, F=s.TT[cl, 0] + rng.normal(0, 1, (2000, 8, 3)))
    s.refine_motion(r, bin_s=0.2, sd=0.5)
    at = np.arange(FS, n - FS, FS // 2)
    for depth in z:
        old = np.interp(at, (t[:, 0] + 0.5) * 2 * FS, before.disp[:, int(depth // 200)])
        assert np.abs(s.motion.at(at, depth) - old).max() < 0.5
