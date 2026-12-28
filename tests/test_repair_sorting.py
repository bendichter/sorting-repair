"""repair_sorting on SpikeInterface objects."""

import warnings

import numpy as np
import pytest
import spikeinterface.comparison as sp
import spikeinterface.core as sc
import spikeinterface.preprocessing as pre
from conftest import FS, UNITS, with_probe

from sorting_repair import repair_sorting
from sorting_repair.api import SegmentReader


def found(true, tested):
    """Number of true neurons with an accuracy of at least 0.8."""
    return sp.compare_sorter_to_ground_truth(true, tested, exhaustive_gt=True).count_well_detected_units(0.8)


def same(a, b):
    a, b = a.to_spike_vector(), b.to_spike_vector()
    return all(np.array_equal(a[k], b[k]) for k in ("sample_index", "unit_index", "segment_index"))


@pytest.fixture(scope="module")
def recording(data):
    return with_probe(sc.NumpyRecording([data[0]], FS), data[1])


@pytest.fixture(scope="module")
def repaired(data, recording):
    return repair_sorting(data[3], recording, device="cpu", extra_outputs=True)


def test_errors_are_repaired(data, repaired):
    _, _, true, spoiled = data
    new, _ = repaired
    assert isinstance(new, sc.BaseSorting) and new.get_sampling_frequency() == FS
    assert found(true, spoiled) == UNITS - 3 and found(true, new) == UNITS
    assert len(new.to_spike_vector()) > 1.05 * len(spoiled.to_spike_vector())  # missing spikes were found


def test_spike_times_stay_at_the_same_point_of_the_waveform(data, repaired):
    """The probe moves by 20 um in this recording."""
    true, new = data[2].to_spike_vector(), repaired[0].to_spike_vector()
    for u in range(UNITS):
        t = true["sample_index"][true["unit_index"] == u]
        near = np.clip(np.searchsorted(t, new["sample_index"])[:, None] - [1, 0], 0, len(t) - 1)
        lag = new["sample_index"][:, None] - t[near]
        lag = lag[np.arange(len(lag)), np.abs(lag).argmin(1)]
        k = np.bincount(new["unit_index"][np.abs(lag) < 15]).argmax()  # the unit of this neuron
        lag = lag[(new["unit_index"] == k) & (np.abs(lag) < 15)]
        assert len(lag) > 0.9 * len(t) and np.mean(np.abs(lag - np.median(lag)) <= 2) > 0.98


def test_details(data, repaired):
    spoiled, (new, d) = data[3], repaired
    t = d["original_units"]
    row = {u: {k: v[i] for k, v in t.items()} for i, u in enumerate(t["unit_id"])}
    assert list(t["unit_id"]) == list(spoiled.unit_ids)
    assert t["num_spikes"].tolist() == list(spoiled.count_num_spikes_per_unit(outputs="array"))
    a, b = row["unit 0"], row[f"unit {UNITS}"]
    assert a["result"] == b["result"] == "merged" and a["new_unit_id"] == b["new_unit_id"]
    assert row["unit 1"]["result"] == "split" and row["unit 5"]["result"] == "kept"
    five = list(new.unit_ids).index(row["unit 5"]["new_unit_id"])
    assert (
        new.get_property("main_original_unit")[five] == "unit 5" and new.get_property("main_original_share")[five] > 0.8
    )
    v = new.to_spike_vector()
    assert len(d["amplitudes"]) == len(d["scores"]) == len(v)
    m = np.array([np.median(d["amplitudes"][v["unit_index"] == k]) for k in range(len(new.unit_ids))])
    assert (np.abs(m - 1) < 0.1).all()
    # the largest spikes of a unit are the largest in the recording: values belong to the right spikes
    x, u = data[0], v["unit_index"] == five
    ptp = np.array([np.ptp(x[s - 5 : s + 10].min(1)) for s in v["sample_index"][u]])
    assert np.corrcoef(ptp, d["amplitudes"][u] * 1.0)[0, 1] > 0


def test_result_works_with_spikeinterface(recording, repaired, tmp_path):
    new = repaired[0]
    a = sc.create_sorting_analyzer(new, recording, sparse=False)
    a.compute(["random_spikes", "templates"])
    assert a.get_extension("templates").get_data().shape[0] == len(new.unit_ids)
    assert same(new.save(folder=tmp_path / "saved"), new)


def test_binary_file_gives_the_same(data, repaired, tmp_path):
    x, geom, _, spoiled = data
    x.tofile(tmp_path / "x.bin")
    rec = with_probe(sc.BinaryRecordingExtractor(tmp_path / "x.bin", FS, "int16", len(geom)), geom)
    assert same(repair_sorting(spoiled, rec, device="cpu"), repaired[0])


def test_reader(tmp_path):
    """The same values from files, from some channels of files, and from other recordings, also across segments."""
    x = np.random.default_rng(0).integers(-999, 999, (500, 6)).astype("int16")
    parts = [x[:200], x[200:]]
    for k, p in enumerate(parts):
        p.tofile(tmp_path / f"{k}.bin")
    rec = sc.BinaryRecordingExtractor([tmp_path / "0.bin", tmp_path / "1.bin"], FS, "int16", 6)
    ids = rec.channel_ids
    some = rec.select_channels(ids[[4, 1, 2]])
    cases = (
        (rec, range(6), True),
        (some, [4, 1, 2], True),
        (some.select_channels(some.channel_ids[[2, 0]]), [2, 4], True),
        (sc.NumpyRecording(parts, FS), range(6), False),
        (pre.scale(rec, 1.0, 0.0), range(6), False),
    )
    for r, columns, direct in cases:
        q = SegmentReader(r)
        assert q.shape == (500, len(columns)) and (q.files is not None) == direct
        for a, b in ((0, 500), (150, 260), (0, 200), (200, 201), (499, 500)):
            assert np.array_equal(q[a:b, : len(columns)], x[a:b][:, list(columns)])


def test_segments_of_a_filtered_recording(data, recording):
    """Two segments, read through a lazy filter. Spike times are those of the segments."""
    true, spoiled = data[2:]
    n, cut = recording.get_num_samples(), 25 * FS + 123
    cuts = [(0, cut), (cut, n)]
    rec = sc.append_recordings([recording.frame_slice(a, b) for a, b in cuts])
    rec = pre.common_reference(pre.bandpass_filter(rec, 300, 6000))
    parts = lambda s: sc.append_sortings([s.frame_slice(a, b) for a, b in cuts])
    new = repair_sorting(parts(spoiled), rec, device="cpu")
    assert new.get_num_segments() == 2
    v = new.to_spike_vector()
    assert v["sample_index"][v["segment_index"] == 1].max() < n - cut and set(v["segment_index"]) == {0, 1}
    assert found(parts(true), new) == UNITS


def test_keep_spikes(data, recording):
    true, spoiled = data[2:]
    new = repair_sorting(spoiled, recording, keep_spikes=True)
    assert found(true, new) == UNITS
    a, b = (s.to_spike_vector()["sample_index"] for s in (spoiled, new))
    assert len(b) <= len(a) and (np.abs(a[np.clip(np.searchsorted(a, b), 1, len(a) - 1)] - b) < 3000).all()


def test_no_spikes(recording):
    empty = sc.NumpySorting.from_unit_dict([{"a": np.zeros(0, int), "b": np.zeros(0, int)}], FS)
    new, d = repair_sorting(empty, recording, extra_outputs=True)
    assert len(new.unit_ids) == 0 and d["original_units"]["result"].tolist() == ["left out"] * 2


def test_input_is_checked(data, recording):
    x, geom, _, spoiled = data
    with pytest.raises(ValueError, match="no probe"):
        repair_sorting(spoiled, sc.NumpyRecording([x], FS))
    with pytest.raises(ValueError, match="segments"):
        repair_sorting(spoiled, sc.append_recordings([recording, recording]))
    other = sc.NumpySorting.from_unit_dict([{"a": np.array([5])}], 20000)
    with pytest.raises(ValueError, match="sampling rates"):
        repair_sorting(other, recording)


def test_warnings(recording):
    from sorting_repair.api import _check

    s = sc.NumpySorting.from_unit_dict([{"a": np.array([5])}], FS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check(s, pre.common_reference(pre.bandpass_filter(recording, 300, 6000)))
    with pytest.warns(UserWarning, match="whitened"):
        _check(s, pre.whiten(recording.astype("float32"), W=np.eye(32), M=np.zeros((1, 32))))
    with pytest.warns(UserWarning, match="16 channels"):
        _check(s, recording.select_channels(recording.channel_ids[:8]))
    motion = sc.motion.Motion(np.zeros((3, 1)), np.array([1.0, 30, 59]), np.array([100.0]))
    from spikeinterface.sortingcomponents.motion import interpolate_motion

    with pytest.warns(UserWarning, match="corrected for motion"):
        _check(s, pre.common_reference(interpolate_motion(recording.astype("float32"), motion)))
