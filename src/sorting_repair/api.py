"""The function for users: a SpikeInterface sorting and its recording in, a corrected sorting out."""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

from . import contacts
from . import motion as Mo
from . import outcome
from .preprocess import Recording, rows
from .repairer import Repairer


class SegmentReader:
    """The segments of a SpikeInterface recording one after the other, read like an array (samples, channels)."""

    def __init__(self, recording):
        self.recording = recording
        self.lengths = [recording.get_num_samples(s) for s in range(recording.get_num_segments())]
        self.starts = np.r_[0, np.cumsum(self.lengths)]
        self.shape = int(self.starts[-1]), recording.get_num_channels()
        self.files, self.columns = self._open(recording) or (None, None)

    def _open(self, recording):
        """Files that can be read directly, which is faster, and the columns of the channels: for plain binary recordings, and
        for some channels of one (Neuropixels files have an extra column)."""
        columns = np.arange(recording.get_num_channels())
        while type(recording).__name__ == "ChannelSliceRecording":
            parent = recording.get_parent()
            columns = parent.ids_to_indices(recording._kwargs["channel_ids"])[columns]
            recording = parent
        if not recording.binary_compatible_with(time_axis=0):
            return None
        b = recording.get_binary_description()
        nc = b["num_channels"]
        files = [np.memmap(p, b["dtype"], "r", offset=b["file_offset"]) for p in b["file_paths"]]
        files = [x[: len(x) // nc * nc].reshape(-1, nc) for x in files]
        if nc != recording.get_num_channels() or [len(x) for x in files] != self.lengths:
            return None
        if np.array_equal(columns, np.arange(columns[0], columns[0] + len(columns))):
            columns = slice(int(columns[0]), int(columns[0]) + len(columns))
        return files, columns

    def __getitem__(self, at):
        a, b = int(at[0].start), int(at[0].stop)
        out = []
        for s, start in enumerate(self.starts[:-1]):
            x, y = max(a - start, 0), min(b - start, self.lengths[s])
            if x < y:
                x, y = int(x), int(y)
                if self.files is None:
                    part = self.recording.get_traces(segment_index=s, start_frame=x, end_frame=y)
                else:
                    part = rows(self.files[s], x, y)
                    if isinstance(self.columns, slice):
                        part = part[:, self.columns]
                    else:  # ten times faster than the same in NumPy
                        part = torch.from_numpy(part)[:, torch.from_numpy(self.columns)].numpy()
                out.append(part)
        x = out[0] if len(out) == 1 else np.concatenate(out)
        x = x[:, at[1]]
        return x if x.flags.writeable else x.copy()  # PyTorch warns about arrays that cannot be changed


def _ancestors(recording):
    """The recording and all recordings that it was made from."""
    todo, seen = [recording], []
    while todo:
        r = todo.pop()
        if any(r is x for x in seen):
            continue
        seen.append(r)
        for v in getattr(r, "_kwargs", {}).values():
            todo += [x for x in (v if isinstance(v, (list, tuple)) else [v]) if hasattr(x, "get_traces")]
    return seen


def _check(sorting, recording):
    """Errors for input that cannot be used, and warnings for input that gives worse results."""
    if not recording.has_probe():
        raise ValueError("The recording has no probe. The repair needs the channel positions: use recording.set_probe.")
    if sorting.get_num_segments() != recording.get_num_segments():
        raise ValueError(
            f"The sorting has {sorting.get_num_segments()} segments and the recording has {recording.get_num_segments()}."
        )
    fs = recording.get_sampling_frequency()
    if abs(sorting.get_sampling_frequency() / fs - 1) > 1e-3:
        raise ValueError(
            f"The sampling rates differ: {sorting.get_sampling_frequency()} Hz in the sorting and {fs} Hz in the recording."
        )
    names = {type(r).__name__ for r in _ancestors(recording)}
    if "InterpolateMotionRecording" in names:
        warnings.warn(
            "The recording is already corrected for motion. The repair follows the motion itself and works better on the "
            "recording before this correction."
        )
    if "WhitenRecording" in names:
        warnings.warn(
            "The recording is already whitened. The repair whitens it itself. Use the recording before whitening."
        )
    if recording.get_num_channels() < 16:
        warnings.warn("The repair has been tested with 16 channels or more only, and is weak on tetrodes.")
    if not 24000 <= fs <= 33000:
        warnings.warn(f"The repair has been developed for sampling rates near 30 kHz. This recording has {fs:.0f} Hz.")


def repair_sorting(
    sorting,
    recording,
    keep_spikes=False,
    extra_outputs=False,
    device=None,
    seed=0,
    temp_folder=None,
    verbose=False,
    motion=None,
):
    """Correct the units of a finished sorter: divide units that contain several neurons, join the parts of divided neurons,
    and find the spikes of the corrected units again in the recording.

    The motion of the probe is estimated from the recording and followed. Neurons that the sorter missed completely are not
    searched for. The input is not changed.

    Parameters
    ----------
    sorting : BaseSorting
        The result of a spike sorter.
    recording : BaseRecording
        The recording that was sorted, with a probe. Use it before motion correction and whitening, because the repair
        does both itself. Filters and a common reference do no harm.
    keep_spikes : bool, default: False
        If True, units are only divided and joined. The result then has exactly the spikes of the input, at the same times.
        Spikes that cannot be assigned stay together in their original unit, for example those of units with few spikes.
    extra_outputs : bool, default: False
        If True, also return a dictionary with details.
    device : str | torch.device | None, default: None
        Where PyTorch computes: "cuda", "mps" or "cpu". By default, a GPU is used when there is one.
    seed : int, default: 0
        For the random choice of spikes.
    temp_folder : str | Path | None, default: None
        Place for temporary files. Long recordings can need several GB. By default, the temporary folder of the system.
    verbose : bool, default: False
        If True, print the progress.
    motion : spikeinterface.core.motion.Motion | None, default: None
        Motion of the probe measured by another method, for example with the preset "medicine" of
        spikeinterface.preprocessing.compute_motion. Usually not needed. The repair estimates what this motion leaves over,
        and adds it. It then uses the result only if spikes line up better with it than with the own estimate. The recording
        must not be corrected with this motion.

    Returns
    -------
    repaired : NumpySorting
        The corrected sorting, with new unit ids 0, 1, ... Two properties name the original unit with most of the spikes of
        each new unit ("main_original_unit", as text, empty if there is none) and its share of them ("main_original_share").
    details : dict
        Only with extra_outputs=True.

        * original_units: dictionary of arrays with one value per original unit, ready for pandas.DataFrame: unit_id,
          num_spikes, result, new_unit_id (-1 if there is none), share_of_its_spikes (in the new unit) and share_of_new_unit
          (that it explains). The results are "kept", "merged", "split", "changed", "left out", and "unchanged" for units that
          the repair lost and that were put back with exactly their original spikes: because their spike times show that they
          are neurons, or because of keep_spikes=True.
        * amplitudes: size of each spike relative to the template of its unit, in the order of repaired.to_spike_vector().
        * scores: size of each spike in noise standard deviations, in the same order.
        * noisy_channels: ids of the channels that the repair did not use, because they flip between two voltages more than
          200 times per second. Such flips look like spikes. At most a quarter of the channels is left out.
        * used_motion: True if the given motion was used, False if the own estimate was better or no motion was given.
    """
    from spikeinterface.core import NumpySorting
    from spikeinterface.core.base import minimum_spike_dtype

    _check(sorting, recording)
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    fs = recording.get_sampling_frequency()
    traces = SegmentReader(recording)
    unit_ids = sorting.unit_ids
    v = sorting.to_spike_vector()
    inside = (v["sample_index"] >= 0) & (v["sample_index"] < np.array(traces.lengths)[v["segment_index"]])
    if not inside.all():
        warnings.warn(f"{int((~inside).sum())} spikes lie outside of the recording and are left out.")
        v = v[inside]
    st = v["sample_index"].astype("i8") + traces.starts[v["segment_index"]]
    cl = v["unit_index"].astype("i8")
    noisy = np.zeros(0, int)
    if len(st):
        geom = recording.get_channel_locations()[:, :2]
        dev = torch.device(device) if device else None
        noisy = contacts.flickering(Recording(traces, geom, fs=fs, device=dev))
        if len(noisy):
            log(f"{len(noisy)} channels are left out: they flip between two voltages more than 200 times per second")
            good = np.setdiff1d(np.arange(len(geom)), noisy)
            traces, geom = SegmentReader(recording.select_channels(recording.channel_ids[good])), geom[good]
        if motion is not None:
            if motion.direction != "y" or motion.num_segments != len(traces.lengths):
                raise ValueError("The motion must be along y, and have the same segments as the recording.")
            t0 = [recording.get_start_time(s) for s in range(len(traces.lengths))]
            motion = Mo.sampled(motion, traces.starts, traces.lengths, fs, t0)
        new = _repair(traces, geom, fs, st, cl, keep_spikes, device, seed, temp_folder, log, motion)
    else:
        new = dict(st=st, cl=cl, am=np.zeros(0, "f4"), gn=np.zeros(0, "f4"), back={}, used=False)

    # numbers of the new units, and the spikes in the order of a spike vector
    names, new["cl"] = np.unique(new["cl"], return_inverse=True)
    back = {k: int(np.searchsorted(names, j)) for k, j in new["back"].items()}
    o = np.lexsort((new["cl"], new["st"]))
    st1, cl1, am, gn = (new[k][o] for k in ("st", "cl", "am", "gn"))
    n0, n1 = len(unit_ids), int(cl1.max()) + 1 if len(cl1) else 0
    apart = lambda t: outcome.apart(t, traces.starts, fs)
    fate, share = outcome.compare(apart(st), cl, apart(st1), cl1, n0, n1, round(0.0004 * fs))
    fate = [("unchanged", back[k], 1.0, 1.0) if k in back else f for k, f in enumerate(fate)]
    for k, j in back.items():  # units with common spikes do not explain a unit that was put back
        share[:, j] = np.arange(n0) == k
    spikes = np.zeros(len(st1), minimum_spike_dtype)
    spikes["segment_index"] = np.searchsorted(traces.starts, st1, "right") - 1
    spikes["sample_index"] = st1 - traces.starts[spikes["segment_index"]]
    spikes["unit_index"] = cl1
    repaired = NumpySorting(spikes, fs, np.arange(n1), num_segments=len(traces.lengths))  # the last ones can be empty
    if n1:
        main = share.argmax(0)
        best = share[main, np.arange(n1)]
        repaired.set_property(
            "main_original_unit", np.array([str(unit_ids[k]) if x > 0 else "" for k, x in zip(main, best)])
        )
        repaired.set_property("main_original_share", best)
    result = np.array([f[0] for f in fate], dtype="U9")
    log(f"{n0} units and {len(st)} spikes before, {n1} units and {len(st1)} spikes after")
    log("original units: " + ", ".join(f"{n} {q}" for q, n in zip(*np.unique(result, return_counts=True))))
    if not extra_outputs:
        return repaired
    table = dict(
        unit_id=np.asarray(unit_ids),
        num_spikes=np.bincount(cl, minlength=n0),
        result=result,
        new_unit_id=np.array([-1 if f[0] == "left out" else f[1] for f in fate], int),
        share_of_its_spikes=np.array([f[2] for f in fate], float),
        share_of_new_unit=np.array([f[3] for f in fate], float),
    )
    scores = np.sqrt(np.maximum(gn, 0)).astype("f4")
    return repaired, dict(
        original_units=table,
        amplitudes=am,
        scores=scores,
        used_motion=new["used"],
        noisy_channels=recording.channel_ids[noisy],
    )


def _repair(traces, geom, fs, st, cl, keep_spikes, device, seed, temp_folder, log, motion=None):
    """The repair on plain arrays. st, cl: spike times over all segments, and units. Returns the new spikes, and the
    original units that were put back, with their new numbers."""
    with tempfile.TemporaryDirectory(prefix="sorting_repair_", dir=temp_folder) as tmp:
        rec = Recording(traces, geom, fs=fs, device=torch.device(device) if device else None)
        s = Repairer(rec, st, cl, log=log, seed=seed, motion=motion)
        s.spill = str(Path(tmp) / "waveforms")
        r = s.regroup() if keep_spikes else s.run()
        event = r.get("event")
        r = {q: r[q] for q in ("st", "cl", "am", "gn")}  # lets go of the waveforms before the folder is removed
        st0, cl0 = s.given
        apart = lambda t: outcome.apart(t, traces.starts, fs)
        k0, k1 = len(s.ids), int(r["cl"].max()) + 1 if len(r["cl"]) else 0
        if keep_spikes:
            r["st"] = st0[event]  # the steps shift the times to compare waveforms: the result has the original ones
            add = np.ones(len(st0), bool)
            add[event] = False
            back = np.flatnonzero(np.bincount(cl0[add], minlength=k0) == np.bincount(cl0, minlength=k0))
            why = "they have few spikes or no clear waveform"
        else:
            o = np.argsort(r["st"], kind="stable")
            back = outcome.lost(apart(st0), cl0, apart(r["st"][o]), r["cl"][o], k0, k1, fs)
            o = np.lexsort((r["st"], r["cl"]))
            twice = outcome.repeats(apart(r["st"][o]), r["cl"][o], r["gn"][o], round(0.0005 * fs))
            o = np.sort(o[~twice])
            r = {q: r[q][o] for q in r}
            add = np.isin(cl0, back)
            why = "their spike times show that they are neurons, and no new unit has their spikes"
        if add.any():
            if len(back):
                log(f"{len(back)} original units are put back: {why}")
            am, gn = s.given_fit()
            old = dict(st=st0, cl=k1 + cl0, am=am, gn=gn)
            r = {q: np.concatenate([r[q], old[q][add]]) for q in r}
    return {**r, "used": s.source == "given", "back": {int(s.ids[k]): k1 + int(k) for k in back}}
