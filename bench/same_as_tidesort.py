"""same_as_tidesort.py <recording folder> <sorting folder, relative> <folder with the result of `tidesort clean`, relative>: runs repair_sorting through SpikeInterface objects and compares the result with that of the program that was benchmarked"""

import os
import sys
import time

import numpy as np
import spikeinterface.core as sc
from probeinterface import Probe

from sorting_repair import repair_sorting

if __name__ == "__main__":
    d, src, ref = sys.argv[1:4]
    g = np.load(d + "/gt.npz")["geom"]
    p = Probe(ndim=2, si_units="um")
    p.set_contacts(positions=g)
    p.set_device_channel_indices(np.arange(len(g)))
    rec = sc.BinaryRecordingExtractor(d + "/data.bin", 30000.0, "int16", 385 if len(g) in (383, 384) else len(g))
    if rec.get_num_channels() != len(g):
        rec = rec.select_channels(rec.channel_ids[: len(g)])
    rec = rec.set_probe(p) or rec
    st, cl = (np.load(f"{d}/{src}/spike_{k}.npy").ravel().astype("i8") for k in ("times", "clusters"))
    t = time.time()
    new, x = repair_sorting(
        sc.NumpySorting.from_samples_and_labels([st], [cl], 30000.0), rec, extra_outputs=True, verbose=True
    )
    sec = time.time() - t
    v = new.to_spike_vector()
    if len(sys.argv) > 4:  # folder for the new spikes
        os.makedirs(f"{d}/{sys.argv[4]}", exist_ok=True)
        np.save(f"{d}/{sys.argv[4]}/spike_times.npy", v["sample_index"])
        np.save(f"{d}/{sys.argv[4]}/spike_clusters.npy", v["unit_index"])
    a = np.stack([v["sample_index"], v["unit_index"]]).astype("i8")
    b = np.stack([np.load(f"{d}/{ref}/spike_{k}.npy").astype("i8") for k in ("times", "clusters")])
    b = b[:, np.lexsort((b[1], b[0]))]
    same = a.shape == b.shape and bool((a == b).all())
    print(
        "RESULT",
        d,
        a.shape[1],
        b.shape[1],
        "identical" if same else "DIFFERENT",
        len(new.unit_ids),
        b[1].max() + 1,
        "units",
        f"{sec:.0f} s",
        flush=True,
    )
    if not same:
        A, B = (set(map(tuple, q.T.tolist())) for q in (a, b))
        print("in both", len(A & B), "times in both", len(np.intersect1d(a[0], b[0])))
