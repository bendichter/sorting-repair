"""known_neurons.py: repairs the results of the comparison with SpikeInterface's automatic merging with this package, and scores them.
Recordings and settings come from clean_wt/bench/results/si_merge.json. Writes <recording>/repair_pkg/<setting>/result.json."""

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import spikeinterface.core as sc
from probeinterface import Probe

from sorting_repair import repair_sorting

B = os.environ.get(
    "SPIKESORT_BENCH", "/Volumes/Data/spikesort-bench/"
)  # recordings and benchmark code, not in this repository
sys.path[:0] = [B + "clean_wt/bench", B + "clean_wt"]
from clean_one import strict


def runs():
    for g in json.load(open(B + "clean_wt/bench/results/si_merge.json")):
        m = g["group"].startswith("MEArec")
        folders = ["mearec_v1"] if m else ["abl"] if g["group"] == "simulations" else ["abl_hyb", "abl_hyb2"]
        for r in g["recordings"]:
            (d,) = [d for f in folders for d in glob.glob(f"{B}{f}/{r}")]
            yield g["group"], g["setting"], d


def version():
    """Commit of this package, with "+" if files were changed since."""
    git = lambda *a: subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), *a], capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    return git("rev-parse", "HEAD") + ("+" if git("status", "--porcelain", "--", "../src") else "")


if __name__ == "__main__":
    code = version()
    for group, s, d in runs():
        old = json.load(open(f"{d}/clean/{s}/result.json"))
        out = f"{d}/repair_pkg/{s}"
        if os.path.exists(out + "/result.json") and not code.endswith("+"):
            if json.load(open(out + "/result.json")).get("code") == code:
                continue  # results of other versions are made again
        z = np.load(d + "/gt.npz")
        g = z["geom"]
        n = len(z["snr"]) if "snr" in z else int(z["cl"].max()) + 1
        p = Probe(ndim=2, si_units="um")
        p.set_contacts(positions=g)
        p.set_device_channel_indices(np.arange(len(g)))
        rec = sc.BinaryRecordingExtractor(d + "/data.bin", 30000.0, "int16", 385 if len(g) in (383, 384) else len(g))
        if rec.get_num_channels() != len(g):
            rec = rec.select_channels(rec.channel_ids[: len(g)])
        rec = rec.set_probe(p) or rec
        st, cl = (np.load(f"{d}/{old['source']}/spike_{k}.npy").ravel().astype("i8") for k in ("times", "clusters"))
        t = time.time()
        new = repair_sorting(sc.NumpySorting.from_samples_and_labels([st], [cl], 30000.0), rec)
        t = time.time() - t
        v = new.to_spike_vector()
        os.makedirs(out, exist_ok=True)
        np.save(out + "/spike_times.npy", v["sample_index"])
        np.save(out + "/spike_clusters.npy", v["unit_index"])
        r = {"code": code, "group": group, "setting": s, "source": old["source"], "seconds": round(t, 1), "units_after": len(new.unit_ids)}
        for k, a, b in (("before", st, cl), ("after", v["sample_index"].astype("i8"), v["unit_index"].astype("i8"))):
            r[k] = {"score": [float(x) for x in strict(z, a, b, n)[0]]}
        assert len(r["before"]["score"]) == len(old["before"]["score"])
        same = np.allclose(r["before"]["score"], old["before"]["score"], atol=6e-5)  # the old ones are rounded
        assert same, "the original result scores differently now"
        json.dump(r, open(out + "/result.json", "w"))
        f = [sum(x >= 0.8 for x in q["score"]) for q in (r["before"], old["after"], r["after"])]
        print(
            "RESULT",
            group,
            s,
            os.path.basename(d),
            "found: original, earlier version, package",
            *f,
            f"of {n}, {t:.0f} s",
            flush=True,
        )
