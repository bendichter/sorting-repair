"""demo.py <folder>: draws the two pictures of ALGORITHM.md that show a real repair: docs/replay.svg and docs/split-merge.svg.
The first run records the steps of the repair in <folder>/steps.pkl. The recording and the scoring code are not in this repository."""

import collections
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
from figures import BLUE, GRAY, GREEN, INK, LINE, ORANGE, SOFT, Svg

from sorting_repair import cluster as Cl
from sorting_repair.repairer import GRID

B = os.environ.get("SPIKESORT_BENCH", "/Volumes/Data/spikesort-bench/")
D = B + "mearec_v1/bumps_10"  # MEArec, sudden steps of the probe, 10 uV of noise, 64 neurons, 64 channels, 10 minutes
SHOWN = (1, 4, 21, 45, 63, 57)  # true neurons A to F
STEPS = {
    "start": "Kilosort4's result",
    "match 1": "Match: find the spikes again",
    "split 1": "Split: separate mixed neurons",
    "merge 1": "Merge: join divided neurons",
    "final": "After five rounds and the final steps",
}


def record():
    """Runs the repair, and notes after every step the unit of each true spike and the score of each neuron."""
    import spikeinterface.core as sc
    from probeinterface import Probe

    from sorting_repair import repair_sorting
    from sorting_repair.repairer import Repairer

    sys.path[:0] = [B + "clean_wt/bench", B + "clean_wt"]
    from clean_one import strict
    from score import _coinc

    z = np.load(D + "/gt.npz")
    o = np.argsort(z["st"], kind="stable")
    s0, c0 = z["st"][o].astype("i8"), z["cl"][o].astype("i8")
    n, N, out, saved, turn = int(c0.max()) + 1, np.bincount(c0), {}, {}, [0]

    def note(name, st, cl):
        o = np.argsort(st, kind="stable")
        a, b = st[o].astype("i8"), cl[o].astype("i8")
        M = _coinc(s0, c0, a, b, n, int(b.max()) + 1, 12)
        unit, best = np.full(len(s0), -1), np.full(len(s0), -1)
        lo, hi = np.searchsorted(a, s0 - 12), np.searchsorted(a, s0 + 12, "right")
        for i in range(len(s0)):
            for j in range(lo[i], hi[i]):
                m = M[c0[i], b[j]]
                if m > best[i] and m > 0.02 * N[c0[i]]:
                    best[i], unit[i] = m, b[j]
        out[name] = unit, strict(z, a, b, n)[0], len(np.unique(b))

    def save(name, s, r):
        every = np.arange(len(r["st"]))
        saved[name] = dict(TT=s.TT.copy(), pk=s.pk.copy(), chans=s.chans, W=np.asarray(s.W), min_spikes=s.min_spikes)
        saved[name].update({k: np.array(r[k][every]) for k in ("st", "cl", "d", "F")})

    real = {k: getattr(Repairer, k) for k in ("match", "split", "merge_all")}

    def match(s, *a, **k):
        turn[0] += 1
        r = real["match"](s, *a, **k)
        note(f"match {turn[0]}", r["st"], r["cl"])
        return r

    def split(s, r, **k):
        if turn[0] == 1:
            save("split", s, r)
        x = real["split"](s, r, **k)
        note(f"split {turn[0]}", r["st"], r["cl"])
        if turn[0] == 1:
            save("merge", s, r)
        return x

    def merge_all(s, r, **k):
        x = real["merge_all"](s, r, **k)
        note(f"merge {turn[0]}", r["st"], r["cl"])
        return x

    p = Probe(ndim=2, si_units="um")
    p.set_contacts(positions=z["geom"])
    p.set_device_channel_indices(np.arange(len(z["geom"])))
    rec = sc.BinaryRecordingExtractor(D + "/data.bin", 30000.0, "int16", len(z["geom"]))
    rec = rec.set_probe(p) or rec
    st, cl = (np.load(f"{D}/ks4_nb5/spike_{k}.npy").ravel().astype("i8") for k in ("times", "clusters"))
    note("start", st, cl)
    Repairer.match, Repairer.split, Repairer.merge_all = match, split, merge_all
    v = repair_sorting(
        sc.NumpySorting.from_samples_and_labels([st], [cl], 30000.0), rec, verbose=True
    ).to_spike_vector()
    for k, f in real.items():
        setattr(Repairer, k, f)
    note("final", v["sample_index"], v["unit_index"])
    return dict(s0=s0, c0=c0, geom=z["geom"], out=out, saved=saved)


def depths(s0, c0, geom):
    """Measured depth of each spike of the shown neurons: the center of its amplitudes on the 14 channels nearest to its largest."""
    x = np.memmap(D + "/data.bin", "int16", "r").reshape(-1, len(geom))
    sos = butter(3, [300, 6000], "band", fs=30000, output="sos")
    z = np.zeros(len(s0))
    for u in SHOWN:
        j = np.flatnonzero((c0 == u) & (s0 > 200) & (s0 < len(x) - 200))
        w = np.array(x[s0[j][:, None] + np.arange(-60, 61)], "f4")
        p = np.ptp(sosfiltfilt(sos, w - np.median(w, 2, keepdims=True), axis=1)[:, 35:95], 1)
        near = np.argsort(np.hypot(*(geom - geom[p.mean(0).argmax()]).T))[:14]
        q = np.maximum(p[:, near] - np.median(p, 1)[:, None] * 1.1, 0) ** 2
        z[j] = (q * geom[near, 1]).sum(1) / np.maximum(q.sum(1), 1e-9)
    return z


def replay(R, path, seconds=20):
    """The spikes of six neurons, colored by the unit that holds them after each step."""
    s0, c0, out = R["s0"], R["c0"], R["out"]
    z, N, rng = depths(s0, c0, R["geom"]), np.bincount(c0), np.random.default_rng(1)
    W, H, X0, X1 = 880, 516, 104, 742
    at = [0, 25, 40, 55, 72, 100]  # percent of the cycle at which each step starts
    css = ["path.d{fill:none;stroke-width:4.2;stroke-linecap:round}"]

    def cycle(name, prop, v):
        k = "".join(f"{at[i]}%,{at[i + 1] - 0.01 if i < 4 else 100}%{{{prop}:{x}}}" for i, x in enumerate(v))
        css.append(f"@keyframes {name}{{{k}}}.{name}{{{prop}:{v[-1]};animation:{name} {seconds}s step-end infinite}}")

    for i in range(5):
        cycle(f"t{i}", "opacity", [int(i == j) for j in range(5)])
    s = Svg(W, H, "Spikes of six neurons, colored by unit, after each step of the repair of a Kilosort4 result")
    for i, (k, title) in enumerate(STEPS.items()):
        s.text(20, 34, title, 18, INK, 600, "start", f' class="t{i}"')
        s.text(W - 20, 34, f"{(out[k][1] >= 0.8).sum()} of 64 neurons found", 18, INK, 600, "end", f' class="t{i}"')
    x = 20
    for color, t in (
        (BLUE, "main unit"),
        (ORANGE, "another unit"),
        (GREEN, "unit mixed with another neuron"),
        (GRAY, "in none of its units"),
    ):
        s.add(f'<circle cx="{x + 5}" cy="57" r="5" fill="{color}"/>')
        s.text(x + 15, 62, t, 13, SOFT)
        x += 41 + 7 * len(t)
    names = {}
    for i, u in enumerate(SHOWN):
        y, j = 78 + i * 68, np.flatnonzero(c0 == u)
        pick = np.sort(rng.choice(len(j), 420, False))
        colors = []
        for k in STEPS:
            unit = out[k][0]
            mine = unit[j]
            v, n = np.unique(mine[mine >= 0], return_counts=True)
            order = v[np.argsort(-n, kind="stable")]
            look = {-1: GRAY}
            for r, q in enumerate(order):
                inside = c0[unit == q]
                others = (inside != u).sum()
                mixed = others > 0.2 * len(inside) and others > 0.05 * N[u]
                look[q] = GREEN if mixed else ORANGE if r else BLUE
            colors.append([look[q] for q in mine[pick]])
        dots = collections.defaultdict(list)
        depth = np.clip(z[j] - np.median(z[j]), -28, 28)[pick]
        for t, d, *c in zip(s0[j][pick] / 18e6, depth, *colors):
            dots[tuple(c)].append(f"M{X0 + (X1 - X0) * t:.0f} {y + 34 - d:.0f}h0")
        s.add(f'<path d="M20 {y}H{W - 20}" stroke="{LINE}"/>')
        s.text(20, y + 39, f"Neuron {'ABCDEF'[i]}", 14)
        for c, p in sorted(dots.items(), key=lambda q: -q[0].count(GRAY)):
            if c not in names:
                names[c] = f"c{len(names)}"
                cycle(names[c], "stroke", c)
            s.add(f'<path class="d {names[c]}" d="{"".join(p)}"/>')
        for k, q in enumerate(STEPS):
            s.text(W - 20, y + 39, f"score {max(0, out[q][1][u]):.2f}", 13, SOFT, 400, "end", f' class="t{k}"')
    s.text(X0, H - 14, "0 min", 13, SOFT)
    s.text((X0 + X1) / 2, H - 14, "Time in a simulated recording with a moving probe", 13, SOFT, 400, "middle")
    s.text(X1, H - 14, "10 min", 13, SOFT, 400, "end")
    css.append("@media(prefers-reduced-motion:reduce){*{animation:none!important}}")
    s.o[0] = s.o[0].replace("<style></style>", f"<style>{''.join(css)}</style>")
    s.save(path)


def split_axis(r, k):
    """The two largest parts of unit k found by the split, along the direction that separates them best."""
    j = np.flatnonzero(r["cl"] == k)
    T = r["TT"][k]
    c = np.sort(np.argsort(-(T[len(GRID) // 2] ** 2).sum(1))[:16])
    g = np.clip(np.round(r["d"][j] - GRID[0]), 0, len(GRID) - 1).astype(int)
    E = (r["F"][j][:, c].astype("f4") - T[g][:, c]).reshape(len(j), -1)
    part = Cl.split_unit(E, r["st"][j], np.random.default_rng(k), min_n=r["min_spikes"])
    a, b = np.argsort(-np.bincount(part))[:2]
    return Cl.lda(E[part == a], E[part == b])


def merge_axis(r, k, j):
    """The spikes of units k and j along the difference of their templates, as in Repairer.merge without a time shift."""
    row = np.full(len(r["chans"]), -1)
    row[r["chans"][r["pk"][k]]] = np.arange(r["chans"].shape[1])
    m = row[r["chans"][r["pk"][j]]]
    b = np.flatnonzero(m >= 0)
    a, out = m[b], []
    for u, c in ((k, a), (j, b)):
        s = np.flatnonzero(r["cl"] == u)
        g = np.clip(np.round(r["d"][s] - GRID[0]), 0, len(GRID) - 1).astype(int)
        P, Q = r["TT"][k][g][:, a], r["TT"][j][g][:, b]
        w = P - Q
        out.append(((r["F"][s][:, c].astype("f4") - (P + Q) / 2) * w).sum((1, 2)) / np.sqrt((w**2).sum((1, 2)) + 1e-9))
    return out


def lags(a, b, edges):
    """Number of spikes of b at each lag from the spikes of a."""
    a, b = np.sort(a), np.sort(b)
    return np.diff([np.searchsorted(b, a + e).sum() for e in edges])


def tests(R, path):
    """Real examples of the tests that decide about splits and merges, all from the first round."""
    before, after = R["saved"]["split"], R["saved"]["merge"]

    def units(step, u):  # units with spikes of true neuron u, largest share first
        q = R["out"][step][0][R["c0"] == u]
        return np.argsort(-np.bincount(q[q >= 0]))

    b, c, d = SHOWN[1], SHOWN[3], SHOWN[2]
    C, F = units("split 1", c)[0], units("split 1", d)[0]  # C was the mixed unit, and keeps its number in the split
    pieces = units("split 1", b)[[0, 3]]
    other = units("split 1", 59)[:2]  # a neuron whose units have enough spikes for a test of their times
    s = Svg(
        1000,
        372,
        "Three panels. The spikes of a mixed unit form two peaks, so it is divided. The spikes of two units of one neuron form one "
        "peak, so they are joined. The spike times of two units of one neuron never fall within 1.5 ms of each other, and those of "
        "two different neurons do.",
    )
    panels = (
        (20, "Split: two peaks", "One unit holds neurons C and D.", split_axis(before, C), (BLUE, GREEN)),
        (350, "Merge: one peak", "Two units hold parts of neuron B.", merge_axis(after, *pieces), (BLUE, ORANGE)),
    )
    for x, title, sub, (p, q), colors in panels:
        s.text(x, 34, title, 17, INK, 600)
        s.text(x, 57, sub, 14, SOFT)
        lo, hi = np.percentile(np.r_[p, q], [0.3, 99.7])
        e = np.linspace(lo, hi, 30)
        h = [np.histogram(v, e)[0] for v in (p, q)]
        k, w, base = 210 / (h[0] + h[1]).max(), 290 / 29, 305
        for i in range(29):
            y = base
            for v, color in zip(h, colors):
                if v[i]:
                    s.add(
                        f'<rect x="{x + i * w:.1f}" y="{y - v[i] * k:.1f}" width="{w - 1:.1f}" height="{v[i] * k:.1f}" fill="{color}"/>'
                    )
                y -= v[i] * k
        s.add(f'<path d="M{x} {base}H{x + 290}" stroke="{INK}" stroke-width="1.5"/>')
    s.text(20, 326, ["Spikes along the direction that separates", "the two groups best"], 13, SOFT)
    s.text(350, 326, ["Spikes along the difference between", "the two templates"], 13, SOFT)
    x, ms = 680, np.arange(-31.5, 32, 3)
    s.text(x, 34, "Times: a gap at zero", 17, INK, 600)
    s.text(x, 57, "Spikes of one unit around those of another", 14, SOFT)
    for base, (j, k), color, t in (
        (174, other, BLUE, "Two units, one neuron: a gap"),
        (305, (C, F), GRAY, "Neurons C and D: no gap"),
    ):
        h = lags(*(after["st"][after["cl"] == u] for u in (j, k)), ms * 30)
        s.text(x, base - 88, t, 13, INK)
        for i, v in enumerate(h):
            y = v * 76 / h.max()
            s.add(
                f'<rect x="{x + i * 300 / 21:.1f}" y="{base - y:.1f}" width="{300 / 21 - 1.5:.1f}" height="{y:.1f}" fill="{color}"/>'
            )
        s.add(f'<path d="M{x} {base}H{x + 300}" stroke="{INK}" stroke-width="1.5"/>')
        print(t, h.tolist())
    for v, t, anchor in ((0, "\u221230 ms", "start"), (150, "0 ms", "middle"), (300, "30 ms", "end")):
        s.text(x + v, 326, t, 13, SOFT, 400, anchor)
    s.save(path)
    print("units", C, F, pieces, other, [Cl.valley(np.concatenate(q[3]))[0] for q in panels])


if __name__ == "__main__":
    f = Path(sys.argv[1]) / "steps.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(record()))
    R = pickle.loads(f.read_bytes())
    replay(R, ROOT / "docs/replay.svg")
    tests(R, ROOT / "docs/split-merge.svg")
    print({k: (int((v[1] >= 0.8).sum()), v[2]) for k, v in R["out"].items()})
