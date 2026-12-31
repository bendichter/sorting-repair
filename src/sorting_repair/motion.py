"""Probe motion: decentralized registration of depth-amplitude rasters."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d


class Motion:
    """disp[t_bin, node] in um, bins of `bin` samples, nodes at depth `z`."""

    def __init__(self, disp, z, bin, sub=1):
        self.disp, self.z, self.bin = np.asarray(disp, "f4"), np.asarray(z, "f4"), bin

    def at(self, st, depth):
        b = np.clip(np.asarray(st) // self.bin, 0, len(self.disp) - 1).astype(int)
        depth = np.broadcast_to(np.asarray(depth, "f4"), b.shape)
        if len(self.z) == 1:
            return self.disp[b, 0]
        x = np.clip(np.interp(depth, self.z, np.arange(len(self.z))), 0, len(self.z) - 1)
        j = np.minimum(x.astype(int), len(self.z) - 2)
        f = x - j
        return self.disp[b, j] * (1 - f) + self.disp[b, j + 1] * f


def sampled(motion, starts, lengths, fs, t0=None, bin_s=0.5):
    """A Motion from a Motion object of SpikeInterface, for segments that follow each other.
    t0: time of the first sample of each segment in seconds, on the clock of the motion.

    SpikeInterface subtracts its displacement from the depth of a spike. Here it is added, so the sign changes.
    The usual position at each depth, the median, becomes zero."""
    starts, lengths = np.asarray(starts)[: len(lengths)], np.asarray(lengths)
    n = int(starts[-1] + lengths[-1])
    bs = int(bin_s * fs)
    at = np.minimum((np.arange(int(np.ceil(n / bs))) + 0.5) * bs, n - 1)
    seg = np.searchsorted(starts, at, "right") - 1
    z = np.asarray(motion.spatial_bins_um, "f8")
    p = np.zeros((len(at), len(z)))
    for s in np.unique(seg):
        k = seg == s
        t = (at[k] - starts[s]) / fs + (0 if t0 is None else t0[s])
        for j in range(len(z)):
            p[k, j] = np.interp(t, motion.temporal_bins_s[s], motion.displacement[s][:, j])
    if not np.isfinite(p).all():
        raise ValueError("The motion has values that are not finite.")
    return Motion(np.median(p, 0) - p, z, bs)


def alignment(motion, st, depth, amp, rec, bin_s=2.0, win=250.0):
    """How well spikes line up after a correction: the mean similarity of the map of depths and sizes in one time bin to the
    maps of all other bins, in windows along the probe. At most 1."""
    bs = int(bin_s * rec.fs)
    T = int(np.ceil(rec.n / bs))
    y = depth + motion.at(st, depth)
    z0, z1 = depth.min(), depth.max()
    nz = int(z1 - z0) + 1
    la = np.log(amp)
    size = np.searchsorted(np.quantile(la, np.linspace(0, 1, 7)[1:-1]), la)
    k = (y >= z0) & (y <= z1)
    R = np.bincount(((st[k] // bs) * 6 + size[k]) * nz + (y[k] - z0).astype("i8"), minlength=T * 6 * nz)
    R = gaussian_filter1d(np.sqrt(R.astype("f4")).reshape(T, 6, nz), 2.5, axis=2)
    out = []
    for c in np.arange(min(win, nz) / 2, nz, win / 2):
        x = R[:, :, max(0, int(c - win / 2)) : int(c + win / 2)]
        x = (x - x.mean(2, keepdims=True)).reshape(T, -1)
        rest = x.sum(0) - x
        out.append((x * rest).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(rest, axis=1) + 1e-6))
    return float(np.mean(out))


def choose(st, depth, amp, rec, given=None, margin=0.01, far=40.0):
    """The motion with which spikes line up best. Returns it, its name, and the alignment of each candidate.

    "usual": pairs of time bins are compared up to 50 um apart. It cannot see a larger jump, and does not show that it failed.
    "wide": the movement of long parts of the probe is found first, up to 200 um, and then what it leaves over.
        Only for recordings in which these long parts move by more than `far`.
    "given": begins with a Motion measured by another method.
    One of the last two must be better than the usual one by `margin`."""
    bin_s = max(2.0, rec.n / rec.fs / 2000)  # at most 2,000 bins: the time for a solution grows with the third power
    first = estimate(st, depth, amp, rec, bin_s, max_disp=200.0, win=1000.0)
    starts = {"usual": None}
    if np.ptp(first.disp, axis=0).max() > far:
        starts["wide"] = first
    if given is not None:
        starts["given"] = given
    motions = {k: estimate(st, depth, amp, rec, bin_s, start=m) for k, m in starts.items()}
    if len(motions) == 1:
        return motions["usual"], "usual", {}
    score = {k: alignment(m, st, depth, amp, rec) for k, m in motions.items()}
    best = max(score, key=lambda k: score[k] - (margin if k != "usual" else 0))
    return motions[best], best, score


def estimate(
    st,
    depth,
    amp,
    rec,
    bin_s=2.0,
    dy=1.0,
    max_disp=50.0,
    win=250.0,
    smooth=1.0,
    sweeps=8,
    sd_nb=3.0,
    neff=5.0,
    start=None,
):
    """Cross-correlate every pair of time bins in overlapping depth windows, then solve for smooth motion.
    start: a Motion that is known already. Only the rest is estimated, and the result is the sum of both."""
    if start is not None:
        rest = estimate(
            st, depth + start.at(st, depth), amp, rec, bin_s, dy, max_disp, win, smooth, sweeps, sd_nb, neff
        )
        t = (np.arange(len(start.disp)) + 0.5) * start.bin
        both = np.stack([start.at(t, z) + rest.at(t, z) for z in rest.z], 1)
        mo = Motion(both - np.median(both, 0), rest.z, start.bin)
        mo.noise = rest.noise
        return mo
    bs = int(bin_s * rec.fs)
    T = int(np.ceil(rec.n / bs))
    z0, z1 = rec.geom[:, 1].min() - 40, rec.geom[:, 1].max() + 40
    if len(st) < max(T, 50) or T < 3:
        mo = Motion(np.zeros((T, 1)), [(z0 + z1) / 2], bs)
        mo.noise = np.zeros(1)
        return mo  # fewer than one spike per bin: motion cannot be measured
    nz = int(np.ceil((z1 - z0) / dy))
    na = 6
    la = np.log(amp)
    q = np.quantile(la, np.linspace(0, 1, na + 1)[1:-1])
    ab = np.searchsorted(q, la)
    R = np.zeros((T * na * nz), "f4")
    idx = ((st // bs) * na + ab) * nz + np.clip((depth - z0) / dy, 0, nz - 1).astype(int)
    R = np.bincount(idx.astype("i8"), minlength=len(R)).astype("f4").reshape(T, na, nz)
    R = gaussian_filter1d(np.sqrt(R), 2.5 / dy, axis=2)
    span = z1 - z0
    nw = max(1, int(round(span / (win * 0.8))))
    cen = z0 + span * (np.arange(nw) + 0.5) / nw
    zz = z0 + (np.arange(nz) + 0.5) * dy
    M = int(max_disp / dy)
    D, Cw = np.zeros((nw, T, T), "f4"), np.zeros((nw, T, T), "f4")
    for w in range(nw):
        x = R * np.exp(-((zz - cen[w]) ** 2) / (2 * (win / 2) ** 2))
        x = x - x.mean(2, keepdims=True)
        x = torch.tensor(x.astype("f4"), device=rec.dev)
        nf = nz + 2 * M
        X = torch.fft.rfft(x, n=nf, dim=2)
        nr = x.pow(2).sum((1, 2)).sqrt() + 1e-6
        for a in range(0, T, 32):
            cc = torch.stack(
                [torch.fft.irfft((X[t].conj()[None] * X).sum(1), n=nf, dim=1) for t in range(a, min(T, a + 32))]
            )
            cc = torch.cat([cc[..., -M:], cc[..., : M + 1]], -1) / (nr[a : a + 32, None, None] * nr[None, :, None])
            v, k = cc.max(-1)
            k0 = k.clamp(1, 2 * M - 1)
            g = lambda o: torch.gather(cc, 2, (k0 + o)[..., None])[..., 0]
            # A parabola fits only around a maximum inside the search range. A maximum at its end stays there.
            off = 0.5 * (g(-1) - g(1)) / (g(-1) - 2 * g(0) + g(1)).clamp(max=-1e-6)
            off = off.clamp(-0.5, 0.5) * (k == k0)
            D[w, a : a + 32] = ((k + off - M) * dy).cpu().numpy()
            Cw[w, a : a + 32] = v.cpu().numpy()  # raster(t2) shifted by D relative to t1
    # Windows are solved in turn. Each is weighted by how well its own pairwise shifts agree, and pulled toward its neighbors,
    # so windows with few spikes (probe tip, outside the brain) follow the rest of the probe and cannot wander off alone.
    # A neighbor with fewer spikes pulls less. Above the brain there can be only noise of some contacts, which never moves.
    many = np.array([np.exp(-((depth - c) ** 2) / (2 * (win / 2) ** 2)).sum() for c in cen])
    p = np.zeros((T, nw))
    ii, jj = np.triu_indices(T, 1)
    lap = np.diag(np.r_[1.0, 2 * np.ones(T - 2), 1.0]) - np.eye(T, k=1) - np.eye(T, k=-1)
    W0 = []
    for w in range(nw):
        c = Cw[w][ii, jj]
        W0.append(np.where(c > np.quantile(c, 0.3), np.maximum(c, 0) ** 3, 0))
    s2 = np.ones(nw)
    solved = np.zeros(nw, bool)
    for it in range(4 + sweeps):
        for w in range(nw):
            if not W0[w].any():
                continue  # no two bins of this window can be compared: it stays at zero
            y = D[w][ii, jj]
            wt = W0[w]
            if solved[w]:
                wt = wt / (1 + ((y - (p[jj, w] - p[ii, w])) / 3) ** 2)
            L = np.zeros((T, T))
            L[ii, jj] = -wt
            L += L.T
            L[np.diag_indices(T)] = -L.sum(1)
            m = wt.sum() / T
            rhs = np.bincount(jj, wt * y, T) - np.bincount(ii, wt * y, T)
            A = L + smooth * m * 0.05 * lap + 1e-4 * m * np.eye(T)
            if it >= 4 and nw > 1:  # m / s2 * neff is the precision per bin of this window's own evidence
                nb = [v for v in (w - 1, w + 1) if 0 <= v < nw]
                k = m * s2[w] / neff / sd_nb**2
                pull = np.minimum(1, many[nb] / max(many[w], 1e-6))
                A[np.diag_indices(T)] += k * pull.sum()
                rhs = rhs + k * p[:, nb] @ pull
            p[:, w] = np.linalg.solve(A, rhs)
            p[:, w] -= np.median(p[:, w])
            solved[w] = True
            r = np.abs(y - (p[jj, w] - p[ii, w]))
            s2[w] = (np.median(r[W0[w] > 0]) / 0.6745) ** 2 + 0.05
    # raster depth moves with the tissue; templates are sampled at y_c + disp, so displacement is minus the spike-depth shift
    mo = Motion(-p, cen, bs)
    mo.noise = np.sqrt(s2)
    return mo
