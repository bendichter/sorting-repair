"""Displacement-dependent templates: Gaussian-process fit of a translating field plus smooth non-translating deviation."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WORKERS = min(12, os.cpu_count() or 1)  # threads


def neighbors(geom, n=32):
    d = np.linalg.norm(geom[:, None] - geom[None], axis=-1)
    return np.argsort(d, axis=1, kind="stable")[:, : min(n, len(geom))]


def bin_stats(F, cl, db, K, D):
    """Sums of features by (unit, displacement bin). F (n,L,P)."""
    n, L, P = F.shape
    key = cl.astype("i8") * D + db
    N = np.bincount(key, minlength=K * D).reshape(K, D).astype("f4")
    o = np.argsort(key, kind="stable")
    S = np.zeros((K * D, L, P), "f4")
    ks = key[o]
    e = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]

    def f(a, b):
        S[ks[a]] = F[o[a:b]].astype("f4").sum(0)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda q: f(*q), [(a, b) for a, b in zip(e[:-1], e[1:]) if b > a]))
    return S.reshape(K, D, L, P), N


def fit(S, N, chans, geom, bins, grid, ls=20.0, rho=0.97, ld=10.0, mean_shrink=1.0, cap=4.0):
    """GP posterior mean on `grid` for every unit. Noise variance per feature is 1 (whitened data).
    No template gets a norm above `cap` times the norm of the mean waveform at the displacement of a typical spike."""
    K, D, L, P = S.shape
    out = np.zeros((K, len(grid), L, P), "f4")
    most = max(24, round(24 * D / 41))  # 24 of the 41 bins of the usual range

    def one(k):
        b = np.flatnonzero(N[k] > 0)
        if len(b) == 0:
            return
        if len(b) > most:  # keep the best sampled bins
            b = np.sort(b[np.argsort(-N[k, b])[:most]])
        p = geom[chans[k]].astype("f8")
        y = (S[k, b] / N[k, b][:, None, None]).astype("f8")
        ny = np.sqrt((y**2).sum((1, 2)))
        o = np.argsort(ny)
        top = cap * ny[o][np.searchsorted(np.cumsum(N[k, b][o]), N[k, b].sum() / 2)]
        far = ny > top + 3 * np.sqrt(L * P / N[k, b])  # a few contaminated spikes at a rare displacement
        if far.any():
            y[far] *= (top / ny[far])[:, None, None]
        s2 = max(1e-3, float(((y**2).sum((1, 2)) * N[k, b]).sum() / N[k, b].sum()) / (L * P)) * 4

        def kern(da, db):  # the values depend only on the difference of two displacements, and few differences occur
            dd, at = np.unique(da[:, None] - db[None], return_inverse=True)
            dd = dd[:, None, None]
            xy = p[None, :, None, 0] - p[None, None, :, 0]
            dy0 = p[None, :, None, 1] - p[None, None, :, 1]
            tr = np.exp(-(xy**2 + (dy0 + dd) ** 2) / (2 * ls**2))
            st = np.exp(-(xy**2 + dy0**2) / (2 * ls**2) - dd**2 / (2 * ld**2))
            q = (rho * tr + (1 - rho) * st)[at.reshape(len(da), len(db))]  # (da, db, L, L)
            return q.transpose(0, 2, 1, 3).reshape(len(da) * L, len(db) * L)

        d = bins[b].astype("f8")
        A = kern(d, d)
        A[np.diag_indices_from(A)] += np.repeat(1 / (N[k, b] * s2), L) + 1e-4
        g = grid.astype("f8")
        out[k] = (kern(g, d) @ np.linalg.solve(A, y.reshape(len(b) * L, P))).reshape(len(g), L, P)
        nr = np.sqrt((out[k].astype("f8") ** 2).sum((1, 2)))
        big = nr > top  # shapes that do not vary smoothly in space, such as artifacts, are extrapolated to huge values
        if big.any():
            out[k, big] *= (top / nr[big])[:, None, None].astype("f4")

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, range(K)))
    return out
