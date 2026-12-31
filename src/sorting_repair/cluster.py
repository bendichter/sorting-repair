"""Clustering primitives: calibrated bimodality tests, refractory cross-correlogram tests, over-cluster + merge."""

import numpy as np
from numba import njit


def valley(x, bw=0.35, step=0.15):
    """Depth of the deepest valley in the density of x (units of noise sd): 0 unimodal, 1 fully separated.
    Valleys shallower than counting noise do not count."""
    return _valley(np.asarray(x, "f8"), bw, step)


# The functions below are compiled, and release Python's lock. With numpy calls instead, threads spend their time waiting for each other.


@njit(cache=True, nogil=True)
def _valley(x, bw, step):
    n = len(x)
    if n < 10:
        return 0.0, 0.0
    lo, hi = np.percentile(x, np.array([0.1, 99.9]))
    bw = max(bw, 0.9 * min(x.std(), 3.0) * n**-0.2 * 0.8)
    start = lo - 4 * bw
    m = int(np.ceil((hi + 4 * bw + step - start) / step)) - 1  # number of bins
    if m < 5:
        return 0.0, 0.0
    f = np.zeros(m)
    for v in x:
        i = int(np.floor((v - start) / step))
        if 0 <= i < m:
            f[i] += 1
    sd = bw / step  # smoothed with a Gaussian kernel, reflected at the ends
    q = int(4 * sd + 0.5)
    k = np.exp(-0.5 * (np.arange(-q, q + 1) / sd) ** 2)
    k /= k.sum()
    h = np.zeros(m)
    for i in range(m):
        if f[i]:
            for j in range(-q, q + 1):
                u = i + j
                if 0 <= u < m:
                    h[u] += f[i] * k[j + q]
    # the ends are 4 bw away from almost all values, so what a reflection adds there is found directly
    for i in range(min(q, m)):
        for e, u in ((i, -1 - i), (m - 1 - i, m + i)):
            if f[e]:
                for j in range(-q, q + 1):
                    if 0 <= u + j < m:
                        h[u + j] += f[e] * k[j + q]
    R = np.empty(m)
    top = 0.0
    for i in range(m - 1, -1, -1):
        top = max(top, h[i])
        R[i] = top
    neff = 2 * np.sqrt(np.pi) * bw / step  # counts pooled by the kernel
    best, at, top = -np.inf, 0, 0.0
    for i in range(m):
        top = max(top, h[i])
        w = min(top, R[i])
        v = (w - h[i] - 2.0 * np.sqrt(max(w, h[i]) / neff + 1e-9)) / max(w, 1e-9)
        if v > best:
            best, at = v, i
    return max(0.0, best), start + (at + 0.5) * step


@njit(cache=True, nogil=True)
def _ccg(a, b, dead, near, w0, w1):
    n0 = n1 = 0
    lo = 0
    for i in range(len(a)):
        while lo < len(b) and b[lo] < a[i] - w1:
            lo += 1
        j = lo
        while j < len(b) and b[j] <= a[i] + w1:
            d = abs(b[j] - a[i])
            if d <= near:
                n0 += d > dead
            elif d >= w0:
                n1 += 1
            j += 1
    return n0, n1


SAME = 0.4  # ms: two spikes this close in units of the same neuron are one spike, found twice


def refractory(a, b, fs, near=1.5, dead=SAME, w0=20.0, w1=100.0):
    """(ratio of central to shoulder rate, expected central count) for two sorted spike trains. Windows in ms.
    Lags of up to `dead` are left out. A spike can be found twice, once by each of two units of the same neuron, and this says nothing about refractoriness."""
    near, dead, w0, w1 = (round(t * fs / 1000) for t in (near, dead, w0, w1))
    n0, n1 = _ccg(a, b, dead, near, w0, w1)
    exp = n1 / (2 * (w1 - w0)) * 2 * (near - dead)
    return n0 / max(exp, 1e-9), exp


@njit(cache=True, nogil=True)
def _moments(x):
    """Mean (d) and covariance (d, d) of x (n, d)."""
    n, d = x.shape
    m = np.zeros(d)
    for i in range(n):
        for a in range(d):
            m[a] += x[i, a]
    m /= n
    C = np.zeros((d, d))
    v = np.empty(d)
    for i in range(n):
        for a in range(d):
            v[a] = x[i, a] - m[a]
        for a in range(d):
            for b in range(a + 1):
                C[a, b] += v[a] * v[b]
    for a in range(d):
        for b in range(a + 1):
            C[a, b] /= max(n - 1, 1)
            C[b, a] = C[a, b]
    return m, C


@njit(cache=True, nogil=True)
def _lda(x, y, ridge):
    nx, ny, d = len(x), len(y), x.shape[1]
    mx, Cx = _moments(x)
    my, Cy = _moments(y)
    C = (Cx * nx + Cy * ny) / (nx + ny) if nx > 3 and ny > 3 else np.eye(d)
    w = np.linalg.solve(C + ridge * np.eye(d) * np.trace(C) / d, mx - my)
    q = 0.0
    for a in range(d):
        for b in range(d):
            q += w[a] * C[a, b] * w[b]
    w /= np.sqrt(q) + 1e-9
    out = np.zeros(nx + ny)
    for i in range(nx):
        for a in range(d):
            out[i] += x[i, a] * w[a]
    for i in range(ny):
        for a in range(d):
            out[nx + i] += y[i, a] * w[a]
    return out


def lda(x, y, ridge=0.5):
    """Direction separating two groups, scaled so pooled within-group sd is ~1. Returns projections."""
    q = _lda(np.ascontiguousarray(x), np.ascontiguousarray(y), ridge)
    return q[: len(x)], q[len(x) :]


@njit(cache=True, nogil=True)
def _separation(x, y, ridge):
    return _valley(_lda(x, y, ridge), 0.35, 0.15)[0]


def pair_valley(A, B, cap=3000, local=4, rng=None, ridge=0.5):
    """Valley between two clusters. When one is much larger, only its points nearest to the small one are compared:
    a small dense group at the flank of a huge cloud is invisible in the full histogram."""
    rng = rng or np.random.default_rng(0)
    if len(A) > len(B):
        A, B = B, A
    if len(A) > cap:
        B = B[rng.choice(len(B), max(30, int(len(B) * cap / len(A))), False)]
        A = A[rng.choice(len(A), cap, False)]
    if len(B) > local * len(A):
        m = A.mean(0)
        B = B[np.argpartition(((B - m) ** 2).sum(1), local * len(A) - 1)[: local * len(A)]]
    return _separation(np.ascontiguousarray(A), np.ascontiguousarray(B), ridge)


def merge_unimodal(X, lab, thr=0.25, cap=3000, rng=None, n_try=6, local=10**9, ridge=0.5):
    """Agglomerate clusters whose union is unimodal along their discriminating direction."""
    rng = rng or np.random.default_rng(0)
    lab = np.unique(lab, return_inverse=True)[1]
    uid = list(range(lab.max() + 1))  # a cluster keeps its number until it changes, so that pairs are compared once
    cache = {}
    while lab.max() > 0:
        K = lab.max() + 1
        n = np.bincount(lab)
        mu = np.stack([np.bincount(lab, X[:, d], K) for d in range(X.shape[1])], 1) / n[:, None]
        idx = [np.flatnonzero(lab == k) for k in range(K)]
        D = np.stack([np.linalg.norm(m - mu, axis=1) for m in mu])
        np.fill_diagonal(D, np.inf)
        best = (thr, None)
        cand = {tuple(sorted((k, j))) for k in range(K) for j in np.argsort(D[k])[:n_try] if j != k}
        for a, b in sorted(cand, key=lambda q: D[q]):
            key = (uid[a], uid[b])
            if key not in cache:
                cache[key] = pair_valley(X[idx[a]], X[idx[b]], cap, local, rng, ridge)
            if cache[key] < best[0]:
                best = (cache[key], (a, b))
                if cache[key] == 0:
                    break
        if best[1] is None:
            break
        a, b = best[1]
        lab[lab == b] = a
        new = max(uid) + 1
        uid = [new if i == a else u for i, u in enumerate(uid) if i != b]
        lab = np.unique(lab, return_inverse=True)[1]
    return lab


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _lloyd(X, c, it):
    """Rounds of k-means from the centers c (k, d). Returns the group of each row of X (n, d)."""
    n, d = X.shape
    k = len(c)
    lab = np.zeros(n, np.int64)
    c2, num = np.empty(k, X.dtype), np.empty(k, np.int64)
    for _ in range(it):
        for j in range(k):
            c2[j] = (c[j] ** 2).sum()
        new = np.zeros((k, d))
        num[:] = 0
        for i in range(n):
            best, at = np.inf, 0
            for j in range(k):
                v = c2[j]
                for a in range(d):
                    v -= 2 * X[i, a] * c[j, a]
                if v < best:
                    best, at = v, j
            lab[i] = at
            num[at] += 1
            for a in range(d):
                new[at, a] += X[i, a]
        for j in range(k):
            if num[j]:
                c[j] = new[j] / num[j]
    return lab


def kmeans(X, k, rng, it=15):
    c = X[rng.integers(len(X))][None]
    d = ((X - c[0]) ** 2).sum(1)
    for _ in range(k - 1):
        j = rng.choice(len(X), p=d / d.sum())
        c = np.vstack([c, X[j]])
        d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    return _lloyd(np.ascontiguousarray(X), c, it)


def split_unit(E, st, rng, max_n=12000, min_n=40, k=8, thr=0.3):
    """E: residual features (n,d) whose noise covariance is identity. Returns labels or None if no structure above noise."""
    n, d = E.shape
    if n < 2 * min_n:
        return None
    sub = np.arange(n) if n <= max_n else np.sort(rng.choice(n, max_n, False))
    X = E[sub].astype("f4")
    mu = X.mean(0)
    X = X - mu
    r = np.linalg.norm(X, axis=1)
    ok = r < np.median(r) * 2.0
    w, V = np.linalg.eigh(X[ok].T @ X[ok] / ok.sum())
    w, V = w[::-1], V[:, ::-1]
    base = np.median(w)
    edge = base * (1 + np.sqrt(d / ok.sum())) ** 2 * 1.08
    q = min(8, int((w > edge).sum()))
    if q == 0:
        return None
    Z = X @ V[:, :q]
    lab = merge_unimodal(Z, kmeans(Z, min(k, max(2, len(Z) // min_n)), rng), thr=thr, rng=rng)
    c = np.bincount(lab)
    if (c >= min_n * len(sub) / n * 0.5).sum() < 2:
        return None
    if len(sub) < n:  # assign everything by class means
        m = np.stack([Z[lab == i].mean(0) for i in range(len(c))])
        A = (E.astype("f4") - mu) @ V[:, :q]
        lab = ((m**2).sum(1) - 2 * A @ m.T).argmin(1)
    return lab
