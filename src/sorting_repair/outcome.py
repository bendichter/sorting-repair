"""Comparison of the original units with the repaired ones, from spike times only."""

import numpy as np
from numba import njit
from scipy.stats import poisson


def apart(st, starts, fs):
    """Times st of segments that follow each other (starts: first sample of each, and the end), moved apart by one second for each
    segment. Spikes of different segments are then never close to each other."""
    return st + (np.searchsorted(starts, st, "right") - 1) * round(fs)


@njit(cache=True)
def repeats(st, cl, gn, dt):
    """st, cl sorted by unit and time. True for spikes less than dt samples from a better one of the same unit."""
    bad = np.zeros(len(st), np.bool_)
    last = 0
    for i in range(1, len(st)):
        if cl[i] == cl[last] and st[i] - st[last] < dt:
            if gn[i] > gn[last]:
                bad[last] = True
                last = i
            else:
                bad[i] = True
        else:
            last = i
    return bad


@njit(cache=True)
def _shared(a, ca, b, cb, Ka, Kb, dt):
    """(Ka, Kb): number of spikes of each unit in ca that have a spike of each unit in cb within dt samples. Times a and b sorted."""
    M = np.zeros((Ka, Kb), np.int64)
    lo = 0
    seen = np.full(Kb, -1)
    for i in range(len(a)):
        while lo < len(b) and b[lo] < a[i] - dt:
            lo += 1
        j = lo
        while j < len(b) and b[j] <= a[i] + dt:
            if seen[cb[j]] != i:
                seen[cb[j]] = i
                M[ca[i], cb[j]] += 1
            j += 1
    return M


def compare(st0, cl0, st1, cl1, K0, K1, dt):
    """What became of each original unit (times sorted). Returns a list with (result, new unit or -1, share of its spikes there, share of
    that unit's spikes that it explains) for each, and the shares (K0, K1) of each new unit's spikes that each original unit explains. Results:
    split: two or more new units, each with a fifth of its spikes or more, come mostly from it. merged: most of its spikes are in one new
    unit, together with most spikes of another original unit. kept: as merged, without another original unit. left out: no new unit has a
    fifth of its spikes. changed: anything else."""
    if not K1:
        return [("left out", -1, 0.0, 0.0)] * K0, np.zeros((K0, 0))
    A = _shared(st0, cl0, st1, cl1, K0, K1, dt) / np.maximum(np.bincount(cl0, minlength=K0), 1)[:, None]
    B = _shared(st1, cl1, st0, cl0, K1, K0, dt).T / np.maximum(np.bincount(cl1, minlength=K1), 1)[None]
    main = B.argmax(0)
    out = []
    for k in range(K0):
        j = int(A[k].argmax())
        a = A[k, j]
        q = (
            "split"
            if ((A[k] >= 0.2) & (main == k)).sum() > 1
            else ("merged" if (A[:, j] >= 0.5).sum() > 1 else "kept")
            if a >= 0.5
            else "left out"
            if a < 0.2
            else "changed"
        )
        out.append((q, j, float(a), float(B[k, j])))
    return out, B


@njit(cache=True)
def _lags(t, near, far):
    """Pairs of spikes of one train (sorted) with a lag in [near[0], near[1]) and in [far[0], far[1])."""
    n = m = 0
    lo = 0
    for i in range(len(t)):
        while t[i] - t[lo] >= far[1]:
            lo += 1
        for j in range(lo, i):
            d = t[i] - t[j]
            n += near[0] <= d < near[1]
            m += far[0] <= d < far[1]
    return n, m


def one_neuron(t, fs):
    """Whether the spike times t (sorted) prove a refractory period: lags of 0.5 to 2 ms are five times rarer than by chance (from lags of 25 to 100 ms), and too rare for a coincidence."""
    ms = fs / 1000
    n, m = _lags(t, (0.5 * ms, 2 * ms), (25 * ms, 100 * ms))
    e = m * 1.5 / 75
    return n < 0.2 * e and poisson.cdf(n, e) < 0.001


def lost(st0, cl0, st1, cl1, K0, K1, fs, min_spikes=40):
    """Original units (times sorted) that are missing in the new result although their spike times show that they are neurons.
    No new unit may have a fifth of their spikes within 1 ms, so that parts of a larger spike do not count."""
    A = _shared(st0, cl0, st1, cl1, K0, K1, round(0.001 * fs)) if K1 else np.zeros((K0, 1))
    n = np.bincount(cl0, minlength=K0)
    return np.array(
        [k for k in range(K0) if n[k] >= min_spikes and A[k].max() < 0.2 * n[k] and one_neuron(st0[cl0 == k], fs)], int
    )
