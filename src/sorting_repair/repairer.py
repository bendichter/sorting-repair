"""The steps of the repair: templates for the given units, then rounds of matching, splitting, merging and motion."""

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit
from scipy.special import pdtr, pdtrc
from scipy.stats import poisson

from . import cluster as Cl
from . import detect as Dt
from . import motion as Mo
from . import templates as Tp
from .match import Matcher, Spilled
from .preprocess import temporal
from .templates import WORKERS

BINS = np.arange(-40, 41, 2.0)  # displacements at which spikes are averaged, in um
GRID = np.arange(-40, 40.5, 1.0)  # displacements at which every unit has a template, in um
WIDEST = 100  # both cover up to this if the probe moves farther than usual. The channels of a template reach about 160 um to each side on a Neuropixels probe


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _pair_job(k, TG, ch, z, nrg, occ, n, SH, max_d, nc):
    """Candidate merges of unit k with later units: rows of (distance, k, j, shift, shape similarity, close, size).
    TG: templates (K, displacements, L, P). SH (shifts, P, P): coefficients of shifted waveforms, for shifts from -(len(SH) // 2)."""
    K, G, L, P = TG.shape
    c0, half = G // 2, len(SH) // 2
    out = []
    if not n[k]:
        return out
    inv = np.full(nc, -1)
    inv[ch[k]] = np.arange(L)
    a, b = np.empty(L, np.int64), np.empty(L, np.int64)
    ek, ej, w = np.empty(G), np.empty(G), np.empty(G)
    Hg = np.empty((G, P, P))
    for j in range(k + 1, K):
        if not n[j] or np.abs(z[k] - z[j]) > 220:
            continue
        m = 0
        for i in range(L):
            if inv[ch[j, i]] >= 0:
                a[m], b[m] = inv[ch[j, i]], i
                m += 1
        if m < min(8, L):
            continue
        for g in range(G):
            x = y = 0.0
            for i in range(m):
                for q in range(P):
                    x += TG[k, g, a[i], q] ** 2
                    y += TG[j, g, b[i], q] ** 2
            ek[g], ej[g] = x, y
        if min(ek[c0] / nrg[k, c0] ** 2, ej[c0] / nrg[j, c0] ** 2) < 0.5:
            continue  # what they share is only a small part of one of them
        Hg[:] = 0
        for g in range(G):
            ek[g] += 1e-6
            ej[g] += 1e-6
            w[g] = np.sqrt(occ[k, g] * occ[j, g])
            for i in range(m):
                for p in range(P):
                    v = TG[j, g, b[i], p]
                    for q in range(P):
                        Hg[g, p, q] += v * TG[k, g, a[i], q]
        w /= w.sum()
        nk, nj = (w * ek).sum(), (w * ej).sum()
        nm = np.sqrt(min(nk, nj))
        mx = max(max_d, 0.42 * nm)  # compare where both were observed
        D, q, co, qc = np.inf, 0, -np.inf, 0
        for u in range(len(SH)):
            e, c = 0.0, -np.inf
            for g in range(G):
                h = (Hg[g] * SH[u]).sum()
                e += w[g] * h
                c = max(c, h / np.sqrt(ek[g] * ej[g]))
            d = nk + nj - 2 * e
            if d < D:
                D, q = d, u
            if (
                c > co
            ):  # shape similarity where the pair agrees best (insensitive to shrinkage of extrapolated templates)
                co, qc = c, u
        close = D < mx**2
        if close or co > 0.8:
            q = q if close else qc
            e = 0.0
            for g in range(G):
                e += w[g] * (Hg[g] * SH[q]).sum()
            out.append((np.sqrt(max(nk + nj - 2 * e, 0.0)), k, j, q - half, co, close, nm))
    return out


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _along(F, g, c, w, mid, norm):
    """Projection of waveforms F (n, L, P) at the channels c on directions w (displacements, channels, P), one for the displacement g of each spike."""
    out = np.empty(len(F), np.float32)
    for i in range(len(F)):
        u = g[i]
        x = np.float32(0)
        for m in range(len(c)):
            for p in range(F.shape[2]):
                x += F[i, c[m], p] * w[u, m, p]
        out[i] = (x - mid[u]) / norm[u]
    return out


class Repairer:
    """Units of a finished sorter, and the steps that correct them. Units that the sorter missed are not searched for.

    State of the K units:
      TT (K, displacements, L, P): templates on the L channels around the peak channel, in a temporal basis of P waveforms
      W (P, NT): the temporal basis. pk (K): peak channel. depth (K): depth in um. n (K): number of spikes
      motion: displacement of the probe by time and depth
      grid: displacements at which every unit has a template. bins: displacements at which spikes are averaged. In um

    Steps pass the spikes on in a dictionary r:
      st: time in samples. cl: unit. am: amplitude, 1 for a spike as large as its template
      gn: gain, the squared size of the spike in noise standard deviations. d: displacement of the probe in um
      F (n, L, P): waveform with all other spikes subtracted. R: energy that the template leaves unexplained"""

    MOTION = dict(bin_s=0.2, sd=0.5)
    bins, grid = BINS, GRID

    def __init__(self, rec, st, cl, log=lambda *a: None, min_spikes=40, seed=0, thr=20.0, floor=5.4, motion=None):
        """rec: preprocess.Recording. st, cl: spike times in samples and units. thr: smallest gain of a spike.
        floor: units whose median spike score (in noise s.d.) is lower are mostly noise, and are left out of the result.
        motion: a motion.Motion measured by another method. What it leaves over is then estimated here and added.
        It is used only if spikes line up better with it than with the own estimates."""
        self.rec, self.min_spikes, self.seed, self.thr, self.floor = rec, min_spikes, seed, thr, floor
        self.t0, self._log = time.time(), log
        self.quiet = False  # too few spikes to learn their shapes in the usual way (set by detect)
        self.spill = None  # path of a temporary file for the waveforms of very long recordings
        self.chans, self.rng = Tp.neighbors(rec.geom), np.random.default_rng(seed)
        o = np.argsort(st, kind="stable")
        self.ids, c = np.unique(np.asarray(cl)[o], return_inverse=True)
        self.given = np.asarray(st, "i8")[o], c.astype("i4")
        self.outside, self.source = motion, "usual"  # source: the motion estimate that is used (motion.choose)

    def cover(self, most):
        """Make templates for displacements of up to `most` um to each side."""
        self.bins = np.arange(-most, most + 1, 2.0)
        self.grid = np.arange(-most, most + 0.5, 1.0)

    def log(self, *a):
        self._log(f"[{time.time() - self.t0:6.1f}s]", *a)

    # ---- preparation
    def detect(self, thr=6.0):
        """Learn the temporal basis, and find the positions and sizes of spikes, from which the motion is estimated.
        The same pass through the recording sums the waveforms of up to 300 spikes of each given unit, on all channels."""
        rec = self.rec
        rec.level = Dt.noise_levels(rec)
        self.W, U = Dt.learn_basis(rec, seed=self.seed)
        self.quiet = rec.quiet
        det = Dt.Detector(rec, self.W, U, self.chans, thr)
        st, cl = self.given
        K = len(self.ids)
        rng = np.random.default_rng(0)
        units = np.split(np.argsort(cl, kind="stable"), np.cumsum(np.bincount(cl, minlength=K))[:-1])
        pick = np.sort(np.concatenate([rng.choice(j, min(len(j), 300), False) for j in units]))
        sp, cp = st[pick], cl[pick]
        self.mean = torch.zeros((K, rec.nc, len(self.W)), device=rec.dev)
        out = []
        for i, raw in Dt.prefetch(rec.read, range(rec.n_chunks)):
            Y = temporal(rec.chunk(i, raw), det.wt)
            t, ch, _, F = det.detect(i, Y)
            pos, amp = Dt.locate(F, self.chans, ch, rec.geom, rec.dev)
            out.append((t, pos[:, 1], amp))
            t = sp - i * rec.STEP
            k = (t >= 0) & (t < rec.STEP)
            if k.any():
                at = torch.tensor(t[k] + rec.PAD - Dt.PRE, device=rec.dev)
                self.mean.index_add_(0, torch.tensor(cp[k], device=rec.dev).long(), Y[:, :, at].permute(2, 0, 1))
        found = [np.concatenate(x) for x in zip(*out)]
        self.log(f"{len(found[0])} spikes detected for the motion estimate")
        masked = sum(rec.masked.values()) / rec.n_chunks
        if masked:
            self.log(f"artifacts: {100 * masked:.2f}% of the signal left out")
        return found

    def start(self):
        """Motion, and the first templates of the given units."""
        st, z, amp = self.detect()
        k = amp > 7
        st, z, amp = st[k], z[k], amp[k]
        self.motion, self.source, score = Mo.choose(st, z, amp, self.rec, self.outside)
        if score:
            self.log(
                f"alignment of spikes with each motion estimate: {', '.join(f'{k} {v:.3f}' for k, v in score.items())}. Used: {self.source}"
            )
        largest = float(np.abs(self.motion.disp).max())
        self.log(f"largest displacement of the probe: {largest:.0f} um")
        if largest > self.grid[-1]:
            self.cover(int(min(WIDEST, 10 * np.ceil(largest / 10 + 0.5))))  # room for refine_motion
            self.log(f"templates for displacements up to {self.grid[-1]:.0f} um")
        if largest > WIDEST:
            warnings.warn(
                f"The probe moves by up to {largest:.0f} um from its usual position. Units at times with more than {WIDEST} um can be wrong."
            )
        c = self.sample()
        r = self.adopt(c)
        self.fit0 = (r["am"].copy(), r["gn"].copy()) if c is None else None
        self.model0 = self.TT.copy(), self.pk.copy(), self.depth.copy(), self.motion
        return r

    def adopt(self, chunks=None, passes=3):
        """Templates for the given units. They start from the mean waveform around its largest channel (detect). Each pass then subtracts the other spikes."""
        rec = self.rec
        st, cl = self.given
        K = len(self.ids)
        P = len(self.W)
        n = np.bincount(cl, minlength=K)
        M = self.mean
        self.mean = None
        self.pk = (M**2).sum(2).argmax(1).cpu().numpy()
        self.depth = rec.geom[self.pk, 1].astype("f4")
        self.TT = np.zeros((K, len(self.grid), self.chans.shape[1], P), "f4")
        self.n = n
        for p in range(passes):
            r = self.measure(st, cl, chunks)
            self.refit(r)
            e = (self.TT[:, len(self.grid) // 2] ** 2).sum(2)
            best = self.chans[self.pk][np.arange(K), e.argmax(1)]
            move = (best != self.pk) & (e.max(1) > 0)
            if p < passes - 1 and move.any():
                self.pk[move] = best[move]
                self.depth[move] = rec.geom[best[move], 1]
                self.TT[move] = 0  # templates start again at the channel that is largest at zero displacement
        self.log(f"templates for {K} units")
        return r

    def measure(self, st, cl, chunks=None, features=True):
        """Amplitudes, scores and waveforms (features) of given spikes (sorted), with all other spikes subtracted."""
        return self.matcher().run(chunks, features=features, spill=self.spill, given=(st, cl))

    def matcher(self):
        """The current units, ready for matching."""
        return Matcher(
            self.rec,
            self.W,
            self.TT,
            self.chans[self.pk],
            self.grid,
            lambda i, z, f: self.motion.at(np.full(len(z), (i + f) * self.rec.STEP), z),
            self.depth,
            thr=self.thr,
        )

    def given_fit(self):
        """Amplitudes and scores of the given spikes with the first templates. Measured only when original units are put back."""
        if self.fit0 is None:
            now = self.TT, self.pk, self.depth, self.motion
            self.TT, self.pk, self.depth, self.motion = self.model0
            r = self.measure(*self.given, features=False)
            self.fit0 = r["am"], r["gn"]
            self.TT, self.pk, self.depth, self.motion = now
        return self.fit0

    def sample(self):
        """The chunks used in the first rounds: None (all), or a part of a long recording."""
        skip = max(1, self.rec.n_chunks // 450)
        return None if skip == 1 else range(skip // 2, self.rec.n_chunks, skip)

    # ---- the whole repair

    def run(self, rounds=5):
        """Repair the units and find their spikes again. Long recordings use a part of the data in the first rounds; the last two rounds use all of it."""
        self.start()
        some = self.sample()
        for it in range(rounds):
            if not len(self.TT):
                return self.nothing()
            last = it == rounds - 1
            r = self.match(features=not last, chunks=some if it < rounds - 2 else None)
            self.log(f"round {it + 1}: {len(r['st'])} spikes of {len(self.TT)} units")
            if last:
                return self.finish(r)
            self.refit(r)
            if self.quiet:  # join the pieces of each unit before small units are dropped
                self.merge_all(r)
            dropped = self.prune(r)
            n_split = self.split(r)
            if not len(self.TT):
                continue
            merged = self.merge_all(r)
            dropped += self.prune(r)
            moved = self.refine_motion(r, **self.MOTION) if it else 0
            self.log(f"  {n_split} parts split off, {merged} merged, {dropped} dropped, motion changed by {moved} um")

    def merge_all(self, r, most=6):
        """Merge until nothing changes. Returns the number of merges."""
        total = 0
        for _ in range(most):
            n = self.merge(r)
            total += n
            if not n:
                break
        return total

    def finish(self, r):
        """Leave out noise, and join what still belongs together. Echo templates stay in the model until here: they absorb the tails of large spikes."""
        self.n = np.bincount(r["cl"], minlength=len(self.TT))
        dropped = self.prune(r)
        echo = self.satellites(r)
        self.keep(r, ~echo)
        trimmed = self.trim(r) + self.purify(r)
        self.n = np.bincount(r["cl"], minlength=len(self.TT))
        weak = self.weak(r) | (self.n < self.min_spikes)
        self.keep(r, ~weak)
        self.align(r)
        joined = self.rejoin(r)
        self.log(
            f"  {dropped} small units, {int(echo.sum())} echoes, {int(weak.sum())} weak units and {trimmed} weak spikes left out, {joined} joined"
        )
        return r

    def regroup(self, rounds=3):
        """Split and merge, without a search for spikes. Units with few spikes or without a clear waveform are left out.
        Merging shifts times. r["event"] is the number of each spike in self.given, which has the original time."""
        r = self.start()
        if self.sample() is not None:
            r = self.measure(*self.given)
            self.refit(r)
        r["event"] = np.arange(len(self.given[0]))
        for it in range(rounds):
            dropped = self.prune(r)
            if not len(self.TT):
                return self.nothing()
            n_split = self.split(r)
            merged = self.merge_all(r)
            r["st"] = np.clip(r["st"], 0, self.rec.n - 1)  # merging can shift the first spikes to before the start
            o = np.argsort(r["st"], kind="stable")
            moved = self.refine_motion(r, **self.MOTION)
            self.log(
                f"round {it + 1}: {n_split} parts split off, {merged} merged, {dropped} dropped, motion changed by {moved} um"
            )
            r = {**self.measure(r["st"][o], r["cl"][o]), "event": r["event"][o]}
            self.refit(r)
        self.log(f"  {self.rejoin(r)} joined")
        return r

    def nothing(self):
        """An empty result, for recordings in which no unit was found."""
        self.log("no units found")
        return dict(
            st=np.zeros(0, "i8"),
            cl=np.zeros(0, "i4"),
            am=np.zeros(0, "f4"),
            gn=np.zeros(0, "f4"),
            event=np.zeros(0, "i8"),
        )

    # ---- single steps

    def match(self, features=True, chunks=None):
        """Find the spikes of the current units."""
        return self.matcher().run(chunks, features=features, spill=self.spill)

    def refit(self, r, units=None):
        """Estimate the templates again from the waveforms in r: of all units, or only of those whose spikes changed."""
        K = len(self.TT)
        d = self.motion.at(r["st"], self.depth[r["cl"]])
        r["d"] = d
        db = np.clip(np.round((d - self.bins[0]) / 2), 0, len(self.bins) - 1).astype(int)
        self.n = np.bincount(r["cl"], minlength=K)
        F, cl = r["F"], r["cl"]
        u = np.arange(K) if units is None else np.unique(units)
        if len(u) < K:
            m = np.full(K, -1)
            m[u] = np.arange(len(u))
            j = np.flatnonzero(m[cl] >= 0)
            F, cl, db = F[j], m[cl[j]], db[j]
        S, N = Tp.bin_stats(F, cl, db, len(u), len(self.bins))
        T = Tp.fit(S, N, self.chans[self.pk[u]], self.rec.geom, self.bins, self.grid)
        if len(u) < K:
            self.TT[u] = T
        else:
            self.TT = T

    def keep(self, r, k):
        """Keep units in mask k, renumbering spikes in r."""
        m = np.full(len(k), -1)
        m[k] = np.arange(k.sum())
        s = m[r["cl"]] >= 0
        for q in list(r) if not s.all() else ():
            r[q] = r[q][s]
        r["cl"] = m[r["cl"]].astype("i4")
        self.TT, self.pk, self.depth, self.n = self.TT[k], self.pk[k], self.depth[k], self.n[k]

    def split(self, r, thr=0.3):
        """Divide units whose spikes form two groups, unless the groups share a refractory period. Returns the number of new units."""
        o = np.argsort(r["cl"], kind="stable")
        e = np.searchsorted(r["cl"][o], np.arange(len(self.TT) + 1))
        g0 = len(self.grid) // 2

        def one(k):
            j = o[e[k] : e[k + 1]]
            if len(j) < 2 * self.min_spikes:
                return None
            gi = np.clip(np.round(r["d"][j] - self.grid[0]), 0, len(self.grid) - 1).astype(int)
            T = self.TT[k]
            nrg = (T[g0] ** 2).sum(1)
            c = np.sort(np.argsort(-nrg)[:16])
            E = (r["F"][j][:, c].astype("f4") - T[gi][:, c]).reshape(len(j), -1)
            lab = Cl.split_unit(E, r["st"][j], np.random.default_rng(k), min_n=self.min_spikes, thr=thr)
            if lab is None:
                return None
            n = np.bincount(lab)
            big = np.argsort(-n)
            main = big[0]
            out = []
            for b in big[1:]:  # a part that shares refractoriness with the rest is the same neuron
                if n[b] < self.min_spikes:
                    continue
                q, x = Cl.refractory(r["st"][j[lab == b]], r["st"][j[lab == main]], self.rec.fs)
                if x > 8 and q < 0.15:
                    continue
                out.append(j[lab == b])
            return out

        with ThreadPoolExecutor(WORKERS) as ex:
            res = list(ex.map(one, range(len(self.TT))))
        new = [(k, s) for k, x in enumerate(res) if x for s in x]
        if new:
            K = len(self.TT)
            src = np.array([k for k, _ in new])
            for i, (k, s) in enumerate(new):
                r["cl"][s] = K + i
            self.pk = np.r_[self.pk, self.pk[src]]
            self.depth = np.r_[self.depth, self.depth[src]]
            self.TT = np.concatenate([self.TT, self.TT[src]])
            self.refit(r, np.r_[src, np.arange(K, K + len(new))])
        return len(new)

    def _common(self, k, j):
        """Channels that the templates of units k and j share, as positions in each."""
        inv = np.full(self.rec.nc, -1)
        inv[self.chans[self.pk[k]]] = np.arange(self.chans.shape[1])
        m = inv[self.chans[self.pk[j]]]
        ok = np.flatnonzero(m >= 0)
        return m[ok], ok

    def _time_overlap(self, a, b, nb=24):
        """Overlap of the activity of two units over the recording (0: never active together, 1: same profile)."""
        e = np.linspace(0, self.rec.n, nb + 1)
        p, q = np.histogram(a, e)[0] + 0.0, np.histogram(b, e)[0] + 0.0
        p /= np.sort(p)[-4:].mean() + 1e-9
        q /= np.sort(q)[-4:].mean() + 1e-9
        return float(np.minimum(p, q).sum() / max(1e-9, min(p.sum(), q.sum())))

    def merge(self, r, max_d=8.0, thr=0.25, max_shift=5):
        """Merge pairs that are unimodal along their template difference, at the best relative time shift."""
        K = len(self.TT)
        g = self.grid
        o = np.argsort(r["cl"], kind="stable")
        e = np.searchsorted(r["cl"][o], np.arange(K + 1))
        far = int(g[-1]) - 24
        gs = np.arange(len(g) // 2 - far, len(g) // 2 + far + 1, 4)
        W = self.W
        nt = W.shape[1]
        SH = {}  # SH[s] maps coefficients of a waveform to those of the waveform delayed by s samples
        for q in range(-max_shift, max_shift + 1):
            w = np.zeros_like(W)
            w[:, max(0, q) : nt + min(0, q)] = W[:, max(0, -q) : nt - max(0, q)]
            SH[q] = (w @ W.T).astype("f4")
        z = self.rec.geom[self.pk]
        nrg = np.sqrt((self.TT[:, gs] ** 2).sum((2, 3))) + 1e-6
        occ = (
            np.bincount(
                r["cl"].astype("i8") * len(gs) + np.abs(r["d"][:, None] - g[gs][None]).argmin(1), minlength=K * len(gs)
            ).reshape(K, -1)
            if len(r["cl"]) < 2e6
            else np.stack(
                [
                    np.bincount(
                        np.abs(r["d"][o[e[k] : e[k + 1]]][:20000, None] - g[gs][None]).argmin(1), minlength=len(gs)
                    )
                    for k in range(K)
                ]
            )
        )
        occ = occ / np.maximum(occ.sum(1, keepdims=True), 1) + 1e-3
        pk = self.chans[self.pk]
        TG = self.TT[:, gs]
        shifts = np.stack([SH[q] for q in range(-max_shift, max_shift + 1)])
        args = (TG, pk, z[:, 1], nrg, occ, self.n, shifts, max_d, self.rec.nc)
        with ThreadPoolExecutor(WORKERS) as ex:
            C = [p for x in ex.map(lambda k: _pair_job(k, *args), range(K)) for p in x]

        def test(p):
            D, k, j, q, co, close, nm = p
            a, b = self._common(k, j)
            pr = []
            Tk, Tj = self.TT[k][:, a], self.TT[j][:, b] @ SH[q]
            w = Tk - Tj
            mid, norm = ((Tk + Tj) / 2 * w).sum((1, 2)), np.sqrt((w**2).sum((1, 2)) + 1e-9)
            sk, sj = o[e[k] : e[k + 1]], o[e[j] : e[j + 1]]
            f = min(1, 8000 / max(len(sk), len(sj)))
            rg = np.random.default_rng(k * 7919 + j)
            for s, c, v in ((sk, a, w), (sj, b, w @ SH[q].T)):
                s = s if f == 1 else rg.choice(s, max(min(30, len(s)), int(f * len(s))), False)
                gi = np.clip(np.round(r["d"][s] - g[0]), 0, len(g) - 1).astype(int)
                pr.append(_along(r["F"][s].astype("f4"), gi, c, np.ascontiguousarray(v), mid, norm))
            v = Cl.valley(np.concatenate(pr))[0]
            rf, x = Cl.refractory(r["st"][sk], np.sort(r["st"][sj] - q), self.rec.fs)
            return D, k, j, q, v, rf, x, co, nm, close, self._time_overlap(r["st"][sk], r["st"][sj])

        with ThreadPoolExecutor(WORKERS) as ex:
            T = list(ex.map(test, C))
        self.pairs = T
        used = np.zeros(K, bool)
        nm = 0
        part = {}  # best partner among pairs that are active at different times
        for t in T:
            if t[10] < 0.35:
                for u in t[1:3]:
                    part[u] = min(part.get(u, (np.inf,)), (-t[7], t[1], t[2]))
        for D, k, j, q, v, rf, x, co, nm_, close, tov in sorted(T, key=lambda t: (not t[9], t[4] > 0, t[0])):
            if used[k] or used[j]:
                continue
            ref = x > 8 and rf < 0.25
            flat = x > 15 and rf > 0.5
            same = x > 20 and rf < 0.2 and co > 0.8  # shared refractoriness beyond doubt
            stitch = (
                tov < 0.35 and co > 0.85 and not flat and part[k][1:] == (k, j) and part[j][1:] == (k, j)
            )  # one unit seen before and after a displacement
            if (
                (close and v < thr and not flat)
                or (ref and close and (v < 0.75 and D < 6 or D < 0.25 * nm_))
                or (D < 0.28 * nm_ and v < 0.6 and not flat)
                or same
                or stitch
                or D < 1.5
            ):
                if self.n[k] < self.n[j]:
                    k, j, q = j, k, -q
                a, b = self._common(k, j)
                s = o[e[j] : e[j + 1]]
                F = Dt.half(self.TT[k][np.clip(np.round(r["d"][s] - g[0]), 0, len(g) - 1).astype(int)])
                F[:, a] = r["F"][s][:, b].astype("f4") @ SH[q]
                r["F"][s] = F
                r["st"][s] -= q
                r["cl"][s] = k
                used[k] = used[j] = True
                nm += 1
        if nm:
            i = np.argsort(r["st"], kind="stable")
            for q in list(r):
                r[q] = r[q].view(i) if isinstance(r[q], Spilled) else r[q][i]
            self.refit(r, np.flatnonzero(used))
            self.keep(r, self.n > 0)
        return nm

    def refine_motion(self, r, bin_s=None, sd=1.0, max_n=1500000):
        """Maximum-likelihood displacement given the templates: each spike contributes a quadratic in displacement.
        The change is smooth over time and depth, not the motion itself. Otherwise real differences along the probe would be flattened
        a little in each round, above all in the parts of a long recording that the first rounds skip."""
        m = self.motion
        rec = self.rec
        bs = int((bin_s or m.bin / rec.fs) * rec.fs)
        T = int(np.ceil(rec.n / bs))
        nw = len(m.z)
        n = len(r["st"])
        s = np.arange(n) if n <= max_n else np.sort(self.rng.choice(n, max_n, False))
        off = np.arange(-12, 13, 2)
        d = self.motion.at(r["st"][s], self.depth[r["cl"][s]])
        L = np.zeros((len(s), len(off)), "f4")
        TTt = torch.tensor(self.TT, device=rec.dev)
        for a in range(0, len(s), 20000):
            j = s[a : a + 20000]
            F = torch.tensor(r["F"][j].astype("f4"), device=rec.dev)
            c = torch.tensor(r["cl"][j], device=rec.dev).long()
            for q, o in enumerate(off):
                gi = torch.tensor(
                    np.clip(np.round(d[a : a + 20000] + o - self.grid[0]), 0, len(self.grid) - 1).astype("i8"),
                    device=rec.dev,
                )
                t = TTt[c, gi]
                L[a : a + 20000, q] = ((F * t).sum((1, 2)) - 0.5 * (t**2).sum((1, 2))).cpu().numpy()
        L -= L.max(1, keepdims=True)
        p = np.exp(L)
        p /= p.sum(1, keepdims=True)
        mu = p @ off
        v = p @ off**2 - mu**2 + 1.0
        pv = np.var(off) + 1.0  # moments under a flat prior on the offset grid
        h = np.maximum(1 / v - 1 / pv, 0)
        g = mu / v
        ok = h > 0
        g = g / np.maximum(h, 1e-6) * ok
        g = np.clip(g, -14, 14)
        h = np.minimum(h, 0.5) * ok * 0.5
        tgt = d + g
        b = r["st"][s] // bs
        x = np.clip(np.interp(self.depth[r["cl"][s]], m.z, np.arange(nw)), 0, nw - 1)
        j0 = np.minimum(x.astype(int), max(nw - 2, 0))
        f = x - j0
        N = T * nw
        from scipy.sparse import coo_matrix, diags, eye, kron
        from scipy.sparse.linalg import spsolve

        i0 = b * nw + j0
        i1 = np.minimum(i0 + 1, N - 1)
        w0, w1 = 1 - f, f
        A = coo_matrix(
            (np.r_[h * w0 * w0, h * w1 * w1, h * w0 * w1, h * w0 * w1], (np.r_[i0, i1, i0, i1], np.r_[i0, i1, i1, i0])),
            (N, N),
        ).tocsc()
        rhs = np.bincount(i0, h * w0 * tgt, N) + np.bincount(i1, h * w1 * tgt, N)
        lap = lambda k: (
            diags([np.r_[1, 2 * np.ones(k - 2), 1], -np.ones(k - 1), -np.ones(k - 1)], [0, 1, -1])
            if k > 1
            else eye(1) * 0
        )
        t = np.arange(T) + 0.5
        old = np.stack([np.interp(t * bs, (np.arange(len(m.disp)) + 0.5) * m.bin, x) for x in m.disp.T], 1)
        S = kron(lap(T), eye(nw)) / sd**2 + kron(eye(T), lap(nw)) / 3.0**2 + eye(N) / 5.0**2
        new = spsolve((A + S).tocsc(), rhs + S @ old.ravel()).reshape(T, nw)
        new -= np.median(new - old)
        ch = np.sqrt(np.mean((new - old) ** 2))
        self.motion = Mo.Motion(new, m.z, bs)
        return round(float(ch), 2)

    def prune(self, r, min_norm=4.5):
        """Drop units with few spikes or a small template. Returns their number."""
        nr = np.sqrt((self.TT[:, len(self.grid) // 2] ** 2).sum((1, 2)))
        k = (self.n >= self.min_spikes) & (nr > min_norm)
        d = int((~k).sum())
        self.keep(r, k)
        return d

    # ---- final cleaning

    def satellites(self, r, lo=6, hi=100, width=4, frac=0.5, ratio=0.6):
        """Units that are echoes of larger ones: most of their spikes sit at a fixed nonzero lag from a larger neighbor.
        These are parts of big spikes that a template does not cover (slow tails past the window), not neurons."""
        K = len(self.TT)
        nr = np.sqrt((self.TT[:, len(self.grid) // 2] ** 2).sum((1, 2)))
        o = np.lexsort((r["st"], r["cl"]))
        e = np.searchsorted(r["cl"][o], np.arange(K + 1))
        z = self.rec.geom[self.pk][:, 1]

        def one(k):
            a = r["st"][o[e[k] : e[k + 1]]]
            if len(a) < 10:
                return False
            a = a if len(a) < 5000 else a[:: len(a) // 5000]
            tot = 0.0
            for j in np.flatnonzero((nr * ratio > nr[k]) & (np.abs(z - z[k]) < 200)):
                b = r["st"][o[e[j] : e[j + 1]]]
                i0, i1 = np.searchsorted(b, a - hi), np.searchsorted(b, a + hi + 1)
                m = i1 - i0
                if m.sum() < 0.03 * len(a):
                    continue
                q = np.repeat(np.arange(len(a)), m)
                d = a[q] - b[np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + np.repeat(i0, m)]
                h = np.convolve(np.bincount(d + hi, minlength=2 * hi + 1), np.ones(2 * width + 1), "same")
                lag = np.abs(np.arange(-hi, hi + 1))
                x = h[lag >= lo].max() - np.median(h)
                tot += (
                    x if x > 0.03 * len(a) and x > 5 * np.sqrt(np.median(h) + 1) else 0
                )  # echoes of several large units can share one template
                if tot > frac * len(a):
                    return True
            return False

        with ThreadPoolExecutor(WORKERS) as ex:
            return np.array(list(ex.map(one, range(K))), bool)

    def trim(self, r, step=0.25, top=7.5):
        """Drop near-threshold spikes that are more likely noise than signal. The scores of one unit are symmetric about their
        mode, so the high side predicts how many true spikes the low side holds; a cut is made where the excess outnumbers them."""
        q = np.sqrt(np.maximum(r["gn"], 0))
        o = np.argsort(r["cl"], kind="stable")
        e = np.searchsorted(r["cl"][o], np.arange(len(self.TT) + 1))
        keep = np.ones(len(q), bool)
        t0 = np.sqrt(self.thr)
        for k in range(len(self.TT)):
            j = o[e[k] : e[k + 1]]
            x = q[j]
            if len(x) < 200:
                continue
            b = np.arange(t0, x.max() + 2 * step, step)
            h = np.convolve(np.histogram(x, b)[0], np.ones(3) / 3, "same")
            c = (b[1:] + b[:-1]) / 2
            m = c[h.argmax()]
            if m < t0 + 1.0:
                continue  # mode at the threshold: the two sides cannot be compared
            w = (np.abs(c - m) <= 1.0) * h
            m = (w * c).sum() / w.sum()
            cut = t0
            for a in np.arange(t0, min(top, m - 1.0) - step, step):
                if ((x >= a) & (x < a + 2 * step)).sum() > 2 * (
                    (x > 2 * m - a - 2 * step) & (x <= 2 * m - a)
                ).sum() + 3:
                    cut = a + step
                else:
                    break
            keep[j] = x >= cut
        for z in list(r):
            r[z] = r[z][keep]
        return int((~keep).sum())

    def purify(self, r, step=0.25, top=12.0, most=0.5, sure=0.05, gap=0.15):
        """Drop the weakest spikes of a unit as long as they ignore its refractory period. A neuron cannot fire twice within about 1.5 ms,
        but noise can. From the threshold up, spikes in one band of scores are compared with all spikes that are at least as strong:
        if intervals of 0.8 to 1.6 ms are more than half as common as intervals of 10 to 50 ms, per ms, the band is mostly noise.
        A burst also has such short intervals, but hardly any under 0.9 ms. Noise has them down to 0.7 ms, the shortest interval that
        the matching allows. So noise must also show there: more than `gap` times as often as at 0.9 to 1.6 ms.
        The band is widened until Poisson tests are sure of the answer. If they never are, the spikes stay.
        This is only done at the end. In the rounds it costs neurons: a unit with a neuron and more noise loses both, before splitting can tell them apart."""
        q = np.sqrt(np.maximum(r["gn"], 0))
        o = np.lexsort((r["st"], r["cl"]))
        e = np.searchsorted(r["cl"][o], np.arange(len(self.TT) + 1))
        a0, a1, b0, b1, c0, c1 = (round(t * self.rec.fs / 1000) for t in (0.8, 1.6, 10, 50, 0.7, 0.9))
        keep = np.ones(len(q), bool)

        def pairs(t, lo, hi):
            """Number of pairs of spikes that are lo to hi samples apart."""
            return (np.searchsorted(t, t + hi) - np.searchsorted(t, t + lo)).sum()

        for k in range(len(self.TT)):
            j = o[e[k] : e[k + 1]]
            t, x = r["st"][j], q[j]
            cut = np.sqrt(self.thr)
            while len(x) and cut < min(top, x.max()):
                u = t[x >= cut]
                short, usual = pairs(u, a0, a1), pairs(u, b0, b1)
                hi, noise, neuron = cut, False, False
                while not (noise or neuron) and hi < x.max():
                    hi += step
                    v = t[x >= hi]  # pairs with at least one spike in the band: all pairs without those above the band
                    n = short - pairs(v, a0, a1)
                    limit = most * (usual - pairs(v, b0, b1)) * (a1 - a0) / (b1 - b0)
                    noise, neuron = n > 0 and pdtrc(n - 1, limit) < sure, pdtr(n, limit) < sure
                    if noise:  # or a burst
                        early = pairs(u, c0, c1) - pairs(v, c0, c1)
                        late = pairs(u, c1, a1) - pairs(v, c1, a1)
                        noise = early > 0 and pdtrc(early - 1, gap * late * (c1 - c0) / (a1 - c1)) < sure
                if not noise:
                    break
                cut = hi
            keep[j[x < cut]] = False
        for z in list(r) if not keep.all() else ():
            r[z] = r[z][keep]
        return int((~keep).sum())

    def weak(self, r):
        """Units whose median spike score is below the floor."""
        o = np.argsort(r["cl"], kind="stable")
        s = np.sqrt(np.maximum(r["gn"][o], 0))
        e = np.r_[0, np.cumsum(np.bincount(r["cl"], minlength=len(self.TT)))]
        return np.array([b > a and np.median(s[a:b]) < self.floor for a, b in zip(e[:-1], e[1:])], bool)

    def align(self, r):
        """Shift spike times so that each unit's largest deflection, on its peak channel, defines its spike time."""
        T = self.TT[:, len(self.grid) // 2]
        pc = (T**2).sum(2).argmax(1)
        w = T[np.arange(len(T)), pc] @ self.W
        sh = np.abs(w).argmax(1) - Dt.PRE
        r["st"] = np.clip(r["st"] + sh[r["cl"]], 0, self.rec.n - 1)
        return sh

    def rejoin(self, r, near=1.0, lo=2.0, hi=15.0, frac=0.25, cos=0.8, max_shift=5):
        """Join the parts of neurons whose waveform varies. Returns the number of joins.
        1. Parts with nearly the same waveform at the same place that never fire together, although chance predicts it. They share a refractory period.
        2. Different spikes of the same bursts. In a burst, the later spikes can be so much smaller and wider that they form a unit of their own.
        Signs of the second case: many spikes of one unit (a quarter) come 2-15 ms after a spike of the other, or half of the other's spikes are followed by one, few are in the opposite order, and the two almost never fire within 1 ms.
        A neuron that drives a neighbor looks similar, but the driven neuron also fires on its own, and then the two do fire together at the rate expected by chance.
        near, lo, hi: in ms."""
        near, lo, hi, f0, f1 = (round(t * self.rec.fs / 1000) for t in (near, lo, hi, 20, 100))  # in samples
        twice = round(Cl.SAME * self.rec.fs / 1000)
        T = self.TT[:, len(self.grid) // 2]
        W = self.W
        nt = W.shape[1]
        z = self.rec.geom[self.pk]
        SH = []
        m = 0
        for q in range(-max_shift, max_shift + 1):
            w = np.zeros_like(W)
            w[:, max(0, q) : nt + min(0, q)] = W[:, max(0, -q) : nt - max(0, q)]
            SH.append(w @ W.T)

        def like(k, j):
            a, b = self._common(k, j)
            x, y = T[k][a], T[j][b]  # (channels, components)
            if len(a) < min(8, self.chans.shape[1]):
                return 0
            c = max((x * (y @ h)).sum() for h in SH) / np.sqrt((x**2).sum() * (y**2).sum())
            f, g = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
            same = f @ g > 0.95 * np.linalg.norm(f) * np.linalg.norm(g)
            return (
                3 if c > 0.9 and same else 2 if c > cos else int(c > cos / 2 and same)
            )  # 3: nearly the same waveform and place. 2: similar waveforms. 1: only the same place

        o = np.argsort(r["cl"], kind="stable")
        st = np.split(r["st"][o], np.cumsum(np.bincount(r["cl"], minlength=len(T)))[:-1])
        st = [np.sort(x) for x in st]
        n = np.array([len(x) for x in st])
        count = lambda a, b, i, j: (
            np.searchsorted(a, b + j, "right") - np.searchsorted(a, b + i, "left")
        )  # spikes of a from i to j samples after each spike of b

        def test(k, j):
            """j follows k: the share of j's spikes with a spike of k shortly before, minus the share with one shortly after. Or half of the same difference for k's spikes and what follows them, when k is small."""
            a, b = st[k], st[j]
            if L[k, j] == 3:
                q, x = Cl.refractory(a, b, self.rec.fs)
                if q < 0.1 and poisson.cdf(round(q * x), x) < 0.001:
                    return 1.0
            pre, post = count(a, b, -hi, -lo), count(a, b, lo, hi)
            exp = (pre.sum() + post.sum()) * (2 * near + 1) / (2 * (hi - lo + 1))
            c = count(a, b, -near, near).sum()
            far = (
                (count(a, b, -f1, -f0).sum() + count(a, b, f0, f1).sum()) * (2 * near + 1) / (2 * (f1 - f0 + 1))
            )  # far: expected by chance, from 20-100 ms
            lead = (count(b, a, lo, hi) > 0).mean() - (count(b, a, -hi, -lo) > 0).mean()
            return (
                max((pre > 0).mean() - (post > 0).mean(), lead / 2)
                if exp > 10 and c < 0.2 * exp and (c < 0.4 * far if far >= 6 else L[k, j] >= 2)
                else 0.0
            )

        L = {
            (k, j): like(k, j)
            for k in range(len(T))
            for j in np.flatnonzero((np.hypot(*(z - z[k]).T) < 60) & (n >= self.min_spikes))
            if j != k and n[k] >= self.min_spikes
        }
        P = {p: None for p, x in L.items() if x}
        while P:
            for p in P:
                P[p] = test(*p) if P[p] is None else P[p]
            (k, j), x = max(P.items(), key=lambda c: c[1])
            if x < frac:
                break
            self.log(
                f"  joined unit {j} ({n[j]} spikes) to {k} ({n[k]}): "
                + ("shared refractory period" if x == 1 else f"spikes of the same bursts ({x:.2f})")
            )
            s = np.flatnonzero(r["cl"] == j)
            again = count(st[k], r["st"][s], -twice, twice) > 0 if x == 1 else np.zeros(len(s), bool)
            r["cl"][s] = k
            r["cl"][s[again]] = -1  # found twice
            st[k] = np.sort(np.r_[st[k], r["st"][s[~again]]])
            n[k] = len(st[k])
            n[j] = 0
            m += 1
            P = {p: None if k in p else v for p, v in P.items() if j not in p}
        if m:
            once = r["cl"] >= 0
            for q in list(r) if not once.all() else ():
                r[q] = r[q][once]
            self.n = n
            self.keep(r, n > 0)
        return m
