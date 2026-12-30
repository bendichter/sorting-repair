"""Streaming preprocessing: high-pass, common reference, temporal + local spatial whitening estimated from quiet samples."""

import os

import numpy as np
import torch
from scipy.ndimage import label
from scipy.signal import butter, sosfreqz


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def rows(x, a, b):
    """Rows a to b of an array (rows, columns). From a memory-mapped file they are read in one piece, several times faster than through the map."""
    if not (isinstance(x, np.memmap) and x.filename and x.flags.c_contiguous):
        return np.asarray(x[a:b])
    y = np.empty((b - a, x.shape[1]), x.dtype)
    m = memoryview(y).cast("B")
    f = os.open(x.filename, os.O_RDONLY)
    at = x.offset + a * x.shape[1] * x.itemsize
    n = 0
    try:
        while n < len(m):
            k = os.preadv(f, [m[n:]], at + n)
            if not k:
                raise OSError(f"{x.filename} is shorter than expected")
            n += k
    finally:
        os.close(f)
    return y


def temporal(X, wt):
    """Every channel of X (T, C) with every filter of wt (P, 1, NT): (C, P, T'). The same values as conv1d with the channels as a batch, four times faster on an Apple GPU."""
    return torch.nn.functional.conv2d(X.T.contiguous()[None, None], wt[:, :, None])[0].transpose(0, 1)


def artifacts(x, near, fs, high=15.0, low=3.0, ms=5.0):
    """Mask (T, C) of artifacts in x (T, C; noise s.d. 1), or None. An artifact starts where the mean absolute signal of a channel over
    `ms` exceeds `high`, and lasts as long as it stays above `low`. It is masked on all channels in `near` (C, C).
    Spikes are too short for this: a unit of 50 s.d. that fires every 3 ms reaches about 10."""
    w = int(ms / 1000 * fs) // 2 * 2 + 1
    q = max(1, w // 3)
    m = -(-w // q) + 1
    n = x.shape[
        0
    ]  # quick test: a window of w samples touches at most m blocks of q samples, so one of them has at least 1/m of its sum
    if n % q:
        y = torch.nn.functional.pad(x.abs(), (0, 0, 0, q - n % q))
    else:
        y = x.abs()
    if not (y.reshape(-1, q, x.shape[1]).sum(1).max() > 0.999 * high * w / m):
        return None
    a = torch.nn.functional.avg_pool1d(x.abs().T[None], w, 1, w // 2)[0]
    on = a > high  # (C, T)
    if not on.any():
        return None
    a, on = (a > low).cpu().numpy(), on.cpu().numpy()
    m = np.zeros(a.shape, bool)
    for c in np.flatnonzero(on.any(1)):
        lab, _ = label(a[c])
        m[c] = np.isin(lab, np.unique(lab[on[c]]))
    m = (np.asarray(near, "f4") @ m.astype("f4")) > 0
    return torch.nn.functional.max_pool1d(torch.from_numpy(m.astype("f4"))[None], w, 1, w // 2)[0].T > 0


class Recording:
    """Whitened chunks with unit noise variance of a recording. raw: an array, or an object with a shape (samples, channels)
    that returns arrays for [a:b, :channels]. geom: channel positions in um."""

    NFFT = 65536
    STEP = 60000
    PAD = (NFFT - STEP) // 2

    def __init__(
        self,
        path,
        geom,
        fs=30000,
        n_file_channels=None,
        device=None,
        cmr=True,
        temporal_whiten=True,
        hp=300.0,
        dtype="int16",
        seed=0,
        cov="all",
        blank=True,
    ):
        self.geom = np.asarray(geom, "f4")
        self.nc = len(geom)
        self.fs = fs
        self.cmr = cmr
        self.nfile = n_file_channels or self.nc
        self.raw = path if hasattr(path, "shape") else np.memmap(path, dtype, "r").reshape(-1, self.nfile)
        self.n = self.raw.shape[0]
        self.n_chunks = int(np.ceil(self.n / self.STEP))
        self.dev = device or pick_device()
        f = np.fft.rfftfreq(self.NFFT, 1 / fs)
        self.hp = np.abs(sosfreqz(butter(3, hp, "high", fs=fs, output="sos"), 2 * np.pi * f / fs)[1])
        self.H = torch.tensor(self.hp, dtype=torch.float32, device=self.dev)[:, None]
        self.Wh = None
        self.near = np.linalg.norm(self.geom[:, None] - self.geom[None], axis=-1) < 100
        self.blank = blank
        self.level, self.hop = None, 1500  # local noise level per channel and window (set by the sorter)
        self.masked = {}  # chunk: fraction left out as artifacts
        self.cov = cov
        self._fit(temporal_whiten, np.random.default_rng(seed))

    def read(self, i):
        a = i * self.STEP - self.PAD
        b = a + self.NFFT
        a0, b0 = max(0, a), min(self.n, b)
        x = (
            rows(self.raw, a0, b0) if isinstance(self.raw, np.ndarray) else np.asarray(self.raw[a0:b0, : self.nc])
        )  # may have more columns than channels; _filter drops them
        if len(x) < self.NFFT:
            x = np.pad(x, ((max(0, -a), max(0, b - self.n)), (0, 0)), "edge")
        return x

    def chunk(self, i, x=None):
        """(NFFT, C) whitened tensor; sample s corresponds to recording time i*STEP - PAD + s."""
        x = self._filter(self.read(i) if x is None else x, self.H)
        if self.Wh is None:
            return x
        x = x @ self.Wh
        m = artifacts(x, self.near, self.fs) if self.blank else None
        if m is None:
            return x
        self.masked[i] = float(m[self.PAD : self.PAD + self.STEP].float().mean())
        return x * ~m.to(self.dev)

    def _filter(self, x, H):
        if (
            x.dtype.kind == "u"
            and x.dtype.itemsize > 1
            or x.dtype.kind == "f"
            and x.dtype != np.float32
            or not x.dtype.isnative
        ):
            x = x.astype("f4")
        x = torch.from_numpy(x).to(self.dev)[:, : self.nc].float()
        x = x - x.mean(0, keepdim=True)
        if self.cmr:
            x = x - x.median(1, keepdim=True).values
        return torch.fft.irfft(torch.fft.rfft(x, dim=0) * H, n=self.NFFT, dim=0)

    def noise(self, i, n, channels=slice(None)):
        """Local noise level (channels, n samples) of chunk i, 1 where it is normal."""
        if self.level is None:
            return np.ones((self.nc, n), "f4")[channels]
        return self.level[channels][
            :, np.clip((i * self.STEP - self.PAD + np.arange(n)) // self.hop, 0, self.level.shape[1] - 1)
        ]

    def _quiet(self, x, nb, thr=4.5):
        """Mask (T,C) of samples with no threshold crossing nearby in time or space."""
        mad = np.median(np.abs(x[::7]), 0) / 0.6745
        ev = torch.from_numpy((np.abs(x) > thr * mad).astype("f4")) @ torch.from_numpy(nb.astype("f4"))
        if self.cov == "all":
            return (
                np.ones(x.shape, bool)
                if not self.blank
                or (m := artifacts(torch.from_numpy(x / np.maximum(mad, 1e-6)), self.near, self.fs)) is None
                else ~m.numpy()
            )
        ev = torch.nn.functional.max_pool1d((ev.T[None] > 0).float(), 61, 1, 30)[0].T
        return ev.numpy() == 0

    def _recorded(self, i, a, size=30000):
        """Number of samples of the recording in the window of chunk i that starts at sample a."""
        return min(size, self.n - i * self.STEP + self.PAD - a)

    def _usable(self, ids, rng):
        """Windows (chunk, first sample) of 30000 samples to measure the noise in: the first half of the chunks ids, without silent ones
        and those that reach past the end of the recording, where only padding follows.
        A window is silent if no channel changes in half of its samples or more (gaps filled with a constant).
        Other windows replace the silent ones."""
        rest = [(i, self.PAD + h) for i in range(self.n_chunks) for h in (0, 30000)]
        first = [(int(i), self.PAD) for i in ids]
        out = []
        for i, a in first + [rest[j] for j in rng.permutation(len(rest))]:
            if len(out) == len(first):
                break
            if (i, a) in out or self._recorded(i, a) < min(30000, self.n):
                continue
            x = self.read(i)[a : a + self._recorded(i, a), : self.nc]
            if (x[1:] == x[:-1]).all(1).mean() < 0.5:
                out.append((i, a))
        if not out:
            raise ValueError("The recording has no signal: all channels are constant in nearly all of it.")
        return out

    def _fit(self, tw, rng, n_seg=16):
        d = np.linalg.norm(self.geom[:, None] - self.geom[None], axis=-1)
        near = d < 60
        ids = np.arange(self.n_chunks)
        if self.n_chunks > 2:
            ids = np.unique(np.linspace(1, self.n_chunks - 2, n_seg).astype(int))
        at = self._usable(ids, rng)
        part = lambda i, a: self.chunk(i).cpu().numpy()[a : a + self._recorded(i, a)]
        segs = [part(*x) for x in at]
        L = 40
        if tw:
            ac = np.zeros(L + 1)
            for x in segs:
                q = self._quiet(x, near)
                y = np.where(q, x, 0)
                y = y / np.maximum(x.std(0) if q.all() else y.std(0), 1e-6)
                for k in range(L + 1):
                    m = q[k:] & q[: len(q) - k]
                    ac[k] += (y[k:] * y[: len(y) - k]).sum() / max(1, m.sum())
            r = ac / ac[0] * np.hanning(2 * L + 3)[L + 1 : -1]
            full = np.zeros(self.NFFT)
            full[: L + 1] = r
            full[-L:] = r[1:][::-1]
            S = np.fft.rfft(full).real
            S = np.maximum(S, 0.03 * S.max())
            h = np.fft.irfft(1 / np.sqrt(S), self.NFFT)
            w = np.zeros(self.NFFT)
            hw = np.hanning(2 * L + 3)[L + 1 : -1]
            w[: L + 1] = hw
            w[-L:] = hw[1:][::-1]
            g = np.fft.rfft(h * w).real
            self.H = torch.tensor(self.hp * g / np.sqrt((g**2).mean()), dtype=torch.float32, device=self.dev)[:, None]
            segs = [part(*x) for x in at]
        C = np.zeros((self.nc, self.nc))
        N = np.zeros_like(C)
        for x in segs:
            q = self._quiet(x, near).astype("f4")
            y = x * q
            C += y.T @ y
            N += q.T @ q
        C /= np.maximum(N, 1)
        W = np.zeros_like(C)
        for c in range(self.nc):  # local ZCA
            j = np.argsort(d[c], kind="stable")[:32]
            e, v = np.linalg.eigh(C[np.ix_(j, j)])
            e = np.maximum(e, max(1e-3 * e.max(), 1e-12))
            W[j, c] = v @ (v[0] / np.sqrt(e))
        s = np.zeros(self.nc)
        k = 0
        for x in segs[::4]:
            s += np.median(np.abs(x @ W), 0) / 0.6745
            k += 1
        s = np.where(s > 1e-3 * s.max(), s, np.inf)  # channels without a signal stay at zero
        self.Wh = torch.tensor(W / (s / k), dtype=torch.float32, device=self.dev)
