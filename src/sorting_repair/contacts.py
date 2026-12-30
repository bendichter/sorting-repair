"""Contacts that flip between two voltages at random (random telegraph noise)."""

import numpy as np
import torch


def flips(rec, n_chunks=10, thr=4.0, side=0.5, near=0.35, most=6):
    """Number per second, for each channel, of events that look like a flip and not like a spike: at most 3 samples long, and not
    seen by any of the nearest channels. rec: preprocess.Recording. A sample of the recording is used."""
    d = np.linalg.norm(rec.geom[:, None] - rec.geom[None], axis=-1)
    nb = torch.tensor(np.argsort(d, axis=1, kind="stable")[:, 1 : most + 1], device=rec.dev)
    chunks = np.unique(np.linspace(0, rec.n_chunks - 1, n_chunks + 2)[1:-1].astype(int))
    total = 0
    for i in chunks:
        y = rec.chunk(int(i))[rec.PAD : rec.PAD + rec.STEP].T
        a = y.abs()
        m = torch.nn.functional.max_pool1d(a[None], 5, 1, 2)[0]
        peak = (a >= m) & (a > thr)
        alone = m[nb].amax(1) < near * a + 2.0
        beside = torch.maximum(y[:, :-4] * y[:, 2:-2].sign(), y[:, 4:] * y[:, 2:-2].sign())
        brief = torch.zeros_like(peak)
        brief[:, 2:-2] = beside < side * a[:, 2:-2]
        total = total + (peak & alone & brief).sum(1).cpu().numpy()
    return total / (len(chunks) * rec.STEP / rec.fs)


def flickering(rec, limit=200.0, share=0.25):
    """Channels with more than `limit` flips per second. Never more than a `share` of all channels, the worst first."""
    n = flips(rec)
    bad = np.flatnonzero(n > limit)
    bad = bad[np.argsort(-n[bad], kind="stable")][: int(share * len(n))]
    return np.sort(bad)
