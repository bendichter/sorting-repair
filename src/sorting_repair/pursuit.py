"""Greedy matching pursuit with PyTorch operations only, for NVIDIA GPUs.

The same method as in metal.py: all spikes that beat every candidate in their own neighborhood (shared channels, nearby times) are taken at once.
Of equal candidates, the one with the lowest unit and then the earliest block wins, as in match._pursue.
PyTorch has no kernels of one's own on CUDA, so each step works on lists: the candidates, the spikes taken, and the blocks whose values these changed."""

import numpy as np
import torch
import torch.nn.functional as Fn

BL = 32


class Pursuit:
    """Constants for one set of units. chans (K, L); idx, src: units of every interacting pair, sorted by src, ptr: start of each src."""

    def __init__(self, chans, ptr, idx, src, inv, WW, C, lam, refr, nt, dev, cap=200000, step=2048):
        self.dev, self.cap, self.step = dev, cap, step
        self.K, self.L = chans.shape
        self.C, self.P = C, len(WW)
        self.lam, self.refr, self.nt = lam, refr, nt
        i = lambda a: torch.tensor(np.ascontiguousarray(a).astype("i8"), device=dev)
        self.ch, self.ptr, self.idx, self.src = i(chans), i(ptr), i(idx), i(src)
        self.WW = torch.tensor(WW.reshape(self.P**2, -1).astype("f4"), device=dev)
        self.D = 2 * nt - 1
        self.reach = (nt - 2) // BL + 1  # blocks: at least as far as two spikes interact
        self.lags = torch.arange(self.D, device=dev) - nt + 1
        self.near = torch.arange(-self.reach - 1, self.reach + 2, device=dev)
        self.hold = torch.arange(-refr, refr + 1, device=dev)
        self.block = torch.arange(BL, device=dev)

    def gram(self, TT, spikes=None):
        """Overlaps (U, pairs, lags) of templates TT (U, K, L, P) with each other, or with those of the spikes if given."""
        G = torch.empty((len(TT), len(self.idx), self.D), device=self.dev)
        for u, (X, Z) in enumerate(zip(TT, TT if spikes is None else spikes)):
            D = torch.zeros((self.K, self.C, self.P), device=self.dev)
            D[torch.arange(self.K, device=self.dev)[:, None], self.ch] = X
            for a in range(0, len(self.idx), 40000):
                j, k = self.idx[a : a + 40000], self.src[a : a + 40000]
                H = D[j[:, None], self.ch[k]].transpose(1, 2) @ Z[k]  # only the channels of unit k
                G[u, a : a + 40000] = H.reshape(len(j), -1) @ self.WW
        return G

    def _best(self, g, b, c, u, nb):
        """Candidates (values g, blocks b, channels c, used channels u) that no other one exceeds on shared channels, up to `reach` blocks away."""
        Q = torch.zeros(self.C * nb, device=self.dev)
        Q.scatter_reduce_(0, (c * nb + b[:, None]).view(-1), torch.where(u, g[:, None], 0.0).view(-1), "amax")
        Q = Fn.max_pool1d(Q.view(self.C, 1, nb), 2 * self.reach + 1, 1, self.reach)[:, 0]
        return torch.nonzero(((Q[c, b[:, None]] <= g[:, None]) | ~u).all(1))[:, 0]

    def run(self, B, G, TA, bs, H, t0, nb, table=None):
        """B (K, T): correlations, changed in place. H (K, nb): thresholds. G: overlaps from gram(). TA (U, K, L, P), bs: template state of each block. table (U, U): number in G for a spike in one state and a unit in the other. Returns the number of spikes, unit and time (n, 2), amplitude and gain (n, 2), all on the GPU, and the number of steps."""
        K, T, lam, dev = self.K, B.shape[1], self.lam, self.dev
        bs = bs.long()
        N = (TA**2).sum((2, 3))[bs].T + lam  # (K, nb)
        low = ((H + lam) * N).sqrt() - lam  # smallest correlation that passes the threshold
        used = (TA**2).sum((0, 3)) > 0  # (K, L)
        flat = B.view(-1)
        m, a = B[:, t0 : t0 + nb * BL].reshape(K, nb, BL).max(2)
        M = torch.where(m > low, (m + lam) ** 2 / N - lam, 0.0)
        A = a + t0 + torch.arange(nb, device=dev) * BL
        V = (m + lam) / N
        units, times, amps, gains = [], [], [], []
        n = steps = 0
        while n < self.cap:
            k, b = torch.nonzero(M > 0, as_tuple=True)
            if not len(k):
                break
            steps += 1
            # largest score on each channel, up to `reach` blocks away
            g = M[k, b]
            u = used[k]
            c = self.ch[k]
            take = self._best(g, b, c, u, nb)
            order = torch.arange(len(take), 0, -1, device=dev).float()  # candidates are sorted by unit and block
            take = take[self._best(order, b[take], c[take], u[take], nb)]  # those left that interact are equal
            take = take[: min(self.step, self.cap - n)]
            k, b, g = k[take], b[take], g[take]
            t, x = A[k, b], V[k, b]
            units.append(k), times.append(t), amps.append(x), gains.append(g)
            n += len(k)
            # subtract them from the correlations of all units that they interact with
            size = self.ptr[k + 1] - self.ptr[k]
            who = torch.repeat_interleave(size)
            first = torch.cumsum(size, 0) - size
            q = self.ptr[k][who] + torch.arange(len(who), device=dev) - first[who]
            j, tw = self.idx[q], t[who]
            at = tw[:, None] + self.lags
            inside = (at >= 0) & (at < T)
            if table is None or len(table) == 1:
                v = G[bs[b][who], q]
            else:  # each sample has the templates of its own state
                there = bs[torch.div(at - t0, BL, rounding_mode="floor").clamp(0, nb - 1)]
                v = G[table[bs[b][who][:, None], there].long(), q[:, None], self.lags + self.nt - 1]
            v = v * (-x[who][:, None] * inside)
            flat.index_add_(0, (j[:, None] * T + at.clamp(0, T - 1)).view(-1), v.view(-1))
            # no second spike of the same unit within its refractory period
            flat[(k[:, None] * T + (t[:, None] + self.hold).clamp(0, T - 1)).view(-1)] = -torch.inf
            # find the best sample again in the blocks that changed
            bb = b[who][:, None] + self.near
            s = tw[:, None] - t0
            hit = (bb >= 0) & (bb < nb) & (bb * BL < s + self.nt) & ((bb + 1) * BL > s - self.nt + 1)
            new = torch.zeros(K * nb, dtype=torch.bool, device=dev)
            new[(j[:, None] * nb + bb)[hit]] = True
            i = torch.nonzero(new)[:, 0]
            j, b = i // nb, i % nb
            o = t0 + b * BL
            m, a = flat[(j * T + o)[:, None] + self.block].max(1)
            z, h = N[j, b], low[j, b]
            M.view(-1)[i] = torch.where(m > h, (m + lam) ** 2 / z - lam, 0.0)
            A.view(-1)[i] = o + a
            V.view(-1)[i] = (m + lam) / z
        if not n:
            return 0, torch.zeros((0, 2), dtype=torch.int32, device=dev), torch.zeros((0, 2), device=dev), steps
        S = torch.stack([torch.cat(units), torch.cat(times)], 1).int()
        return n, S, torch.stack([torch.cat(amps), torch.cat(gains)], 1), steps
