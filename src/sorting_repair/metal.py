"""Greedy matching pursuit on an Apple GPU.

The CPU version (match._pursue) takes one spike at a time. Here all spikes that beat every candidate in their own neighborhood (shared channels, nearby times) are taken at once.
Of equal candidates, the one with the lowest unit and then the earliest block wins, in both versions.
Both versions keep the correlations B of every unit with the data and subtract precomputed template overlaps G from them for each spike taken."""

import numpy as np
import torch

BL = 32

SRC = """
#include <metal_stdlib>
using namespace metal;
constant int BL = 32;
struct Par { int K, C, P, L, T, nb, t0, nt, refr, cap, step, reach, pairs, states; float lam; };

// overlaps of the template pair q (units idx, with templates TT, and src, with templates TS) at every lag. WW: 4 x 4 blocks (lag, components of unit idx, components of unit src)
kernel void gram(device const float4* TT, device const float4* TS, device const float4x4* WW, device const int* ch, device const short* inv, device const int* idx, device const int* src, device float* G, constant Par& p, uint2 g [[thread_position_in_grid]]) {
  int q = g.x, u = g.y, j = idx[q], k = src[q], h = p.P / 4, D = 2 * p.nt - 1; float4x4 H[4]; for (int a = 0; a < h * h; a++) H[a] = float4x4(0);
  device const float4* x = TT + ((long)u * p.K + j) * p.L * h; device const float4* y = TS + ((long)u * p.K + k) * p.L * h;
  for (int l = 0; l < p.L; l++) { int m = inv[k * p.C + ch[j * p.L + l]]; if (m < 0) continue; for (int a = 0; a < h; a++) for (int b = 0; b < h; b++) { float4 v = x[l * h + a], w = y[m * h + b]; for (int c = 0; c < 4; c++) H[a * h + b][c] += v * w[c]; } }
  device float* o = G + ((long)u * p.pairs + q) * D; for (int d = 0; d < D; d++) { float s = 0; for (int a = 0; a < h * h; a++) for (int c = 0; c < 4; c++) s += dot(H[a][c], WW[d * h * h + a][c]); o[d] = s; }
}

// best unlocked sample of unit k in block b, if its score passes the threshold H of this unit and block
kernel void scan(device const float* B, device const float* N, device const int* ch, device const int* bs, device const uchar* lock, device uchar* dirty, device uchar* news, device float* M, device int* A, device float* V, device const float* H,
                 constant Par& p, uint2 g [[thread_position_in_grid]]) {
  int k = g.x, b = g.y; long i = (long)k * p.nb + b; if (!dirty[i]) return; dirty[i] = 0; float n = N[bs[b] * p.K + k], m = sqrt((H[i] + p.lam) * (n + p.lam)) - p.lam; int a = -1, t = p.t0 + b * BL;
  device const float* s = B + (long)k * p.T + t; device const uchar* z = lock + (long)k * p.nb * BL + b * BL; for (int q = 0; q < BL; q++) if (s[q] > m && !z[q]) { m = s[q]; a = t + q; }
  float x = a < 0 ? 0 : (m + p.lam) * (m + p.lam) / (n + p.lam) - p.lam; if (x != M[i]) for (int l = 0; l < p.L; l++) news[ch[k * p.L + l] * p.nb + b] = 1;
  M[i] = x; A[i] = a; V[i] = (m + p.lam) / (n + p.lam);
}

// largest score on channel c in block b, and the first unit that has it
kernel void chmax(device const float* M, device const int* cp, device const int* ci, device float* Q, device int* O, device uchar* news, constant Par& p, uint2 g [[thread_position_in_grid]]) {
  int c = g.x, b = g.y; if (!news[c * p.nb + b]) return; news[c * p.nb + b] = 0; float m = 0; int o = 0; for (int q = cp[c]; q < cp[c + 1]; q++) { float x = M[(long)ci[q] * p.nb + b]; if (x > m) { m = x; o = ci[q]; } } Q[c * p.nb + b] = m; O[c * p.nb + b] = o;
}

// take candidates that no other candidate beats on shared channels, up to p.reach blocks away
kernel void accept(device const float* M, device const float* Q, device const int* O, device const int* A, device const float* V, device const int* ch, device const uchar* use, device atomic_int* cnt, device const int* from, device int* S, device float* R,
                   constant Par& p, uint2 g [[thread_position_in_grid]]) {
  int k = g.x, b = g.y; long i = (long)k * p.nb + b; float m = M[i]; if (m <= 0) return; int x0 = max(0, b - p.reach), x1 = min(p.nb - 1, b + p.reach);
  for (int l = 0; l < p.L; l++) { if (!use[k * p.L + l]) continue; int c = ch[k * p.L + l] * p.nb; for (int x = x0; x <= x1; x++) { float v = Q[c + x]; if (v > m) return; if (v == m) { int o = O[c + x]; if (o < k || (o == k && x < b)) return; } } }
  int n = atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed); if (n >= min(p.cap, from[0] + p.step)) return; S[2 * n] = k; S[2 * n + 1] = A[i]; R[2 * n] = V[i]; R[2 * n + 1] = m;
}
kernel void begin(device const int* cnt, device int* from, uint g [[thread_position_in_grid]]) { from[0] = cnt[0]; }
// at most p.step spikes are taken at once; the others stay candidates
kernel void clip(device int* cnt, device const int* from, constant Par& p, uint g [[thread_position_in_grid]]) { cnt[0] = min(cnt[0], min(p.cap, from[0] + p.step)); }

// subtract the spikes taken in this step (numbers from[0] to cnt - 1) from the correlations, one thread per interacting unit and spike. Two spikes can change the same value at once, so the additions are atomic
kernel void update(device atomic_float* B, device const float* G, device const int* table, device const int* bs, device const int* ptr, device const int* idx, device uchar* dirty, device const int* cnt, device const int* from, device const int* S, device const float* R,
                   constant Par& p, uint2 g [[thread_position_in_grid]]) {
  int n = from[0] + g.y; if (n >= cnt[0]) return; int k = S[2 * n], t = S[2 * n + 1], q = ptr[k] + g.x; if (q >= ptr[k + 1]) return; int j = idx[q], s = t - p.t0, D = 2 * p.nt - 1, u = bs[clamp(s / BL, 0, p.nb - 1)]; float a = R[2 * n];
  device atomic_float* x = B + (long)j * p.T + t - p.nt + 1; int lo = max(0, p.nt - 1 - t), hi = min(D, p.T - t + p.nt - 1), b0 = max(0, (s - p.nt + 1) / BL), b1 = min(p.nb - 1, (s + p.nt - 1) / BL);
  // each stretch of one state has correlations with the templates of that state
  for (int b = b0, d = lo; b <= b1; b++) { int e = b == b1 ? hi : min(hi, (b + 1) * BL - s + p.nt - 1); device const float* o = G + ((long)table[u * p.states + bs[b]] * p.pairs + q) * D; for (; d < e; d++) atomic_fetch_sub_explicit(x + d, a * o[d], memory_order_relaxed); }
  for (int b = b0; b <= b1; b++) dirty[(long)j * p.nb + b] = 1;
}
// refractory period of the spikes taken
kernel void hold(device uchar* lock, device const int* cnt, device const int* from, device const int* S, constant Par& p, uint g [[thread_position_in_grid]]) {
  int n = from[0] + g; if (n >= cnt[0]) return; int s = S[2 * n + 1] - p.t0, e = p.nb * BL; device uchar* z = lock + (long)S[2 * n] * e; for (int q = max(0, s - p.refr); q <= min(e - 1, s + p.refr); q++) z[q] = 1;
}
"""


class Pursuit:
    """Kernels and constants for one set of units. chans (K, L); idx, src: units of every interacting pair, sorted by src, ptr: start of each src."""

    def __init__(self, chans, ptr, idx, src, inv, WW, C, lam, refr, nt, dev, cap=200000, step=2048, reach=None):
        self.lib = torch.mps.compile_shader(SRC)
        self.dev, self.cap, self.step = dev, cap, step
        self.K, self.L = chans.shape
        self.C, self.P = C, len(WW)
        self.lam, self.refr, self.nt = lam, refr, nt
        assert self.P % 4 == 0 and self.P <= 8
        i = lambda a: torch.tensor(np.ascontiguousarray(a).astype("i4"), device=dev)
        self.ch, self.ptr, self.idx, self.src = i(chans), i(ptr), i(idx), i(src)
        self.inv = torch.tensor(inv.astype("i2"), device=dev)
        self.chans = chans
        self.most = int(np.diff(ptr).max())
        h = self.P // 4
        self.WW = torch.tensor(
            np.ascontiguousarray(WW.reshape(h, 4, h, 4, -1).transpose(4, 0, 2, 3, 1)).astype("f4"), device=dev
        )
        self.D = 2 * nt - 1
        self.reach = (nt - 2) // BL + 1 if reach is None else reach  # at least as far as two spikes interact

    def _par(self, T, nb, t0, states=1):
        p = np.zeros(1, dtype=[("i", "i4", 14), ("f", "f4", 1)])
        p["i"] = (
            self.K,
            self.C,
            self.P,
            self.L,
            T,
            nb,
            t0,
            self.nt,
            self.refr,
            self.cap,
            self.step,
            self.reach,
            len(self.idx),
            states,
        )
        p["f"] = self.lam
        return torch.tensor(p.view("i4"), device=self.dev)

    def gram(self, TT, spikes=None):
        """Overlaps (U, pairs, lags) of templates TT (U, K, L, P) with each other, or with those of the spikes if given."""
        TS = TT if spikes is None else spikes
        G = torch.empty((len(TT), len(self.idx), self.D), device=self.dev)
        self.lib.gram(
            *(TT.contiguous(), TS.contiguous(), self.WW, self.ch, self.inv, self.idx, self.src, G, self._par(0, 0, 0)),
            threads=(len(self.idx), len(TT)),
        )
        return G

    def run(self, B, G, TA, bs, H, t0, nb, every=8, table=None):
        """B (K, T): correlations, changed in place. H (K, nb): thresholds. G: overlaps from gram(). TA (U, K, L, P), bs: template state of each block. table (U, U): number in G for a spike in one state and a unit in the other. Returns the number of spikes, unit and time (n, 2), amplitude and gain (n, 2), all on the GPU, and the number of steps."""
        K, dev, z = self.K, self.dev, torch.zeros
        N = (TA**2).sum((2, 3))
        used = ((TA**2).sum((0, 3)) > 0).cpu().numpy()
        c = np.where(used, self.chans, self.C).ravel()
        o = np.argsort(c, kind="stable")
        cp = torch.tensor(np.searchsorted(c[o], np.arange(self.C + 1)).astype("i4"), device=dev)
        ci = torch.tensor((o // self.L).astype("i4"), device=dev)
        u8, i4 = torch.uint8, torch.int32
        lock = z((K, nb * BL), dtype=u8, device=dev)
        dirty = torch.ones((K, nb), dtype=u8, device=dev)
        news = torch.ones((self.C, nb), dtype=u8, device=dev)
        M = z((K, nb), device=dev)
        A = z((K, nb), dtype=i4, device=dev)
        V = z((K, nb), device=dev)
        Q = z((self.C, nb), device=dev)
        O = z((self.C, nb), dtype=i4, device=dev)
        cnt, frm = z(1, dtype=i4, device=dev), z(1, dtype=i4, device=dev)
        S = z((self.cap, 2), dtype=i4, device=dev)
        R = z((self.cap, 2), device=dev)
        use = torch.tensor(used.astype("u1"), device=dev)
        U = len(TA)
        par = self._par(B.shape[1], nb, t0, U)
        if table is None:
            table = torch.arange(U, dtype=i4, device=dev)[:, None].repeat(1, U)
        lib = self.lib
        n = 0
        steps = 0
        while True:
            for _ in range(every):
                lib.scan(B, N, self.ch, bs, lock, dirty, news, M, A, V, H, par, threads=(K, nb))
                lib.chmax(M, cp, ci, Q, O, news, par, threads=(self.C, nb))
                lib.begin(cnt, frm, threads=1)
                lib.accept(M, Q, O, A, V, self.ch, use, cnt, frm, S, R, par, threads=(K, nb))
                lib.clip(cnt, frm, par, threads=1)
                lib.update(
                    *(B, G, table, bs, self.ptr, self.idx, dirty, cnt, frm, S, R, par), threads=(self.most, self.step)
                )
                lib.hold(lock, cnt, frm, S, par, threads=self.step)
                steps += 1
            m = int(cnt.item())
            if m == n or m >= self.cap:
                break
            n = m
        return m, S[:m], R[:m], steps
