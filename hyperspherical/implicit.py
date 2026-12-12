"""Implicit reparameterisation gradient for the vMF concentration
(Figurnov, Mohamed & Mnih, 2018) in any dimension.

The scalar w = muᵀx has density on [-1, 1]
    f(w; k) ∝ exp(k w) (1 - w²)^((p-3)/2),
with CDF F(w; k). Implicit differentiation of F(w; k) = u gives
    dw/dk = -(∂F/∂k)(w; k) / f(w; k),   ∂F/∂k(w) = ∫_{-1}^{w} (t - m) f(t) dt,
where m = E[w] = A_p(k). We evaluate the integral on an adaptive grid that
covers the region where the density is non-negligible, then interpolate at
each sample. Cost: one grid per distinct concentration value.
"""
import numpy as np
import torch
from scipy import integrate


def _dw_dk_np(w, k, p, n=20001):
    a = (p - 3) / 2

    def logf(t):
        with np.errstate(divide="ignore"):
            return k * t + a * np.log1p(-t * t) if a != 0 else k * t

    t0 = np.linspace(-1, 1, n)
    lf0 = logf(np.clip(t0, -1 + 1e-15, 1 - 1e-15))
    keep = lf0 > lf0.max() - 45
    lo = max(-1.0, t0[keep].min() - 2 / (n - 1)); hi = min(1.0, t0[keep].max() + 2 / (n - 1))
    t = np.linspace(lo, hi, n)
    lf = logf(np.clip(t, -1 + 1e-15, 1 - 1e-15))
    f = np.exp(lf - lf.max())
    z = integrate.trapezoid(f, t)
    f /= z
    m = integrate.trapezoid(t * f, t)
    G = integrate.cumulative_trapezoid((t - m) * f, t, initial=0.0)
    wq = np.clip(w, lo, hi)
    num = np.interp(wq, t, G)
    den = np.interp(wq, t, f)
    return -num / np.maximum(den, 1e-300)


def implicit_w(w, kappa, p):
    """Return w with the implicit gradient attached w.r.t. kappa (broadcast)."""
    k_b = kappa.expand(w.shape)
    wn = w.detach().cpu().double().numpy()
    kn = k_b.detach().cpu().double().numpy()
    g = np.empty_like(wn)
    for kv in np.unique(kn):
        sel = kn == kv
        g[sel] = _dw_dk_np(wn[sel], float(kv), p)
    g = torch.as_tensor(g, dtype=w.dtype, device=w.device)
    return w.detach() + g * (k_b - k_b.detach())
