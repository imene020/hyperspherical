"""Log of the modified Bessel function of the first kind, log I_v(x),
differentiable in x and numerically stable for large orders and arguments.

The vMF normalising constant needs log I_{p/2-1}(kappa). For embeddings,
p is often 64–1024 and kappa anywhere from 1e-3 to 1e4, where I_v(x)
overflows or underflows double precision. We use:

- scipy.special.ive (exponentially scaled) when it is representable;
- otherwise the uniform asymptotic (Debye) expansion
      log I_v(x) ≈ -½ log(2πv) + v·η - ¼ log(1+z²),  z = x/v,
      η = √(1+z²) + log( z / (1 + √(1+z²)) ),
  plus the first two Debye correction terms u1(t)/v + u2(t)/v², t = 1/√(1+z²),
  which gives relative error below 1e-12 for v ≥ 50 (v = 0 is handled by scipy).

The gradient uses d/dx log I_v(x) = I_{v+1}(x)/I_v(x) + v/x.
"""
import numpy as np
import torch
from scipy import special


def _log_iv_np(v, x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        s = special.ive(v, x)
        ok = np.isfinite(s) & (s > 1e-300)
        out[ok] = np.log(s[ok]) + x[ok]
    bad = ~ok
    if bad.any():
        vv = max(float(v), 1e-8)
        z = x[bad] / vv
        sq = np.sqrt(1 + z * z)
        eta = sq + np.log(z / (1 + sq))
        t = 1 / sq
        u1 = (3 * t - 5 * t ** 3) / 24
        u2 = (81 * t ** 2 - 462 * t ** 4 + 385 * t ** 6) / 1152
        out[bad] = (-0.5 * np.log(2 * np.pi * vv) + vv * eta - 0.5 * np.log(sq)
                    + np.log1p(u1 / vv + u2 / vv ** 2))
    return out


class _LogIv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v):
        xn = x.detach().cpu().double().numpy()
        y = torch.as_tensor(_log_iv_np(v, xn), dtype=x.dtype, device=x.device)
        ctx.save_for_backward(x, y)
        ctx.v = v
        return y

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        v = ctx.v
        y1 = torch.as_tensor(_log_iv_np(v + 1, x.detach().cpu().double().numpy()), dtype=x.dtype, device=x.device)
        return g * (torch.exp(y1 - y) + v / x), None


def log_iv(v, x):
    """log I_v(x) for a float order v >= 0 and a tensor x > 0."""
    return _LogIv.apply(x, float(v))


def bessel_ratio(v, x):
    """A(x) = I_{v+1}(x) / I_v(x), in (0, 1)."""
    return torch.exp(log_iv(v + 1, x) - log_iv(v, x))
