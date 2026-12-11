"""Maximum-likelihood fitting of a vMF to unit vectors.

mu_hat = sum(x) / ||sum(x)||. kappa_hat solves A_p(kappa) = R̄, where R̄ is the
mean resultant length. We start from the approximation of Banerjee et al.
(2005), kappa ≈ R̄ (p - R̄²) / (1 - R̄²), and refine with Newton steps using
A'(kappa) = 1 - A² - (p-1)/kappa · A  (Sra, 2012).
"""
import torch
from .bessel import bessel_ratio


def approx_kappa(rbar, p):
    return rbar * (p - rbar ** 2) / (1 - rbar ** 2)


def fit_vmf(x, weights=None, newton_steps=3):
    x = x.double()
    w = torch.ones(x.shape[0], dtype=x.dtype) if weights is None else weights.double()
    s = (w.unsqueeze(-1) * x).sum(0)
    rbar = (s.norm() / w.sum()).clamp(1e-8, 1 - 1e-8)
    mu = s / s.norm()
    p = x.shape[-1]
    k = approx_kappa(rbar, p)
    for _ in range(newton_steps):
        a = bessel_ratio(p / 2 - 1, k)
        k = k - (a - rbar) / (1 - a ** 2 - (p - 1) / k * a)
        k = k.clamp_min(1e-8)
    return mu, k
