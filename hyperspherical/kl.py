"""Closed-form KL divergences between hyperspherical distributions.

KL(vMF(mu1, k1) || vMF(mu2, k2))
    = log C_p(k1) - log C_p(k2) + A_p(k1) * (k1 - k2 * mu2ᵀmu1)

because E_1[x] = A_p(k1) mu1, where A_p = I_{p/2} / I_{p/2-1}.
"""
import torch
from torch.distributions.kl import register_kl
from .vmf import VonMisesFisher
from .bessel import bessel_ratio


def kl_vmf_vmf(p, q):
    if p.p != q.p:
        raise ValueError("both distributions must live on the same sphere")
    a1 = bessel_ratio(p.p / 2 - 1, p.concentration.clamp_min(1e-10))
    cos = (p.loc * q.loc).sum(-1)
    return p.log_normaliser() - q.log_normaliser() + a1 * (p.concentration - q.concentration * cos)


@register_kl(VonMisesFisher, VonMisesFisher)
def _kl(p, q):
    return kl_vmf_vmf(p, q)
