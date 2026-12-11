"""Uniform distribution on the unit sphere S^{p-1}."""
import math
import torch
from torch.distributions import Distribution, constraints


class HypersphericalUniform(Distribution):
    arg_constraints = {}
    support = constraints.real_vector

    def __init__(self, p, dtype=torch.float32):
        self.p, self.dtype = p, dtype
        super().__init__(torch.Size(), torch.Size([p]), validate_args=False)

    def log_surface_area(self):
        """log |S^{p-1}| = log 2 + (p/2) log π - lgamma(p/2)."""
        return math.log(2) + (self.p / 2) * math.log(math.pi) - math.lgamma(self.p / 2)

    def log_prob(self, x):
        return torch.full(x.shape[:-1], -self.log_surface_area(), dtype=x.dtype)

    def entropy(self):
        return torch.tensor(self.log_surface_area(), dtype=self.dtype)

    def sample(self, sample_shape=torch.Size()):
        x = torch.randn(torch.Size(sample_shape) + (self.p,), dtype=self.dtype)
        return x / x.norm(dim=-1, keepdim=True)


def kl_vmf_uniform(vmf):
    """KL(vMF || uniform) = -H(vMF) + log|S^{p-1}|  (>= 0)."""
    return -vmf.entropy() + HypersphericalUniform(vmf.p).log_surface_area()


try:
    from torch.distributions.kl import register_kl
    from .vmf import VonMisesFisher

    @register_kl(VonMisesFisher, HypersphericalUniform)
    def _kl(p, q):
        return kl_vmf_uniform(p)
except Exception:  # pragma: no cover
    pass
