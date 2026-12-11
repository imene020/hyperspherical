"""The Power Spherical distribution (De Cao & Aziz, 2020).

    p(x; mu, kappa) ∝ (1 + muᵀx)^kappa   on S^{d-1}

It plays the same role as the vMF (mean direction mu, concentration kappa)
but needs no Bessel functions and no rejection sampling: t = muᵀx follows
2·Beta(alpha, beta) - 1 with alpha = (d-1)/2 + kappa, beta = (d-1)/2, so
sampling is exact and fully reparameterisable in both mu and kappa
(torch's Beta has a pathwise gradient). That makes it a fast, stable
alternative for variational inference and uncertainty heads.

Normaliser: N(kappa, d) = 2^(alpha+beta) π^beta Γ(alpha) / Γ(alpha+beta).
"""
import math
import torch
from torch.distributions import Distribution, constraints, Beta
from torch.distributions.kl import register_kl
from .uniform import HypersphericalUniform


class PowerSpherical(Distribution):
    arg_constraints = {"loc": constraints.real_vector, "concentration": constraints.nonnegative}
    has_rsample = True

    def __init__(self, loc, concentration, validate_args=None):
        self.loc = loc / loc.norm(dim=-1, keepdim=True)
        self.concentration = torch.as_tensor(concentration, dtype=loc.dtype, device=loc.device)
        self.d = loc.shape[-1]
        batch = torch.broadcast_shapes(self.loc.shape[:-1], self.concentration.shape)
        super().__init__(batch, self.loc.shape[-1:], validate_args=validate_args)
        self.beta_ = (self.d - 1) / 2
        self.alpha_ = self.beta_ + self.concentration

    def log_normaliser(self):
        a, b = self.alpha_, self.beta_
        return (a + b) * math.log(2) + b * math.log(math.pi) + torch.lgamma(a) - torch.lgamma(a + b)

    def log_prob(self, x):
        t = (x * self.loc).sum(-1)
        return self.concentration * torch.log1p(t) - self.log_normaliser()

    @property
    def mean(self):
        a, b = self.alpha_, self.beta_
        return ((a - b) / (a + b)).unsqueeze(-1) * self.loc

    def entropy(self):
        a, b = self.alpha_, self.beta_
        e_log = math.log(2) + torch.digamma(a) - torch.digamma(a + b)  # E[log(1 + t)]
        return self.log_normaliser() - self.concentration * e_log

    def rsample(self, sample_shape=torch.Size()):
        shape = torch.Size(sample_shape) + self.batch_shape
        z = Beta(self.alpha_.expand(self.batch_shape),
                 torch.full(self.batch_shape, self.beta_, dtype=self.loc.dtype)).rsample(sample_shape)
        t = 2 * z - 1
        v = torch.randn(shape + (self.d - 1,), dtype=self.loc.dtype, device=self.loc.device)
        v = v / v.norm(dim=-1, keepdim=True)
        y = torch.cat([t.unsqueeze(-1), torch.sqrt((1 - t ** 2).clamp_min(0)).unsqueeze(-1) * v], -1)
        e1 = torch.zeros(self.d, dtype=self.loc.dtype, device=self.loc.device); e1[0] = 1
        u = e1 - self.loc
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return y - 2 * (y * u).sum(-1, keepdim=True) * u

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)


@register_kl(PowerSpherical, HypersphericalUniform)
def _kl_ps_unif(p, q):
    return -p.entropy() + q.log_surface_area()
