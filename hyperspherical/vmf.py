"""The von Mises–Fisher distribution on the unit sphere S^{p-1} ⊂ R^p.

    f(x; mu, kappa) = C_p(kappa) · exp(kappa · muᵀx),
    C_p(kappa) = kappa^{p/2-1} / ( (2π)^{p/2} · I_{p/2-1}(kappa) )

mu is the mean direction (unit vector), kappa >= 0 the concentration: kappa = 0
is the uniform distribution, large kappa concentrates around mu like a
Gaussian with variance 1/kappa in the tangent space.

Sampling uses Wood's (1994) rejection sampler for w = muᵀx, then a uniform
direction orthogonal to e1 and a Householder reflection e1 -> mu.
For p = 3 the marginal of w has a closed-form inverse CDF, so `rsample` is
fully reparameterised. For p != 3, `rsample` attaches implicit
reparameterisation gradients for kappa (Figurnov et al., 2018; see
implicit.py), so it is differentiable in both mu and kappa in any dimension.
"""
import math
import torch
from torch.distributions import Distribution, constraints
from .bessel import log_iv, bessel_ratio
from .implicit import implicit_w


class VonMisesFisher(Distribution):
    arg_constraints = {"loc": constraints.real_vector, "concentration": constraints.nonnegative}
    has_rsample = True

    def __init__(self, loc, concentration, validate_args=None):
        self.loc = loc / loc.norm(dim=-1, keepdim=True)
        self.concentration = torch.as_tensor(concentration, dtype=loc.dtype, device=loc.device)
        self.p = loc.shape[-1]
        batch = torch.broadcast_shapes(self.loc.shape[:-1], self.concentration.shape)
        super().__init__(batch, self.loc.shape[-1:], validate_args=validate_args)

    # --- density ---------------------------------------------------------
    def log_normaliser(self):
        k, p = self.concentration.clamp_min(1e-10), self.p
        v = p / 2 - 1
        return (v * torch.log(k) - (p / 2) * math.log(2 * math.pi) - log_iv(v, k))

    def log_prob(self, x):
        k = self.concentration
        return self.log_normaliser() + k * (x * self.loc).sum(-1)

    # --- moments -------------------------------------------------------------
    @property
    def mean(self):
        """E[x] = A_p(kappa) · mu, with A_p = I_{p/2} / I_{p/2-1}."""
        return bessel_ratio(self.p / 2 - 1, self.concentration.clamp_min(1e-10)).unsqueeze(-1) * self.loc

    def entropy(self):
        a = bessel_ratio(self.p / 2 - 1, self.concentration.clamp_min(1e-10))
        return -(self.log_normaliser() + self.concentration * a)

    # --- sampling -------------------------------------------------------------
    def _sample_w(self, shape):
        k = self.concentration.expand(shape).double()
        p = self.p
        if p == 3:
            u = torch.rand_like(k)
            return 1 + torch.log(u + (1 - u) * torch.exp(-2 * k)) / k.clamp_min(1e-10)
        # Wood (1994)
        b = (-2 * k + torch.sqrt(4 * k ** 2 + (p - 1) ** 2)) / (p - 1)
        a = (p - 1 + 2 * k + torch.sqrt(4 * k ** 2 + (p - 1) ** 2)) / 4
        d = 4 * a * b / (1 + b) - (p - 1) * math.log(p - 1)
        w = torch.empty_like(k)
        todo = torch.ones_like(k, dtype=torch.bool)
        beta = torch.distributions.Beta(torch.tensor((p - 1) / 2, dtype=torch.float64),
                                        torch.tensor((p - 1) / 2, dtype=torch.float64))
        while todo.any():
            eps = beta.sample(k.shape)
            t = 2 * a * b / (1 - (1 - b) * eps)
            u = torch.rand_like(k)
            cand = (1 - (1 + b) * eps) / (1 - (1 - b) * eps)
            acc = ((p - 1) * torch.log(t) - t + d) >= torch.log(u)
            new = todo & acc
            w[new] = cand[new]
            todo = todo & ~acc
        return w

    def rsample(self, sample_shape=torch.Size()):
        shape = torch.Size(sample_shape) + self.batch_shape
        w = self._sample_w(shape).to(self.loc.dtype)
        if self.p != 3:
            w = implicit_w(w.detach(), self.concentration, self.p) if self.concentration.requires_grad else w.detach()
        v = torch.randn(shape + (self.p,), dtype=self.loc.dtype, device=self.loc.device)
        v[..., 0] = 0
        v = v / v.norm(dim=-1, keepdim=True)
        e1 = torch.zeros(self.p, dtype=self.loc.dtype, device=self.loc.device); e1[0] = 1
        x = w.unsqueeze(-1) * e1 + torch.sqrt((1 - w ** 2).clamp_min(0)).unsqueeze(-1) * v
        # Householder reflection mapping e1 to mu
        uvec = e1 - self.loc
        uvec = uvec / uvec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return x - 2 * (x * uvec).sum(-1, keepdim=True) * uvec

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)
