import math
import torch
from torch.distributions import kl_divergence
from hyperspherical import VonMisesFisher, PowerSpherical, HypersphericalUniform

D = torch.float64


def rand_unit(p, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(p, generator=g, dtype=D)
    return v / v.norm()


def test_kl_vmf_zero_for_identical_and_positive_otherwise():
    for p in [3, 32]:
        mu = rand_unit(p, 0)
        a = VonMisesFisher(mu, torch.tensor(15.0, dtype=D))
        assert abs(kl_divergence(a, a).item()) < 1e-10
        b = VonMisesFisher(rand_unit(p, 1), torch.tensor(5.0, dtype=D))
        assert kl_divergence(a, b).item() > 0


def test_kl_vmf_matches_monte_carlo():
    torch.manual_seed(0)
    p = 8
    a = VonMisesFisher(rand_unit(p, 2), torch.tensor(20.0, dtype=D))
    b = VonMisesFisher(rand_unit(p, 3), torch.tensor(8.0, dtype=D))
    x = a.sample((200000,))
    mc = (a.log_prob(x) - b.log_prob(x)).mean().item()
    assert abs(kl_divergence(a, b).item() - mc) / mc < 0.01


def test_power_spherical_normalised_on_s2():
    w = torch.linspace(-1, 1, 200001, dtype=D)
    x = torch.stack([w, (1 - w ** 2).clamp_min(0).sqrt(), torch.zeros_like(w)], -1)
    for k in [0.5, 5.0, 50.0]:
        f = PowerSpherical(torch.tensor([1.0, 0, 0], dtype=D), torch.tensor(k, dtype=D)).log_prob(x).exp()
        assert abs(2 * math.pi * torch.trapezoid(f, w).item() - 1) < 1e-4


def test_power_spherical_samples_and_mean():
    torch.manual_seed(1)
    for d, k in [(3, 4.0), (64, 100.0)]:
        mu = rand_unit(d, 4)
        ps = PowerSpherical(mu, torch.tensor(k, dtype=D))
        s = ps.sample((50000,))
        assert torch.allclose(s.norm(dim=-1), torch.ones(50000, dtype=D), atol=1e-9)
        assert (s.mean(0) - ps.mean).norm().item() < 0.01


def test_power_spherical_pathwise_gradient_in_kappa():
    # E[muᵀx] = (alpha - beta) / (alpha + beta) = kappa / (kappa + d - 1)
    torch.manual_seed(2)
    d, k0 = 10, 6.0
    k = torch.tensor(k0, dtype=D, requires_grad=True)
    mu = rand_unit(d, 5)
    s = PowerSpherical(mu, k).rsample((200000,))
    (s @ mu).mean().backward()
    exact = (d - 1) / (k0 + d - 1) ** 2
    assert abs(k.grad.item() - exact) / exact < 0.03


def test_power_spherical_entropy_and_kl_to_uniform():
    torch.manual_seed(3)
    ps = PowerSpherical(rand_unit(5, 6), torch.tensor(10.0, dtype=D))
    x = ps.sample((200000,))
    assert abs(ps.entropy().item() + ps.log_prob(x).mean().item()) < 0.01
    assert kl_divergence(ps, HypersphericalUniform(5)).item() > 0
