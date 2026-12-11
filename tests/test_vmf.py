import math
import torch
from hyperspherical import VonMisesFisher, HypersphericalUniform, fit_vmf, VMFMixture
from hyperspherical.uniform import kl_vmf_uniform

D = torch.float64


def unit(p, i=0):
    e = torch.zeros(p, dtype=D); e[i] = 1; return e


def test_density_integrates_to_one_on_circle_and_sphere():
    # S^1: integrate over the angle
    th = torch.linspace(-math.pi, math.pi, 20001, dtype=D)
    x = torch.stack([th.cos(), th.sin()], -1)
    f = VonMisesFisher(unit(2), torch.tensor(7.0, dtype=D)).log_prob(x).exp()
    assert abs(torch.trapezoid(f, th).item() - 1) < 1e-6
    # S^2: density depends on w = mu·x only, surface element 2π dw
    w = torch.linspace(-1, 1, 20001, dtype=D)
    x = torch.stack([w, (1 - w ** 2).clamp_min(0).sqrt(), torch.zeros_like(w)], -1)
    f = VonMisesFisher(unit(3), torch.tensor(12.0, dtype=D)).log_prob(x).exp()
    assert abs(2 * math.pi * torch.trapezoid(f, w).item() - 1) < 1e-6


def test_samples_on_sphere_with_correct_mean_length():
    torch.manual_seed(0)
    for p, k in [(3, 5.0), (16, 10.0), (128, 500.0)]:
        d = VonMisesFisher(unit(p, 1), torch.tensor(k, dtype=D))
        s = d.sample((20000,))
        assert torch.allclose(s.norm(dim=-1), torch.ones(20000, dtype=D), atol=1e-9)
        assert abs(s.mean(0).norm().item() - d.mean.norm().item()) < 0.01
        assert (s.mean(0) / s.mean(0).norm() @ unit(p, 1)).item() > 0.99


def test_mle_recovers_parameters():
    torch.manual_seed(1)
    for p, k in [(3, 20.0), (64, 100.0)]:
        mu = torch.randn(p, dtype=D); mu /= mu.norm()
        s = VonMisesFisher(mu, torch.tensor(k, dtype=D)).sample((20000,))
        mu_hat, k_hat = fit_vmf(s)
        assert (mu_hat @ mu).item() > 0.999 and abs(k_hat.item() / k - 1) < 0.03


def test_reparameterised_gradient_in_kappa_for_p3():
    # E[w] = A_3(kappa) = coth(kappa) - 1/kappa; compare its derivative with the pathwise estimate
    torch.manual_seed(2)
    k = torch.tensor(4.0, dtype=D, requires_grad=True)
    s = VonMisesFisher(unit(3), k).rsample((200000,))
    s[:, 0].mean().backward()
    exact = 1 - 1 / math.tanh(4.0) ** 2 + 1 / 16
    assert abs(k.grad.item() - exact) < 0.01


def test_kl_to_uniform():
    for p in [3, 50]:
        kl0 = kl_vmf_uniform(VonMisesFisher(unit(p), torch.tensor(1e-6, dtype=D)))
        kl1 = kl_vmf_uniform(VonMisesFisher(unit(p), torch.tensor(30.0, dtype=D)))
        assert abs(kl0.item()) < 1e-5 and kl1.item() > 0
    assert abs(math.exp(HypersphericalUniform(3).log_surface_area()) - 4 * math.pi) < 1e-12


def test_mixture_recovers_clusters():
    torch.manual_seed(3)
    p, centres = 5, torch.eye(5, dtype=D)[:3]
    x = torch.cat([VonMisesFisher(c, torch.tensor(30.0, dtype=D)).sample((300,)) for c in centres])
    y = torch.arange(3).repeat_interleave(300)
    pred = VMFMixture(3).fit(x).predict(x)
    # each true cluster maps to a single predicted label
    purity = sum(torch.bincount(pred[y == c], minlength=3).max().item() for c in range(3)) / len(y)
    assert purity > 0.98
