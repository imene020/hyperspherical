import torch
from hyperspherical import VonMisesFisher, bessel_ratio

D = torch.float64


def dA_dk(p, k):
    a = bessel_ratio(p / 2 - 1, torch.tensor(k, dtype=D)).item()
    return 1 - a * a - (p - 1) / k * a


def test_implicit_gradient_matches_derivative_of_mean():
    torch.manual_seed(0)
    for p, k0 in [(5, 3.0), (10, 5.0), (64, 100.0)]:
        k = torch.tensor(k0, dtype=D, requires_grad=True)
        mu = torch.zeros(p, dtype=D); mu[0] = 1
        s = VonMisesFisher(mu, k).rsample((100000,))
        s[:, 0].mean().backward()
        exact = dA_dk(p, k0)
        assert abs(k.grad.item() - exact) / abs(exact) < 0.05, (p, k0, k.grad.item(), exact)


def test_gradient_of_expected_loss_matches_finite_differences():
    # L(k) = E[(muᵀx - 0.5)²]; compare the pathwise estimate with central finite differences of the exact value
    p, k0, h = 8, 6.0, 1e-4
    def exact(kv):
        a = bessel_ratio(p / 2 - 1, torch.tensor(kv, dtype=D)).item()
        # E[w²] for vMF: 1 - (p-1) A / k
        ew2 = 1 - (p - 1) * a / kv
        return ew2 - a + 0.25
    fd = (exact(k0 + h) - exact(k0 - h)) / (2 * h)
    torch.manual_seed(1)
    k = torch.tensor(k0, dtype=D, requires_grad=True)
    mu = torch.zeros(p, dtype=D); mu[0] = 1
    w = VonMisesFisher(mu, k).rsample((200000,))[:, 0]
    ((w - 0.5) ** 2).mean().backward()
    assert abs(k.grad.item() - fd) / abs(fd) < 0.05
