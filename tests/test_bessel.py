import numpy as np
import pytest
import torch
from scipy import special
from hyperspherical import log_iv, bessel_ratio


@pytest.mark.parametrize("v", [0.0, 0.5, 1.0, 7.0, 31.0])
@pytest.mark.parametrize("x", [1e-3, 0.5, 10.0, 300.0])
def test_matches_scipy_where_representable(v, x):
    ref = np.log(special.ive(v, x)) + x
    got = log_iv(v, torch.tensor(x, dtype=torch.float64)).item()
    assert abs(got - ref) <= 1e-10 * max(1.0, abs(ref))


def test_large_order_matches_high_precision():
    mp = pytest.importorskip("mpmath")
    for v, x in [(511, 0.01), (511, 30.0), (1023, 200.0)]:
        ref = float(mp.log(mp.besseli(v, x)))
        got = log_iv(v, torch.tensor(x, dtype=torch.float64)).item()
        assert abs(got - ref) / abs(ref) < 1e-12


def test_gradient():
    x = torch.tensor([0.3, 2.0, 40.0, 900.0], dtype=torch.float64, requires_grad=True)
    for v in [0.5, 4.0, 255.0]:
        assert torch.autograd.gradcheck(lambda t: log_iv(v, t), (x,))


def test_ratio_in_unit_interval():
    a = bessel_ratio(63.0, torch.logspace(-3, 4, 50, dtype=torch.float64))
    assert ((a > 0) & (a < 1)).all() and (a.diff() > 0).all()
