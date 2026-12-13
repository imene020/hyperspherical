"""Quick tour of the library: density, sampling, fitting, KL, gradients.

    python examples/quickstart.py
"""
import torch
from torch.distributions import kl_divergence
from hyperspherical import VonMisesFisher, PowerSpherical, HypersphericalUniform, fit_vmf, VMFMixture

torch.manual_seed(0)
p = 64
mu = torch.nn.functional.normalize(torch.randn(p, dtype=torch.float64), dim=0)

# 1. A vMF on S^63 and its basic quantities
d = VonMisesFisher(mu, torch.tensor(200.0, dtype=torch.float64))
x = d.sample((5000,))
print("mean resultant length (theory vs samples):", d.mean.norm().item(), x.mean(0).norm().item())
print("entropy:", d.entropy().item())

# 2. Maximum-likelihood fit
mu_hat, k_hat = fit_vmf(x)
print("fitted kappa:", k_hat.item(), " cos(mu, mu_hat):", (mu @ mu_hat).item())

# 3. KL divergences
other = VonMisesFisher(torch.roll(mu, 1), torch.tensor(50.0, dtype=torch.float64))
print("KL(vMF || vMF):", kl_divergence(d, other).item())
print("KL(vMF || uniform):", kl_divergence(d, HypersphericalUniform(p)).item())

# 4. Gradients through sampling in kappa (implicit reparameterisation, any dimension)
k = torch.tensor(30.0, dtype=torch.float64, requires_grad=True)
loss = (VonMisesFisher(mu, k).rsample((2000,)) @ mu).mean()
loss.backward()
print("d E[mu·x] / d kappa:", k.grad.item())

# 5. Power Spherical: same role, Bessel-free, fully reparameterisable
ps = PowerSpherical(mu, torch.tensor(80.0, dtype=torch.float64))
print("Power Spherical mean length:", ps.mean.norm().item())

# 6. Clustering normalised embeddings with a vMF mixture
centres = torch.eye(p, dtype=torch.float64)[:3]
data = torch.cat([VonMisesFisher(c, torch.tensor(40.0, dtype=torch.float64)).sample((200,)) for c in centres])
labels = VMFMixture(3).fit(data).predict(data)
print("cluster sizes:", torch.bincount(labels).tolist())
