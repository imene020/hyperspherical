# Changelog

## 0.3.0 (13 Dec 2026)
- Implicit reparameterisation gradients for the vMF concentration in any dimension (Figurnov et al., 2018).
- Deep-ensemble uncertainty example: ensemble disagreement vs a single learned concentration under input noise.
- `examples/quickstart.py`, `pyproject.toml` (installable with `pip install -e .`).

## 0.2.0 (11 Dec 2026)
- Closed-form KL divergence between two vMFs, registered with `torch.distributions.kl_divergence`.
- Power Spherical distribution (De Cao & Aziz, 2020) with entropy and KL to the uniform distribution.
- Benchmark of vMF vs Power Spherical at matched mean resultant length.

## 0.1.0 (11 Dec 2026)
- `VonMisesFisher` distribution: log-density, Wood's sampler with Householder reflection, mean, entropy.
- Stable, differentiable `log_iv` (SciPy + Debye expansion).
- `HypersphericalUniform`, `fit_vmf` (MLE), `VMFMixture` (EM).
