# hyperspherical — von Mises–Fisher distributions in PyTorch

Directional data lives on a sphere: normalised embeddings, unit-norm features, orientations, directions of motion. This library provides the distributions needed to model it and to quantify uncertainty about it, as standard `torch.distributions` objects.

- **`VonMisesFisher(loc, concentration)`**: `log_prob`, `sample`, `rsample`, `mean`, `entropy`, batched, any dimension p.
- **`PowerSpherical(loc, concentration)`** (De Cao & Aziz, 2020): same role as the vMF, no Bessel functions, exact and fully reparameterisable sampling in any dimension.
- **`HypersphericalUniform(p)`** and closed-form KL divergences vMF ‖ vMF, vMF ‖ uniform and Power Spherical ‖ uniform, all registered with `torch.distributions.kl_divergence`.
- **`log_iv(v, x)`**: a stable, differentiable log modified Bessel function, the hard part of the vMF normaliser in high dimension.
- **`fit_vmf(x, weights)`**: maximum-likelihood mean direction and concentration (Banerjee approximation + Newton refinement).
- **`VMFMixture(k)`**: EM for mixtures of vMFs (soft movMF), for clustering normalised embeddings.

```python
import torch
from hyperspherical import VonMisesFisher, fit_vmf
mu = torch.nn.functional.normalize(torch.randn(128), dim=0)
d = VonMisesFisher(mu, torch.tensor(500.0))
x = d.sample((10000,))          # points on S^127
d.log_prob(x)                   # exact log-density
mu_hat, kappa_hat = fit_vmf(x)  # ≈ mu, ≈ 500
```

See `examples/quickstart.py` for a tour (density, fitting, KL, gradients, mixtures), and `CHANGELOG.md` for versions.

Install with `pip install -e .`, then see `examples/quickstart.py` for a tour (density, fitting, KL, gradients, mixtures) and `CHANGELOG.md` for versions.

## The numerical core

The vMF density on S^{p-1} is C_p(κ)·exp(κ μᵀx) with C_p(κ) = κ^{p/2−1} / ((2π)^{p/2} I_{p/2−1}(κ)). For p in the hundreds, I_{p/2−1}(κ) overflows or underflows double precision (I_511(0.01) ≈ 10^−2340). `log_iv` uses SciPy's exponentially scaled `ive` where it is representable and otherwise the uniform asymptotic (Debye) expansion with two correction terms. Against 50-digit `mpmath` values over v ∈ [0, 1023] and x ∈ [10⁻³, 5000], the **maximum relative error is 2.5 × 10⁻¹³**. Gradients use d/dx log I_v(x) = I_{v+1}(x)/I_v(x) + v/x and pass `torch.autograd.gradcheck`.

## Sampling and reparameterisation

Samples use Wood's (1994) rejection sampler for w = μᵀx, a uniform direction in the orthogonal complement, and a Householder reflection e₁ → μ. Sampled mean resultant lengths match the theoretical A_p(κ) = I_{p/2}/I_{p/2−1} to the third decimal from p = 3 to p = 1000 and κ = 1 to 1000; throughput ranges from about 22,000 samples/s (p = 1000) to millions per second (p = 3) on CPU.

`rsample` is differentiable with respect to both the mean direction and κ in every dimension. For **p = 3**, w has a closed-form inverse CDF. For **p ≠ 3**, κ gets **implicit reparameterisation gradients** (Figurnov, Mohamed & Mnih, 2018): differentiating F(w; κ) = u gives dw/dκ = −(∂F/∂κ)/f(w; κ), with ∂F/∂κ(w) = ∫₋₁ʷ (t − A_p(κ)) f(t) dt evaluated on an adaptive grid. The pathwise gradient of E[w] matches the analytic dA_p/dκ = 1 − A² − (p−1)A/κ, and the gradient of an expected loss matches central finite differences, both within a few percent (tests).

## Power Spherical: a Bessel-free alternative

For Power Spherical, t = μᵀx follows 2·Beta(α, β) − 1 with α = (d−1)/2 + κ and β = (d−1)/2, so sampling needs no rejection step and the pathwise gradient in κ exists in every dimension (checked against the analytic derivative of E[μᵀx] = κ/(κ+d−1)). At matched mean resultant length, its samples agree with the target to the third decimal, and on CPU it samples at a similar speed to the vMF (4.7M/s in d = 3, 450k/s in d = 64, 24k/s in d = 1000). Its real advantage is gradients: use it when κ must be learned by backpropagation in high dimension.

## Results (`python run_all.py`, about 1 minute on CPU)

**Maximum likelihood.** κ̂ is within 0.5% of the true value whenever the signal exceeds sampling noise. At very low concentration in high dimension (p = 1000, κ = 1), the empirical mean length is dominated by its finite-sample floor ≈ 1/√n, so κ̂ is biased upward (7.1 instead of 1 with n = 20,000). That is a property of the estimator, not a bug, and a reason to report uncertainty on κ̂ itself.

**Clustering** (scikit-learn digits, centred and L2-normalised, adjusted Rand index): k-means 0.666, k-means on normalised data 0.671, vMF mixture 0.640. On this small, fairly isotropic dataset the mixture gives no gain; its advantage is a likelihood and per-cluster concentrations, not raw accuracy.

**Uncertainty: vMF probabilistic embeddings.** A small network predicts a mean direction μ and a concentration κ; classes are fixed unit prototypes, and training maximises the vMF likelihood of the true prototype. κ then acts as a confidence score:

| Input noise σ | Accuracy | Median κ | AUROC of κ for correct vs wrong |
|---|---|---|---|
| 0 (in distribution) | 0.986 | 451 | **0.861** |
| 0.3 | 0.910 | 456 | 0.605 |
| 0.6 | 0.631 | 468 | 0.537 |
| 1.0 | 0.389 | 497 | 0.535 |

In distribution, κ separates correct from wrong predictions well (AUROC 0.86; the high-κ half is 100% accurate). Under input corruption, though, κ does **not** fall: the model stays confidently wrong, the well-known failure of a single learned confidence head on distribution shift.

**A deep ensemble of 5 vMF heads fixes the ranking problem.** Disagreement between members, 1 − ‖mean predicted direction‖, grows 26-fold as noise increases (0.0037 → 0.0969), and it ranks errors much better than κ at every noise level:

| Input noise σ | Ensemble accuracy | Mean disagreement | AUROC (agreement → correct) | AUROC of single-model κ |
|---|---|---|---|---|
| 0 | 0.979 | 0.0037 | **0.973** | 0.861 |
| 0.3 | 0.765 | 0.0441 | **0.836** | 0.605 |
| 0.6 | 0.469 | 0.0819 | **0.693** | 0.537 |
| 1.0 | 0.293 | 0.0969 | **0.605** | 0.535 |

(The ensemble members were trained without the input-noise augmentation used for the single model, so their accuracy under noise is lower; the comparison of interest is the uncertainty ranking.)

![vMF samples on S²](results/vmf_samples_s2.png)

## Roadmap

- ~~Implicit reparameterisation gradients for κ in any dimension~~ (done in 0.3.0). Next: a vectorised, GPU-friendly version of the implicit gradient.
- ~~KL divergence between two vMFs~~ and ~~Power Spherical distribution~~ (done in 0.2.0). Next: Bingham and angular central Gaussian distributions for axial data.
- GPU-native `log_iv` (the current forward pass computes on CPU through SciPy).
- Uncertainty toolkit: ~~vMF ensembles~~ (example in 0.3.0), calibration metrics on the sphere, out-of-distribution scores.

## Run it

```bash
pip install -r requirements.txt && pip install -e .
pytest -q            # 37 tests: Bessel accuracy and gradients, normalisation, samplers, MLE, reparameterisation, KL (closed form vs Monte Carlo), Power Spherical, mixtures
python run_all.py    # validation tables, clustering and uncertainty demos
```

## Author

Imene Guizani — github.com/imene020
