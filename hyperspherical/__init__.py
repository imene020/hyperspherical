"""Hyperspherical distributions in PyTorch: von Mises–Fisher, uniform on the
sphere, vMF mixtures, maximum-likelihood fitting and KL divergences."""
from .bessel import log_iv, bessel_ratio
from .vmf import VonMisesFisher
from .uniform import HypersphericalUniform
from .fit import fit_vmf, approx_kappa
from .mixture import VMFMixture

__all__ = ["log_iv", "bessel_ratio", "VonMisesFisher", "HypersphericalUniform",
           "fit_vmf", "approx_kappa", "VMFMixture"]
__version__ = "0.1.0"
