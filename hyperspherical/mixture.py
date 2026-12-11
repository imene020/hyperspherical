"""Mixture of von Mises–Fisher distributions fitted by EM (soft movMF,
Banerjee et al., 2005): clustering for L2-normalised embeddings."""
import torch
from .vmf import VonMisesFisher
from .fit import fit_vmf


class VMFMixture:
    def __init__(self, k, n_iter=100, tol=1e-6, seed=0):
        self.k, self.n_iter, self.tol, self.seed = k, n_iter, tol, seed

    def fit(self, x):
        x = (x / x.norm(dim=-1, keepdim=True)).double()
        g = torch.Generator().manual_seed(self.seed)
        n = x.shape[0]
        # k-means++-style init on cosine distance
        idx = [int(torch.randint(n, (1,), generator=g))]
        for _ in range(1, self.k):
            d = (1 - x @ x[idx].T).min(1).values.clamp_min(0)
            idx.append(int(torch.multinomial(d / d.sum(), 1, generator=g)))
        self.mu = x[idx].clone()
        self.kappa = torch.full((self.k,), 10.0, dtype=x.dtype)
        self.pi = torch.full((self.k,), 1 / self.k, dtype=x.dtype)
        prev = -float("inf")
        for _ in range(self.n_iter):
            logp = torch.stack([VonMisesFisher(self.mu[j], self.kappa[j]).log_prob(x) for j in range(self.k)], 1) + self.pi.log()
            ll = torch.logsumexp(logp, 1)
            r = (logp - ll.unsqueeze(1)).exp()
            for j in range(self.k):
                self.mu[j], self.kappa[j] = fit_vmf(x, r[:, j])
            self.pi = r.mean(0).clamp_min(1e-12)
            cur = ll.mean().item()
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.loglik_ = cur
        return self

    def predict(self, x):
        x = (x / x.norm(dim=-1, keepdim=True)).double()
        logp = torch.stack([VonMisesFisher(self.mu[j], self.kappa[j]).log_prob(x) for j in range(self.k)], 1) + self.pi.log()
        return logp.argmax(1)
