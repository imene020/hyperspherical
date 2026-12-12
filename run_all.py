"""Validation and demos; writes results/REPORT.md, results/metrics.json and figures.

    python run_all.py          # about 2 minutes on a laptop CPU
    python run_all.py --quick
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import train_test_split

from hyperspherical import log_iv, VonMisesFisher, PowerSpherical, fit_vmf, VMFMixture

OUT = Path("results"); D = torch.float64


def bessel_accuracy():
    try:
        import mpmath as mp
    except ImportError:
        return None
    worst = 0.0
    for v in [0, 0.5, 4, 31, 63, 255, 511, 1023]:
        for x in [1e-3, 0.1, 1, 10, 100, 1000, 5000]:
            ref = float(mp.log(mp.besseli(v, x)))
            got = log_iv(v, torch.tensor(x, dtype=D)).item()
            worst = max(worst, abs(got - ref) / max(1.0, abs(ref)))
    return worst


def sampler_check(n):
    rows = []
    for p in [3, 10, 100, 1000]:
        for k in [1.0, 10.0, 100.0, 1000.0]:
            d = VonMisesFisher(torch.eye(p, dtype=D)[0], torch.tensor(k, dtype=D))
            t = time.perf_counter(); s = d.sample((n,)); dt = time.perf_counter() - t
            mu_hat, k_hat = fit_vmf(s)
            rows.append({"p": p, "kappa": k, "mean_len_sample": s.mean(0).norm().item(),
                         "mean_len_theory": d.mean.norm().item(), "kappa_mle": k_hat.item(),
                         "samples_per_s": n / dt})
    return rows


def vmf_vs_power_spherical(n):
    """Same mean resultant length, two families: sampling speed and agreement."""
    rows = []
    for p in [3, 64, 1000]:
        k = 50.0
        v = VonMisesFisher(torch.eye(p, dtype=D)[0], torch.tensor(k, dtype=D))
        target = v.mean.norm().item()
        # Power Spherical concentration with the same mean length: (a-b)/(a+b) = target
        kp = target * (p - 1) / (1 - target)
        ps = PowerSpherical(torch.eye(p, dtype=D)[0], torch.tensor(kp, dtype=D))
        t = time.perf_counter(); v.sample((n,)); tv = time.perf_counter() - t
        t = time.perf_counter(); s = ps.sample((n,)); tp = time.perf_counter() - t
        rows.append({"p": p, "vmf_kappa": k, "ps_kappa": kp, "mean_len": target,
                     "ps_sample_mean_len": s.mean(0).norm().item(),
                     "vmf_samples_per_s": n / tv, "ps_samples_per_s": n / tp})
    return rows


def clustering():
    X, y = load_digits(return_X_y=True)
    X = X - X.mean(0)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    res = {}
    res["kmeans_raw"] = adjusted_rand_score(y, KMeans(10, n_init=10, random_state=0).fit_predict(X))
    res["spherical_kmeans_proxy"] = adjusted_rand_score(y, KMeans(10, n_init=10, random_state=0).fit_predict(Xn))
    best = max((VMFMixture(10, seed=s).fit(torch.tensor(Xn)) for s in range(5)), key=lambda m: m.loglik_)
    res["vmf_mixture"] = adjusted_rand_score(y, best.predict(torch.tensor(Xn)).numpy())
    res["vmf_kappas"] = sorted(round(k, 1) for k in best.kappa.tolist())
    return res


class Net(nn.Module):
    def __init__(self, d_in, d_emb=16):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.mu = nn.Linear(128, d_emb)
        self.k = nn.Linear(128, 1)

    def forward(self, x):
        h = self.f(x)
        return F.normalize(self.mu(h), dim=-1), F.softplus(self.k(h)).squeeze(-1) + 1.0


def uncertainty(epochs):
    """Probabilistic embeddings: the network predicts a vMF over directions;
    classes are fixed unit prototypes. The training loss is the negative
    log-likelihood of the true prototype under the predicted vMF, so the
    concentration kappa learns how confident each prediction should be."""
    torch.manual_seed(0)
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    Xtr, Xte, ytr, yte = map(torch.tensor, (Xtr, Xte, ytr, yte))
    protos = F.normalize(torch.randn(10, 16), dim=-1)
    net = Net(64); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        idx = torch.randint(len(Xtr), (256,))
        xb = Xtr[idx] + 0.25 * torch.rand(1) * torch.randn_like(Xtr[idx])  # mild input noise for calibration
        mu, k = net(xb)
        loss = -VonMisesFisher(mu.double(), k.double()).log_prob(protos[ytr[idx]].double()).mean()
        loss.backward(); opt.step()
    net.eval()
    out = {}
    for noise in [0.0, 0.3, 0.6, 1.0]:
        g = torch.Generator().manual_seed(1)
        xt = Xte + noise * torch.randn(Xte.shape, generator=g)
        with torch.no_grad():
            mu, k = net(xt)
        pred = (mu @ protos.T).argmax(1)
        correct = (pred == yte).numpy()
        kk = k.numpy()
        lo = kk <= np.median(kk)
        out[f"{noise:g}"] = {"accuracy": float(correct.mean()), "median_kappa": float(np.median(kk)),
                             "auroc_kappa_vs_correct": float(roc_auc_score(correct, kk)) if 0 < correct.mean() < 1 else None,
                             "acc_low_kappa_half": float(correct[lo].mean()), "acc_high_kappa_half": float(correct[~lo].mean())}
    return out


def uncertainty_ensemble(epochs, m=5):
    """Deep ensemble of vMF heads: train m networks with different seeds and
    measure their disagreement, 1 - ||mean of the predicted directions||.
    Unlike a single learned kappa, disagreement should grow under shift."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    Xtr, Xte, ytr, yte = map(torch.tensor, (Xtr, Xte, ytr, yte))
    torch.manual_seed(0)
    protos = F.normalize(torch.randn(10, 16), dim=-1)
    nets = []
    for seed in range(m):
        torch.manual_seed(100 + seed)
        net = Net(64); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad(); idx = torch.randint(len(Xtr), (256,))
            mu, k = net(Xtr[idx])
            (-VonMisesFisher(mu.double(), k.double()).log_prob(protos[ytr[idx]].double()).mean()).backward(); opt.step()
        net.eval(); nets.append(net)
    out = {}
    for noise in [0.0, 0.3, 0.6, 1.0]:
        g = torch.Generator().manual_seed(1)
        xt = Xte + noise * torch.randn(Xte.shape, generator=g)
        with torch.no_grad():
            mus = torch.stack([n(xt)[0] for n in nets])
        mbar = mus.mean(0)
        dis = (1 - mbar.norm(dim=-1)).numpy()
        pred = (F.normalize(mbar, dim=-1) @ protos.T).argmax(1)
        correct = (pred == yte).numpy()
        out[f"{noise:g}"] = {"accuracy": float(correct.mean()), "mean_disagreement": float(dis.mean()),
                             "auroc_agreement_vs_correct": float(roc_auc_score(correct, -dis)) if 0 < correct.mean() < 1 else None}
    return out


def figures(samp):
    torch.manual_seed(0)
    fig = plt.figure(figsize=(9, 3.2))
    for i, k in enumerate([1.0, 10.0, 100.0]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        s = VonMisesFisher(torch.tensor([0., 0., 1.], dtype=D), torch.tensor(k, dtype=D)).sample((1500,)).numpy()
        ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=2, alpha=.5)
        ax.set_title(f"κ = {k:g}"); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    plt.tight_layout(); plt.savefig(OUT / "vmf_samples_s2.png", dpi=130); plt.close()


def main(quick):
    OUT.mkdir(exist_ok=True)
    res = {"bessel_max_rel_error_vs_mpmath": bessel_accuracy(),
           "sampler": sampler_check(5000 if quick else 20000),
           "vmf_vs_power_spherical": vmf_vs_power_spherical(5000 if quick else 20000),
           "clustering_digits_ari": clustering(),
           "uncertainty_digits": uncertainty(300 if quick else 2000),
           "uncertainty_ensemble_digits": uncertainty_ensemble(300 if quick else 1500)}
    figures(res["sampler"])
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    L = ["# Results", "", f"Max relative error of log I_v(x) vs mpmath on v ∈ [0, 1023], x ∈ [1e-3, 5000]: **{res['bessel_max_rel_error_vs_mpmath']:.1e}**", "",
         "## Sampler and MLE", "", "| p | κ | mean length (samples) | mean length (theory) | κ̂ (MLE) | samples/s |", "|---|---|---|---|---|---|"]
    for r in res["sampler"]:
        L.append(f"| {r['p']} | {r['kappa']:g} | {r['mean_len_sample']:.4f} | {r['mean_len_theory']:.4f} | {r['kappa_mle']:.1f} | {r['samples_per_s']:,.0f} |")
    L += ["", "## vMF vs Power Spherical (matched mean length)", "", "| p | vMF κ | PS κ | mean length | PS sample mean length | vMF samples/s | PS samples/s |", "|---|---|---|---|---|---|---|"]
    for r in res["vmf_vs_power_spherical"]:
        L.append(f"| {r['p']} | {r['vmf_kappa']:g} | {r['ps_kappa']:.1f} | {r['mean_len']:.4f} | {r['ps_sample_mean_len']:.4f} | {r['vmf_samples_per_s']:,.0f} | {r['ps_samples_per_s']:,.0f} |")
    c = res["clustering_digits_ari"]
    L += ["", "## Clustering (sklearn digits, 10 classes, adjusted Rand index)", "",
          f"| k-means (raw) | k-means (L2-normalised) | vMF mixture (EM) |", "|---|---|---|",
          f"| {c['kmeans_raw']:.3f} | {c['spherical_kmeans_proxy']:.3f} | {c['vmf_mixture']:.3f} |", "",
          "## Uncertainty: vMF probabilistic embeddings (digits, 40% test)", "",
          "| Input noise σ | Accuracy | Median κ | AUROC (κ → correct) | Acc. low-κ half | Acc. high-κ half |", "|---|---|---|---|---|---|"]
    for n, r in res["uncertainty_digits"].items():
        au = "–" if r["auroc_kappa_vs_correct"] is None else f"{r['auroc_kappa_vs_correct']:.3f}"
        L.append(f"| {n} | {r['accuracy']:.3f} | {r['median_kappa']:.1f} | {au} | {r['acc_low_kappa_half']:.3f} | {r['acc_high_kappa_half']:.3f} |")
    L += ["", "## Deep ensemble of vMF heads (5 networks)", "", "| Input noise σ | Ensemble accuracy | Mean disagreement | AUROC (agreement → correct) |", "|---|---|---|---|"]
    for n, r in res["uncertainty_ensemble_digits"].items():
        au = "–" if r["auroc_agreement_vs_correct"] is None else f"{r['auroc_agreement_vs_correct']:.3f}"
        L.append(f"| {n} | {r['accuracy']:.3f} | {r['mean_disagreement']:.4f} | {au} |")
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
