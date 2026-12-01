"""How a Gaussian process learns: prior, 3 observations, 12 observations.

Teaching figure. The data is a toy curve, not river data: a smooth seasonal
shape with one sharp peak, plus small Gaussian noise. The random seed is fixed,
so running this script reproduces gp_how_it_learns.png exactly.

Model
-----
f ~ GP(0, k), with the squared exponential kernel

    k(x, x') = sf^2 * exp(-(x - x')^2 / (2 * ell^2))

and observations y_i = f(x_i) + e_i, e_i ~ N(0, noise^2).

Given observed points X, y and test points X*, the posterior is Gaussian:

    mean = K*X (KXX + noise^2 I)^-1 y
    cov  = K** - K*X (KXX + noise^2 I)^-1 KX*

Each thin line in the figure is one sample from this posterior.

Run:  python gp_how_it_learns.py   (needs numpy and matplotlib)
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

SEED = 7
ELL = 0.07      # length scale: points closer than about ELL have strongly linked values
SF = 1.0        # signal standard deviation
NOISE = 0.04    # observation noise standard deviation
N_SAMPLES = 60  # posterior samples drawn per panel

OUT = Path(__file__).with_name("gp_how_it_learns.png")
rng = np.random.default_rng(SEED)


def k_se(a, b, ell=ELL, sf=SF):
    """Squared exponential kernel matrix between point sets a and b."""
    d = a[:, None] - b[None, :]
    return sf**2 * np.exp(-0.5 * (d / ell) ** 2)


def posterior(xs, xo, yo):
    """Posterior mean and covariance at xs given observations (xo, yo)."""
    if len(xo) == 0:  # no data: posterior = prior
        return np.zeros_like(xs), k_se(xs, xs)
    K = k_se(xo, xo) + NOISE**2 * np.eye(len(xo))
    Ks = k_se(xs, xo)
    L = np.linalg.cholesky(K)  # K = L L^T, stable way to apply K^-1
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yo))
    mean = Ks @ alpha
    v = np.linalg.solve(L, Ks.T)
    cov = k_se(xs, xs) - v.T @ v
    return mean, cov


def draw_samples(mean, cov, n):
    """n samples from N(mean, cov); small jitter keeps the Cholesky stable."""
    Lc = np.linalg.cholesky(cov + 1e-8 * np.eye(len(mean)))
    return mean[None, :] + (Lc @ rng.standard_normal((len(mean), n))).T


def truth(x):
    """Toy hidden function: seasonal wave, one sharp peak, slight downward trend."""
    return (0.6 * np.sin(2 * np.pi * 1.1 * x + 0.4)
            + 1.4 * np.exp(-0.5 * ((x - 0.80) / 0.045) ** 2)
            - 0.3 * x)


# ---------------- styling ----------------
BG = "#0a1a2f"
PANEL = LinearSegmentedColormap.from_list("panel", ["#0f223d", "#15315a"])
CMAP = LinearSegmentedColormap.from_list("gp", ["#3fa7d6", "#7bdff2", "#f2c14e", "#f78154"])


def draw_panel(ax, xs, xo, yo):
    mean, cov = posterior(xs, xo, yo)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    S = draw_samples(mean, cov, N_SAMPLES)
    sy = lambda y: 0.02 + 0.96 * (y + 3.2) / 6.4  # map function values to panel height

    for s in S:  # each sample coloured along x
        pts = np.column_stack([xs, sy(s)])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=CMAP, norm=plt.Normalize(0, 1),
                            linewidths=0.9, alpha=0.16, zorder=2)
        lc.set_array(xs[:-1])
        ax.add_collection(lc)
    ax.fill_between(xs, sy(mean - 2 * sd), sy(mean + 2 * sd), color="#7bdff2", alpha=0.10, lw=0, zorder=1)
    ax.plot(xs, sy(mean + 2 * sd), color="#7bdff2", alpha=0.35, lw=0.8, zorder=3)
    ax.plot(xs, sy(mean - 2 * sd), color="#7bdff2", alpha=0.35, lw=0.8, zorder=3)
    ax.plot(xs, sy(mean), color="white", lw=1.6, alpha=0.95, zorder=4)
    if len(xo):
        ax.scatter(xo, sy(yo), s=26, color="white", edgecolor="#f2c14e", linewidth=1.4, zorder=5)


def main():
    xs = np.linspace(0, 1, 600)
    x_all = np.array([0.08, 0.17, 0.27, 0.36, 0.45, 0.52, 0.61, 0.70, 0.78, 0.82, 0.88, 0.95])
    y_all = truth(x_all) + NOISE * rng.standard_normal(len(x_all))

    stages = [
        (np.array([], int), "No data: the prior",
         "Every smooth curve is possible.\nThe band is wide everywhere."),
        (np.array([2, 6, 9]), "3 observations",
         "The curves must pass near the points.\nUncertainty shrinks there, and only there."),
        (np.arange(12), "12 observations",
         "The band is tight where data is dense\nand opens again in the gaps."),
    ]

    fig = plt.figure(figsize=(12, 13.5), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.text(0.06, 0.965, "How a Gaussian process learns", color="white",
             fontsize=24, weight="bold", va="top")
    fig.text(0.06, 0.928, "Same model, more data. Each thin line is one plausible function; "
             "white is the mean, the shaded band is ±2 standard deviations.",
             color="#9fc9e8", fontsize=11.5, va="top")

    for i, (idx, title, note) in enumerate(stages):
        top = 0.88 - i * 0.29
        ax = fig.add_axes([0.06, top - 0.25, 0.88, 0.25])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.imshow(np.linspace(0, 1, 64)[:, None], aspect="auto", cmap=PANEL,
                  extent=[0, 1, 0, 1], zorder=0)
        draw_panel(ax, xs, x_all[idx], y_all[idx])
        ax.text(0.015, 0.93, title, color="white", fontsize=15, weight="bold", va="top", zorder=6)
        ax.text(0.015, 0.80, note, color="#cfe3f3", fontsize=11, va="top", zorder=6, linespacing=1.4)

    fig.text(0.06, 0.025, "Kernel: squared exponential, k(x, x') = exp(-(x - x')² / (2ℓ²)), ℓ = 0.07. "
             "Toy data. Posterior from conditioning a joint Gaussian on the observed points.",
             color="#7f9fbf", fontsize=9.5)
    fig.savefig(OUT, facecolor=BG)
    plt.close(fig)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
