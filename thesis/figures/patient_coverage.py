"""Which Bassez patients can the model reach? Prior predictive vs (current) posterior predictive.

Usage (on a compute node):
    python patient_coverage.py <run_dir> [t]
    e.g. python patient_coverage.py ../../ABM_Validation/120826_run
<run_dir>/BIOKEY_1/prior_predictive_simulations.csv  -> prior draws
<run_dir>/BIOKEY_1/abc.db                            -> accepted particles of generation t (default: last)
Writes <run_dir>/BIOKEY_1/patient_coverage.png and patient_coverage.csv.

Distance = Hellinger over the 9 renormalised fractions (as in abc_smc_tme.py).
In sqrt-fraction space Euclidean distance = sqrt(2) x Hellinger, so the PCA map uses sqrt-fractions.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS = ["Cancer_cells", "M1_like", "M2_like", "CD8_Effector", "CD8_Exhausted",
        "CD8_Naive", "CD4_Helper", "CD4_Treg", "CD4_Naive"]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../../ABM_Validation/Bassez_counts/observed_fractions.csv")
CAPTURE = 0.15   # "captured" if the nearest simulation is within this Hellinger distance


def hellinger_matrix(A, B):
    """Hellinger distance between every row of A (n x 9) and every row of B (m x 9)."""
    sa, sb = np.sqrt(np.clip(A, 0, None)), np.sqrt(np.clip(B, 0, None))
    return np.sqrt(0.5 * ((sa[:, None, :] - sb[None, :, :]) ** 2).sum(-1))


def load_posterior(d, t=None):
    import pyabc
    h = pyabc.History("sqlite:///" + os.path.join(d, "abc.db"))
    t = h.max_t if t is None else t
    w, ss = h.get_weighted_sum_stats(t=t)
    return pd.DataFrame(ss)[KEYS].values, np.asarray(w), t


def main(run_dir, t=None):
    d = os.path.join(run_dir, "BIOKEY_1")
    obs = pd.read_csv(DATA).set_index("Patient_ID")[KEYS]
    obs = obs.div(obs.sum(axis=1), axis=0)
    obs = obs.sort_values("Cancer_cells")
    prior = pd.read_csv(os.path.join(d, "prior_predictive_simulations.csv"))[KEYS].values
    has_post = os.path.exists(os.path.join(d, "abc.db"))   # prior-check-only folders have no posterior
    post, w, t = load_posterior(d, t) if has_post else (np.empty((0, len(KEYS))), None, None)

    Hp = hellinger_matrix(obs.values, prior)
    Hq = hellinger_matrix(obs.values, post) if has_post else np.full((len(obs), 1), np.nan)
    # percentile of each observed fraction within the prior draws (0 or 100 = outside the range)
    pct = pd.DataFrame({k: [(prior[:, j] < v).mean() * 100 for v in obs[k]] for j, k in enumerate(KEYS)},
                       index=obs.index)
    out = pd.DataFrame({"cancer_obs": obs.Cancer_cells,
                        "best_H_prior": Hp.min(1), "n_prior_within": (Hp < CAPTURE).sum(1),
                        "best_H_post": Hq.min(1), "n_post_within": (Hq < CAPTURE).sum(1),
                        "n_cat_inside_prior_90": ((pct >= 5) & (pct <= 95)).sum(1)}, index=obs.index)
    out.to_csv(os.path.join(d, "patient_coverage.csv"))
    print(out.round(3).to_string())
    print(f"captured (best H < {CAPTURE}): prior {(out.best_H_prior < CAPTURE).sum()}/{len(out)}, "
          f"posterior t={t} {(out.best_H_post < CAPTURE).sum()}/{len(out)}")

    # ---- figure
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], hspace=0.35, wspace=0.25)

    # A: PCA map of compositions (sqrt-fractions); axes fitted on prior + patients
    ax = fig.add_subplot(gs[:, 0])
    X = np.sqrt(np.clip(np.vstack([prior, obs.values]), 0, None))
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    proj = lambda M: (np.sqrt(np.clip(M, 0, None)) - mu) @ Vt[:2].T
    P, Q, O = proj(prior), proj(post), proj(obs.values)
    ax.scatter(*P.T, s=10, c="0.75", label=f"prior predictive (n={len(P)})")
    ax.scatter(*Q.T, s=6, c="tab:blue", alpha=0.25, label=f"posterior, generation {t} (n={len(Q)})")
    cap = out.best_H_prior.values < CAPTURE
    ax.scatter(*O[cap].T, s=90, marker="*", c="tab:green", edgecolor="k", zorder=5,
               label=f"patient, nearest prior draw H < {CAPTURE}")
    ax.scatter(*O[~cap].T, s=90, marker="X", c="tab:red", edgecolor="k", zorder=5,
               label=f"patient, nearest prior draw H >= {CAPTURE}")
    for (x, y), pid in zip(O, obs.index):
        ax.annotate(pid.replace("BIOKEY_", "B"), (x, y), xytext=(5, 4), textcoords="offset points",
                    fontsize=9, fontweight="bold")
    # loadings: direction in which each category increases
    L = Vt[:2].T * (np.abs(P).max() * 0.9)
    for j, k in enumerate(KEYS):
        if np.hypot(*L[j]) > 0.25 * np.abs(L).max():
            ax.annotate("", xy=L[j], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))
            ax.text(*(L[j] * 1.08), k, fontsize=8, color="0.3", ha="center")
    ax.set_xlabel("PC1 (sqrt-fractions)")
    ax.set_ylabel("PC2 (sqrt-fractions)")
    ax.set_title("A. Patient compositions vs simulated compositions", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="best")

    # B: nearest-simulation Hellinger distance per patient
    ax = fig.add_subplot(gs[0, 1])
    y = np.arange(len(out))
    ax.barh(y + 0.2, out.best_H_prior, 0.4, color="0.6", label="nearest prior draw")
    ax.barh(y - 0.2, out.best_H_post, 0.4, color="tab:blue", label=f"nearest posterior particle (t={t})")
    ax.axvline(CAPTURE, color="k", ls="--", lw=1)
    ax.text(CAPTURE, len(out) - 0.4, f" H = {CAPTURE}", fontsize=8, va="bottom")
    ax.set_yticks(y, [f"{p.replace('BIOKEY_', 'B')} ({c:.2f})" for p, c in zip(out.index, out.cancer_obs)])
    ax.set_xlabel("Hellinger distance to nearest simulation")
    ax.set_title("B. How close the model gets (patient, cancer fraction)", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")

    # C: where each observed fraction sits in the prior predictive
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(pct.values, cmap="RdBu_r", vmin=0, vmax=100, aspect="auto")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            ax.text(j, i, "out" if v in (0, 100) else f"{v:.0f}", ha="center", va="center", fontsize=7,
                    fontweight="bold" if (v < 5 or v > 95) else "normal")
    ax.set_xticks(range(len(KEYS)), KEYS, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(pct)), [p.replace("BIOKEY_", "B") for p in pct.index], fontsize=8)
    ax.set_title("C. Percentile of observed fraction in prior predictive (bold: outside 5-95)",
                 loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label="percentile")

    fig.suptitle(f"Patient coverage: {os.path.basename(os.path.normpath(run_dir))}", fontsize=13)
    fig.savefig(os.path.join(d, "patient_coverage.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
