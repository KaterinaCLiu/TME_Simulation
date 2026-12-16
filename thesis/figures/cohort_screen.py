#!/usr/bin/env python
"""
Per-patient vs shared parameter screen for a cohort prior check.

For each patient, take the K prior draws whose simulated composition is closest
(Hellinger) to that patient's observed Pre composition, and ask whether the
parameter values those draws prefer differ between patients.

  specificity = SD across patients of the per-patient nearest-draw means
                --------------------------------------------------------
                mean within-patient SD of the nearest-draw values
  (both on parameter values scaled to [0, 1] of the sampled range)

A parameter with specificity >> 1 and a small Kruskal-Wallis p across patients
has to be fitted per patient; one near 0 with a large p can be shared.

Usage (compute node; no multiprocessing, so stdin is fine but a file is cleaner):
    python cohort_screen.py <prior_check_dir> [--k 20] [--out-dir DIR]

e.g.
    srun -p scu-cpu -c 2 --mem=8G -t 00:20:00 bash -c \
      'source ~/.bashrc && conda activate abm && cd .../thesis/figures && \
       MPLBACKEND=Agg python cohort_screen.py ../../ABM_Validation/121526_cohortcheck6'

Writes into <out-dir> (default: the check folder's BIOKEY_1/):
    cohort_screen.png / .pdf   figure: per-patient value per parameter
    cohort_screen_stats.csv    per-parameter specificity, Kruskal-Wallis H and p
    cohort_screen_values.csv   the per-patient nearest-draw mean of every parameter

Caveat (12/13/26): the nearest-draw screen favours parameters with big effects on
the overall composition. A parameter that only moves a small category (M1/M2) can
look shareable here; confirm with the shared-value cost test before fixing it.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal

KEYS = ["Cancer_cells", "M1_like", "M2_like", "CD8_Effector", "CD8_Exhausted",
        "CD8_Naive", "CD4_Helper", "CD4_Treg", "CD4_Naive"]

HERE = os.path.dirname(os.path.abspath(__file__))
VALID = os.path.join(HERE, "..", "..", "ABM_Validation")
OBS_PRE = os.path.join(VALID, "Bassez_counts", "observed_fractions.csv")
OBS_ON = os.path.join(VALID, "Bassez_counts", "observed_fractions_on.csv")

# Categorical slots 1-3 of the validated default palette (light surface).
# Expansion status is also encoded by marker shape so the figure survives
# grayscale printing and colour-vision deficiency.
STYLE = {
    "E":   ("#257de0", "o", "Expander"),
    "NE":  ("#f47230", "s", "Non-expander"),
    "n/a": ("#00b894", "^", "No label"),
}
INK = "#191919"
INK_SOFT = "#666666"
P_SHARED = 0.05          # Kruskal-Wallis p above this -> shareable


def hellinger(sims, obs):
    """sims (n, 9) and obs (9,), both rows summing to 1."""
    return np.sqrt(np.clip(1.0 - np.sqrt(sims * obs).sum(axis=1), 0.0, None))


def load_expansion():
    """{patient: 'E' | 'NE' | 'n/a'} from the On table, if it has the column."""
    try:
        on = pd.read_csv(OBS_ON, index_col=0)
    except OSError:
        return {}
    if "expansion" not in on.columns:
        return {}
    return {p: str(v).strip().upper() if str(v).strip().upper() in ("E", "NE") else "n/a"
            for p, v in on["expansion"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check_dir", help="prior-check folder (holds BIOKEY_1/prior_predictive_simulations.csv)")
    ap.add_argument("--k", type=int, default=20, help="nearest draws per patient (default 20)")
    ap.add_argument("--out-dir", default=None, help="where to write (default <check_dir>/BIOKEY_1)")
    args = ap.parse_args()

    sim_path = os.path.join(args.check_dir, "BIOKEY_1", "prior_predictive_simulations.csv")
    if not os.path.exists(sim_path):
        sys.exit(f"no prior-predictive simulations at {sim_path}")
    out_dir = args.out_dir or os.path.join(args.check_dir, "BIOKEY_1")
    os.makedirs(out_dir, exist_ok=True)

    draws = pd.read_csv(sim_path)
    n_raw = len(draws)
    draws = draws[~(draws[KEYS] < 0).any(axis=1)].reset_index(drop=True)   # model() returned -1
    params = [c for c in draws.columns if c.startswith("par_")]
    if not params:
        sys.exit("no par_* columns: not a prior-check simulations file")
    sims = draws[KEYS].div(draws[KEYS].sum(axis=1), axis=0).values

    obs = pd.read_csv(OBS_PRE, index_col=0)[KEYS]
    obs = obs.div(obs.sum(axis=1), axis=0)
    expansion = load_expansion()

    # Scale each parameter to [0, 1] of its sampled range so specificity is comparable.
    lo = draws[params].min()
    hi = draws[params].max()
    span = (hi - lo).replace(0, np.nan)
    scaled = (draws[params] - lo) / span

    k = min(args.k, len(draws))
    nearest, means, best_h = {}, {}, {}
    for patient in obs.index:
        h = hellinger(sims, obs.loc[patient].values)
        idx = np.argsort(h)[:k]
        nearest[patient] = idx
        means[patient] = scaled.iloc[idx].mean()
        best_h[patient] = h.min()

    value_tbl = pd.DataFrame(means).T                      # patients x parameters, scaled
    raw_tbl = pd.DataFrame({p: draws[params].iloc[i].mean() for p, i in nearest.items()}).T

    rows = []
    for par in params:
        per_patient = [scaled[par].iloc[i].dropna().values for i in nearest.values()]
        between = value_tbl[par].std(ddof=1)
        within = float(np.mean([v.std(ddof=1) for v in per_patient]))
        try:
            H, p = kruskal(*per_patient)
        except ValueError:                                  # identical values
            H, p = np.nan, 1.0
        rows.append({"parameter": par[4:],
                     "specificity": between / within if within else np.nan,
                     "between_patient_sd": between, "within_patient_sd": within,
                     "kruskal_H": H, "kruskal_p": p,
                     "verdict": "per-patient" if p < P_SHARED else "shareable",
                     "range_low": lo[par], "range_high": hi[par]})
    stats = pd.DataFrame(rows).sort_values("specificity", ascending=False).reset_index(drop=True)

    stats.to_csv(os.path.join(out_dir, "cohort_screen_stats.csv"), index=False)
    raw_tbl.to_csv(os.path.join(out_dir, "cohort_screen_values.csv"))

    # ---------------------------------------------------------------- figure
    order = stats["parameter"].tolist()
    n_par = len(order)
    fig, ax = plt.subplots(figsize=(9.0, 0.46 * n_par + 2.4))

    n_shared = int((stats["kruskal_p"] >= P_SHARED).sum())
    for y, par in enumerate(order):
        ax.axhline(y, color="#e8e8e8", lw=0.8, zorder=0)    # recessive row guide
    if n_shared and n_shared < n_par:
        ax.axhline(n_par - n_shared - 0.5, color=INK_SOFT, lw=0.9, ls=(0, (4, 3)), zorder=1)

    seen = set()
    by_status = sorted(value_tbl.index,
                       key=lambda p: list(STYLE).index(expansion.get(p, "n/a")))
    for patient in by_status:                               # fixed legend order: E, NE, n/a
        colour, marker, label = STYLE[expansion.get(patient, "n/a")]
        xs = [value_tbl.loc[patient, "par_" + par] for par in order]
        ys = np.arange(n_par)
        face = colour if marker == "o" else "none"
        ax.scatter(xs, ys, s=58, marker=marker, facecolors=face, edgecolors=colour,
                   linewidths=1.4, alpha=0.9, zorder=3,
                   label=label if label not in seen else None)
        seen.add(label)

    for y, par in enumerate(order):
        p = stats.loc[stats["parameter"] == par, "kruskal_p"].iloc[0]
        spec = stats.loc[stats["parameter"] == par, "specificity"].iloc[0]
        txt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.text(1.035, y, f"{spec:.2f}", va="center", ha="right", fontsize=8.5,
                color=INK, transform=ax.get_yaxis_transform())
        ax.text(1.20, y, txt, va="center", ha="right", fontsize=8.5,
                color=INK if p < P_SHARED else INK_SOFT,
                transform=ax.get_yaxis_transform())

    ax.set_yticks(np.arange(n_par))
    ax.set_yticklabels(order, fontsize=9.5, color=INK)
    ax.set_ylim(-0.7, n_par - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(f"Mean of each patient's {k} nearest draws, scaled to the sampled range",
                  fontsize=9.5, color=INK)
    ax.text(1.035, -1.0, "spec.", ha="right", fontsize=8.5, color=INK_SOFT,
            transform=ax.get_yaxis_transform())
    ax.text(1.20, -1.0, "Kruskal–Wallis", ha="right", fontsize=8.5, color=INK_SOFT,
            transform=ax.get_yaxis_transform())

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="x", colors=INK_SOFT, labelsize=9, length=3)
    ax.tick_params(axis="y", length=0)

    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False,
              fontsize=9, labelcolor=INK, handletextpad=0.4, columnspacing=1.6)
    label = os.path.basename(os.path.normpath(args.check_dir))
    ax.set_title(f"Per-patient vs shared parameters — {label} "
                 f"({len(draws)}/{n_raw} draws, {k} nearest per patient)",
                 fontsize=10.5, color=INK, loc="left", pad=26)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"cohort_screen.{ext}"), dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------------------------------------------------------------- report
    pd.set_option("display.width", 200)
    print(f"{len(draws)}/{n_raw} usable draws, {len(params)} parameters, k = {k}\n")
    print(stats[["parameter", "specificity", "kruskal_p", "verdict"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nbest Hellinger per patient:")
    print(", ".join(f"{p} {h:.3f}" for p, h in sorted(best_h.items(), key=lambda kv: kv[1])))
    print(f"\nwrote cohort_screen.png/.pdf, cohort_screen_stats.csv, "
          f"cohort_screen_values.csv to {out_dir}")


if __name__ == "__main__":
    main()
