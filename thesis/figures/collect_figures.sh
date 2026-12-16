#!/usr/bin/env bash
# Copy the figures that the ABC-SMC and SA pipelines save automatically into
# thesis/figures/collected/, with the source run in each filename, and write a
# MANIFEST.tsv (destination, source, source modification time).
#
# Usage (login node is fine: copies only, no Python):
#   bash collect_figures.sh
#   PER_PATIENT_RUN=121726_run bash collect_figures.sh      # once the cohort fits exist
#   SNAPSHOT_DIR=/path/to/runABM/output bash collect_figures.sh
#
# Re-run after any new result; files are overwritten only if the source is newer.
# Edit the folder names below when a newer run supersedes one.

set -uo pipefail

ROOT=/athena/cayuga_0014/scratch/kch4018/abm-files
VAL=$ROOT/ABM_Validation
SA_ROOT=$ROOT/TME_Simulation/ABM_Jul25
OUT=$ROOT/thesis/figures/collected

# --- sources (edit here) -------------------------------------------------------
BIOKEY1_RUN=120826_run                     # Ch 4.3/4.4 BIOKEY_1 posterior (t=14)
COHORT_CHECKS="121126_cohortcheck 121126_cohortcheck2 121326_cohortcheck3 121426_cohortcheck4 121426_cohortcheck5"
SA_RUN=sensitivity_results_121326          # Ch 4.2
PER_PATIENT_RUN=${PER_PATIENT_RUN:-}       # Ch 4.5, e.g. 121726_run (BIOKEY_*/ subfolders)
SNAPSHOT_DIR=${SNAPSHOT_DIR:-}             # Ch 4.1, runABM.py output folder
# -------------------------------------------------------------------------------

mkdir -p "$OUT"/{abc_biokey1,prior_checks,sa,per_patient,snapshots}
MANIFEST=$OUT/MANIFEST.tsv
printf 'destination\tsource\tsource_mtime\n' > "$MANIFEST"
n_copied=0; n_missing=0

# copy <src_file> <dest_dir> <prefix>
copy() {
    local src=$1 dest_dir=$2 prefix=$3
    local dest=$dest_dir/${prefix}_$(basename "$src")
    cp -pu "$src" "$dest"
    printf '%s\t%s\t%s\n' "${dest#$ROOT/}" "${src#$ROOT/}" \
        "$(date -r "$src" '+%F %T')" >> "$MANIFEST"
    n_copied=$((n_copied + 1))
}

# copy_glob <src_dir> <dest_dir> <prefix> <pattern>...
copy_glob() {
    local src_dir=$1 dest_dir=$2 prefix=$3; shift 3
    if [[ ! -d $src_dir ]]; then
        echo "  missing folder: ${src_dir#$ROOT/}"; n_missing=$((n_missing + 1)); return
    fi
    local pat f found
    for pat in "$@"; do
        found=0
        for f in "$src_dir"/$pat; do
            [[ -e $f ]] || continue
            copy "$f" "$dest_dir" "$prefix"; found=1
        done
        if [[ $found -eq 0 ]]; then
            echo "  not found: ${src_dir#$ROOT/}/$pat"; n_missing=$((n_missing + 1))
        fi
    done
}

ABC_FIGS=(epsilon.png ess.png acceptance.png '*_posterior.png' posterior_kde.png
          ppc_intervals.png patient_coverage.png prior_correlations.png)

echo "BIOKEY_1 ABC ($BIOKEY1_RUN)"
copy_glob "$VAL/$BIOKEY1_RUN/BIOKEY_1" "$OUT/abc_biokey1" "${BIOKEY1_RUN}_BIOKEY_1" "${ABC_FIGS[@]}"

echo "Cohort prior checks"
for c in $COHORT_CHECKS; do
    copy_glob "$VAL/$c/BIOKEY_1" "$OUT/prior_checks" "$c" patient_coverage.png prior_correlations.png
done

echo "Sensitivity analysis ($SA_RUN)"
copy_glob "$SA_ROOT/$SA_RUN" "$OUT/sa" "$SA_RUN" 'sensitivity_heatmap_*.png' \
    'sensitivity_heatmap_*.pdf' 'parameter_rankings_*.pdf'

if [[ -n $PER_PATIENT_RUN ]]; then
    echo "Per-patient ABC ($PER_PATIENT_RUN)"
    for p in "$VAL/$PER_PATIENT_RUN"/BIOKEY_*; do
        [[ -d $p ]] || continue
        copy_glob "$p" "$OUT/per_patient" "${PER_PATIENT_RUN}_$(basename "$p")" "${ABC_FIGS[@]}"
    done
fi

if [[ -n $SNAPSHOT_DIR ]]; then
    echo "Snapshots ($SNAPSHOT_DIR)"
    copy_glob "$SNAPSHOT_DIR" "$OUT/snapshots" "$(basename "$SNAPSHOT_DIR")" final_cell_grid.png \
        population_dynamics.png keyframes.png immune_population_over_time.png
fi

echo "Copied $n_copied files into ${OUT#$ROOT/}; $n_missing sources missing (expected for runs not yet finished)."
echo "Manifest: ${MANIFEST#$ROOT/}"
