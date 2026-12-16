"""Does changing only the initial composition (kinetics at BIOKEY_1 posterior medians) reach the other patients?"""
import os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
B = "/athena/cayuga_0014/scratch/kch4018/abm-files/ABM_Validation/"
sys.path.insert(0, B)
import abc_smc_tme as M

MED = {"f_CD8_tumor_reactive": 0.8208, "log10_k_TCD8_rec": -6.5615, "log10_k_TCD4_rec": -6.0745,
       "log10_k_TCR_activation": -5.1333, "TCD4_Treg_frac": 0.3206, "log10_k_PD1_signaling": -5.4339,
       "log10_k_TCD8_killing": -6.0300, "log10_k_terminal_commit": -6.0984}
#            tumor CD8 CD4 Mac MDSC f_exh
COND = {
    "base":            (120, 25, 55, 35, 20, 0.5),
    "base_f0":         (120, 25, 55, 35, 20, 0.0),
    "tumor400":        (400, 25, 55, 35, 20, 0.5),
    "tumor600_fewT":   (600, 10, 20, 15, 10, 0.5),
    "tumor600_fewT_f0":(600, 10, 20, 15, 10, 0.0),
    "fewT":            (120,  5, 15, 35, 20, 0.5),
    "mac100":          (120, 25, 55, 100, 20, 0.5),
}
REPS = 14

def run(task):
    name, rep = task
    t, c8, c4, mac, mdsc, fx = COND[name]
    M.FIXED.update(N_tumor_init=t, N_CD8_init=c8, N_CD4_init=c4, N_Mac_init=mac,
                   N_MDSC_init=mdsc, f_CD8_init_exhausted=fx)
    out = M.model(dict(MED)); out["cond"] = name
    return out

if __name__ == "__main__":
    tasks = [(c, r) for c in COND for r in range(REPS)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        res = pd.DataFrame(p.map(run, tasks, chunksize=1))
    res.to_csv(B + "logs/init_count_test.csv", index=False)
    res = res[res.Cancer_cells >= 0]
    K = M.KEYS
    pd.set_option("display.width", 250)
    print(res.groupby("cond", sort=False)[K].median().round(3).to_string())
    obs = pd.read_csv(M.DATA)
    def hel(S, o):
        S = S / S.sum(1, keepdims=True); o = o / o.sum()
        return np.sqrt(0.5 * ((np.sqrt(S) - np.sqrt(o)) ** 2).sum(1))
    rows = {}
    for _, r in obs.iterrows():
        o = r[K].values.astype(float)
        rows[r.Patient_ID] = {c: round(hel(g[K].values, o).min(), 3) for c, g in res.groupby("cond", sort=False)}
    print("\nbest Hellinger per patient x condition")
    print(pd.DataFrame(rows).T.to_string())
