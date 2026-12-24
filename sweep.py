import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import time
import params as p
from cpm import mcs_step, init_spheroid
from oxygen import solve_oxygen, update_hypoxia
from radio import apply_dose, shrinknecrotic
from run import divide_cell, set_seed


def run_one(jv, tv, seed):
    np.random.seed(seed)
    set_seed(seed)

    J_mat = p.J.copy()
    J_mat[1, 1] = jv
    J_mat[2,2] = jv
    J_mat[1, 2] = jv + 2.0
    J_mat[2,1] = jv + 2.0

    grid, cell_types, vol, tvol, n_cells = init_spheroid(p.L, 6, 5, p.V0)
    ox = np.ones((p.L, p.L), dtype=np.float64)
    ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, 200, p.gamma_p, p.gamma_h)

    rt_steps = p.rt_steps
    alive0 = 0
    alive_post = 0

    for t in range(p.n_steps):
        mcs_step(grid, cell_types, vol, tvol, J_mat, p.lam_v, tv)
        ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, p.ox_iters, p.gamma_p, p.gamma_h)
        update_hypoxia(ox, grid, cell_types, vol, n_cells, p.c_hyp, p.c_reox)

        if t == rt_steps[0]:
            m = vol[1:n_cells] > 0
            ts = cell_types[1:n_cells][m]
            alive0 = np.sum((ts == p.PROL) | (ts == p.HYP))

        if t in rt_steps:
            apply_dose(grid, ox, cell_types, vol, n_cells, p.dose, p.alpha, p.beta, p.oer_m, p.k_m)

        if t == rt_steps[-1]:
            m = vol[1:n_cells] > 0
            ts = cell_types[1:n_cells][m]
            alive_post = np.sum((ts == p.PROL) | (ts == p.HYP))

        shrinknecrotic(cell_types, vol, tvol, n_cells, p.shrink_rate)

        max_c = len(cell_types)
        for cid in range(1, n_cells):
            if vol[cid] <= 0:
                continue
            if cell_types[cid] == p.PROL:
                if tvol[cid] < p.div_vol + 4:
                    tvol[cid] += 0.15
                if vol[cid]>=p.div_vol and n_cells < max_c:
                    if divide_cell(grid, cell_types, vol, tvol, cid, n_cells):
                        n_cells += 1

    m = vol[1:n_cells] > 0
    ts = cell_types[1:n_cells][m]
    alive_end = np.sum((ts == p.PROL) | (ts == p.HYP))

    sf_rt = alive_post / max(alive0, 1)
    sf_end = alive_end / max(alive0, 1)
    #print(jv, tv, round(sf_rt, 3))
    return sf_rt, sf_end


if __name__ == "__main__":
    t0 = time.time()
    # surface tension flips sign at J_cc = 2*J_cm = 32
    j_vals = [2, 6, 14, 24, 34]
    t_vals = [6, 12, 18, 26]
    seeds = [1, 2, 3]
    n_s = len(seeds)

    surv_rt = np.zeros((len(t_vals), len(j_vals), n_s))
    surv_end = np.zeros((len(t_vals), len(j_vals), n_s))

    for i, tv in enumerate(t_vals):
        for j, jv in enumerate(j_vals):
            for k, sd in enumerate(seeds):
                a, b = run_one(jv, tv, sd)
                surv_rt[i,j,k] = a
                surv_end[i,j,k] = b
            print(f"J={jv} T={tv} -> {surv_rt[i,j].mean():.3f} +- {surv_rt[i,j].std():.3f}")

    mean_rt = surv_rt.mean(axis=2)
    std_rt = surv_rt.std(axis=2)

    os.makedirs("out", exist_ok=True)
    np.savez(
        "out/sweep_JT.npz",
        j_vals=np.array(j_vals),
        t_vals=np.array(t_vals),
        seeds=np.array(seeds),
        surv_rt=surv_rt,
        surv_end=surv_end
    )

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    vmax = max(1.0, float(mean_rt.max()))
    im = ax[0].imshow(mean_rt, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
    ax[0].set_xticks(range(len(j_vals)))
    ax[0].set_xticklabels(j_vals)
    ax[0].set_yticks(range(len(t_vals)))
    ax[0].set_yticklabels(t_vals)
    ax[0].set_xlabel("J (cell-cell)")
    ax[0].set_ylabel("T_eff")
    ax[0].set_title("surviving fraction (t=280)")

    for i in range(len(t_vals)):
        for j in range(len(j_vals)):
            v = mean_rt[i, j]
            c = "black" if v > 0.5 * vmax else "white"
            ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", color=c, fontsize=8)
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)

    for i, tv in enumerate(t_vals):
        ax[1].errorbar(j_vals, mean_rt[i, :], yerr=std_rt[i, :], marker="o", capsize=3, label=f"T={tv}")
    ax[1].axvline(32, ls="--", color="gray", alpha=0.6, label="J=2*J_cm")
    ax[1].set_xlabel("J (cell-cell)")
    ax[1].set_ylabel("N_post / N_pre")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("out/sweep_JT.png", dpi=180)
    plt.close(fig)
    print("done in", round(time.time()-t0, 1), "s")