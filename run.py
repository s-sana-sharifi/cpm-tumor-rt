import numpy as np
import os
import sys
import pickle
from numba import njit

import params as p
from cpm import mcs_step, init_spheroid
from oxygen import solve_oxygen, update_hypoxia
from radio import apply_dose, shrinknecrotic

@njit
def set_seed(s):
    np.random.seed(s)
def divide_cell(grid, cell_types, vol, tvol, cid, new_id):
    xs, ys = np.where(grid == cid)
    if xs.max() - xs.min() >= ys.max() - ys.min():
        mid = np.median(xs)
        mask = xs >= mid
    else:
        mid = np.median(ys)
        mask = ys > mid

    nx, ny = xs[mask], ys[mask]
    v_new = len(nx)
    if v_new==0 or v_new == vol[cid]:
        return False

    grid[nx, ny] = new_id
    vol[new_id] = v_new
    vol[cid] -= v_new
    cell_types[new_id] = p.PROL
    tvol[cid] = p.V0
    tvol[new_id] = p.V0
    return True


def run_sim(name, rt_list, dose_val, seed=42, save_every=20):
    np.random.seed(seed)
    set_seed(seed)

    grid, cell_types, vol, tvol, n_cells = init_spheroid(p.L, 6, 5, p.V0)
    ox = np.ones((p.L, p.L), dtype=np.float64)

    n_prol = np.zeros(p.n_steps, dtype=np.int32)
    n_hyp = np.zeros(p.n_steps, dtype=np.int32)
    n_nec = np.zeros(p.n_steps, dtype=np.int32)
    tumor_area = np.zeros(p.n_steps, dtype=np.int32)
    killed_log = []

    snap_times = []
    grid_snaps = []
    type_snaps = []
    ox_snaps = []

    # warm up ox so t=0 isnt all 1s
    ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, 200, p.gamma_p, p.gamma_h)

    for t in range(p.n_steps):
        mcs_step(grid, cell_types, vol, tvol, p.J, p.lam_v, p.T)

        ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, p.ox_iters, p.gamma_p, p.gamma_h)
        update_hypoxia(ox, grid, cell_types, vol, n_cells, p.c_hyp, p.c_reox)

        if t in rt_list:
            k = apply_dose(grid, ox, cell_types, vol, n_cells, dose_val, p.alpha, p.beta, p.oer_m, p.k_m)
            killed_log.append((t, k))
            print(name, "step", t, "dose", dose_val, "killed", k)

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

        alive = vol[1:n_cells] > 0
        types_alive = cell_types[1:n_cells][alive]
        n_prol[t] = np.sum(types_alive == p.PROL)
        n_hyp[t] = np.sum(types_alive == p.HYP)
        n_nec[t] = np.sum(types_alive == p.NEC)
        tumor_area[t] = np.sum(grid > 0)

        # print(t, n_prol[t], n_hyp[t], n_nec[t])

        if t%save_every==0 or t == p.n_steps-1 or t in rt_list:
            snap_times.append(t)
            grid_snaps.append(grid.copy())
            type_snaps.append(cell_types[grid].copy())
            ox_snaps.append(ox.copy())

    os.makedirs("out", exist_ok=True)
    out_path = os.path.join("out", f"{name}.npz")
    np.savez_compressed(
        out_path,
        name=name,
        n_prol=n_prol,
        n_hyp=n_hyp,
        n_nec=n_nec,
        tumor_area=tumor_area,
        rt_steps=np.array(rt_list, dtype=np.int32),
        dose=dose_val,
        snap_times=np.array(snap_times, dtype=np.int32),
        grid_snaps=np.array(grid_snaps, dtype=np.int32),
        type_snaps=np.array(type_snaps, dtype=np.int8),
        ox_snaps=np.array(ox_snaps, dtype=np.float32),
        killed_log=np.array(killed_log, dtype=np.int32) if killed_log else np.zeros((0, 2), dtype=np.int32)
    )
    print(f"saved {out_path}")


if __name__ == "__main__":
    total_d = p.dose * len(p.rt_steps)
    scenarios = {
        "frac": (p.rt_steps, p.dose),
        "single": ([p.rt_steps[0]], total_d),
    }
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode == "both":
        for k, (steps, d) in scenarios.items():
            run_sim(k, steps, d, seed=42)
    else:
        steps, d = scenarios[mode]
        run_sim(mode, steps, d, seed=42)