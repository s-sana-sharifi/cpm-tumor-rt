import numpy as np
import os
import sys
from numba import njit

import params as p
from cpm import mcs_step, init_spheroid
from oxygen import solve_oxygen, update_hypoxia
from radio import apply_dose, shrink_necrotic
from tracer import solve_tracer, acquire_image, dose_map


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
    if v_new == 0 or v_new == vol[cid]:
        return False

    grid[nx, ny] = new_id
    vol[new_id] = v_new
    vol[cid] -= v_new
    cell_types[new_id] = p.PROL
    tvol[cid] = p.V0
    tvol[new_id] = p.V0
    return True


def run_sim(name, rt_list, dose_val, plan_mode="uniform", seed=42, save_every=20):
    np.random.seed(seed)
    set_seed(seed)

    grid, cell_types, vol, tvol, n_cells = init_spheroid(p.L, 6, 5, p.V0)
    ox = np.ones((p.L, p.L), dtype=np.float64)
    phi = np.ones((p.L, p.L), dtype=np.float64)
    phi_b = np.zeros((p.L, p.L), dtype=np.float64)

    n_prol = np.zeros(p.n_steps, dtype=np.int32)
    n_hyp = np.zeros(p.n_steps, dtype=np.int32)
    n_nec = np.zeros(p.n_steps, dtype=np.int32)
    tumor_area = np.zeros(p.n_steps, dtype=np.int32)
    killed_log = []

    snap_times = []
    grid_snaps = []
    type_snaps = []
    ox_snaps = []
    phi_snaps = []
    phib_snaps = []
    img_snaps = []
    dmap_snaps = []

    # warm up ox before tracer so t=0 reflects initial hypoxia
    ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, 200, p.gamma_p, p.gamma_h)
    phi, phi_b = solve_tracer(phi, phi_b, ox, grid, cell_types, p, p.phi_warmup)

    for t in range(p.n_steps):
        img = np.zeros((p.L, p.L), dtype=np.float64)
        d_map = np.zeros((p.L, p.L), dtype=np.float64)

        mcs_step(grid, cell_types, vol, tvol, p.J, p.lam_v, p.T)

        ox = solve_oxygen(ox, grid, cell_types, p.D_ox, p.dt_ox, p.ox_iters, p.gamma_p, p.gamma_h)
        update_hypoxia(ox, grid, cell_types, vol, n_cells, p.c_hyp, p.c_reox)
        phi, phi_b = solve_tracer(phi, phi_b, ox, grid, cell_types, p, p.phi_iters)

        if t in rt_list:
            tumor_mask = (grid > 0)
            if np.any(tumor_mask):
                if plan_mode == "uniform":
                    d_map[tumor_mask] = dose_val
                    k = apply_dose(grid, ox, cell_types, vol, n_cells, dose_val,
                                   p.alpha, p.beta, p.oer_m, p.k_m)
                elif plan_mode == "bgrt_ideal":
                    img = phi_b.copy()
                    d_map = dose_map(img, tumor_mask, dose_val, p.boost_k)
                    k = apply_dose(grid, ox, cell_types, vol, n_cells, d_map,
                                   p.alpha, p.beta, p.oer_m, p.k_m)
                elif plan_mode == "bgrt_real":
                    # isolated RNG so scanner noise doesn't shift LQ survival draws
                    rng = np.random.default_rng(seed + 1000 + t)
                    img = acquire_image(phi_b, p.psf_sigma, p.img_noise, p.img_shift, rng=rng)
                    d_map = dose_map(img, tumor_mask, dose_val, p.boost_k)
                    k = apply_dose(grid, ox, cell_types, vol, n_cells, d_map,
                                   p.alpha, p.beta, p.oer_m, p.k_m)
                else:
                    raise ValueError(f"unknown plan_mode: {plan_mode}")
                mean_d = float(d_map[tumor_mask].mean())
            else:
                k = 0
                mean_d = 0.0

            killed_log.append((t, k))
            print(f"{name} ({plan_mode}) step {t} mean_d={mean_d:.2f} max_d={d_map.max():.2f} killed={k}")

        shrink_necrotic(cell_types, vol, tvol, n_cells, p.shrink_rate)

        max_c = len(cell_types)
        for cid in range(1, n_cells):
            if vol[cid] <= 0:
                continue
            if cell_types[cid] == p.PROL:
                if tvol[cid] < p.div_vol + 4:
                    tvol[cid] += 0.15
                if vol[cid] >= p.div_vol and n_cells < max_c:
                    if divide_cell(grid, cell_types, vol, tvol, cid, n_cells):
                        n_cells += 1

        alive = vol[1:n_cells] > 0
        types_alive = cell_types[1:n_cells][alive]
        n_prol[t] = np.sum(types_alive == p.PROL)
        n_hyp[t] = np.sum(types_alive == p.HYP)
        n_nec[t] = np.sum(types_alive == p.NEC)
        tumor_area[t] = np.sum(grid > 0)

        if t % save_every == 0 or t == p.n_steps - 1 or t in rt_list:
            snap_times.append(t)
            grid_snaps.append(grid.copy())
            type_snaps.append(cell_types[grid].copy())
            ox_snaps.append(ox.copy())
            phi_snaps.append(phi.copy())
            phib_snaps.append(phi_b.copy())
            img_snaps.append(img.copy())
            dmap_snaps.append(d_map.copy())

    os.makedirs("out", exist_ok=True)
    out_path = os.path.join("out", f"{name}.npz")
    np.savez_compressed(
        out_path,
        name=name,
        plan_mode=plan_mode,
        boost_k=p.boost_k,
        psf_sigma=p.psf_sigma,
        img_noise=p.img_noise,
        img_shift=np.array(p.img_shift, dtype=np.int32),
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
        phi_snaps=np.array(phi_snaps, dtype=np.float32),
        phib_snaps=np.array(phib_snaps, dtype=np.float32),
        img_snaps=np.array(img_snaps, dtype=np.float32),
        dmap_snaps=np.array(dmap_snaps, dtype=np.float32),
        killed_log=np.array(killed_log, dtype=np.int32) if killed_log else np.zeros((0, 2), dtype=np.int32),
    )
    print(f"saved {out_path}")


if __name__ == "__main__":
    scenarios = {
        "uniform": (p.rt_steps, p.dose, "uniform"),
        "bgrt_ideal": (p.rt_steps, p.dose, "bgrt_ideal"),
        "bgrt_real": (p.rt_steps, p.dose, "bgrt_real"),
        "frac": (p.rt_steps, p.dose, "uniform"),
        "single": ([p.rt_steps[0]], p.dose * len(p.rt_steps), "uniform"),
    }
    mode = sys.argv[1] if len(sys.argv) > 1 else "bgrt"
    if mode == "bgrt":
        for k in ("uniform", "bgrt_ideal", "bgrt_real"):
            steps, d, pm = scenarios[k]
            run_sim(k, steps, d, plan_mode=pm, seed=42)
    elif mode == "both":
        for k in ("frac", "single"):
            steps, d, pm = scenarios[k]
            run_sim(k, steps, d, plan_mode=pm, seed=42)
    else:
        steps, d, pm = scenarios[mode]
        run_sim(mode, steps, d, plan_mode=pm, seed=42)