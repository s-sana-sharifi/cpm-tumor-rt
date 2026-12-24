import numpy as np
import math
import params as p
from cpm import DX, DY, mcs_step, init_spheroid
from radio import apply_dose
from run import set_seed
def total_H(grid, cell_types, vol, tvol, J, lam_v, n_cells):
    L = grid.shape[0]
    h_adh = 0.0
    # 4 forward Moore dirs so pairs aren't counted twice
    for x in range(L):
        for y in range(L):
            s = grid[x, y]
            ts = cell_types[s]
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < L and 0 <= ny < L:
                    sn = grid[nx, ny]
                    if sn != s:
                        h_adh += J[ts, cell_types[sn]]

    h_vol = lam_v * np.sum((vol[1:n_cells] - tvol[1:n_cells])**2)
    return h_adh + h_vol


def check_dH():
    np.random.seed(7)
    set_seed(7)
    grid, cell_types, vol, tvol, n_cells = init_spheroid(40, 4, 5, p.V0, max_cells=100)
    cell_types[1:4] = p.HYP
    cell_types[4:6] = p.NEC

    # warm up mix so boundaries are bumpy
    for _ in range(15):
        mcs_step(grid, cell_types, vol, tvol, p.J, p.lam_v, p.T)
    L = grid.shape[0]
    max_err = 0.0
    checked = 0
    for _ in range(200):
        x = np.random.randint(1, L - 1)
        y = np.random.randint(1, L - 1)
        k = np.random.randint(0, 8)
        s_old = grid[x, y]
        s_new = grid[x + DX[k], y + DY[k]]
        if s_old == s_new:
            continue

        t_old = cell_types[s_old]
        t_new = cell_types[s_new]
        dH_adh = 0.0
        for m in range(8):
            nb = grid[x+DX[m], y+DY[m]]
            t_nb = cell_types[nb]
            if nb != s_old:
                dH_adh -= p.J[t_old, t_nb]
            if nb != s_new:
                dH_adh += p.J[t_new, t_nb]

        dH_vol = 0.0
        if s_old != 0:
            v0, tv0 = vol[s_old], tvol[s_old]
            dH_vol += p.lam_v * ((v0 - 1 - tv0)**2 - (v0 - tv0)**2)
        if s_new != 0:
            v1, tv1 = vol[s_new], tvol[s_new]
            dH_vol += p.lam_v * ((v1 + 1 - tv1)**2 - (v1 - tv1)**2)

        h1 = total_H(grid, cell_types, vol, tvol, p.J, p.lam_v, n_cells)
        grid[x, y] = s_new
        if s_old != 0:
            vol[s_old] -= 1
        if s_new != 0:
            vol[s_new] += 1
        h2 = total_H(grid, cell_types, vol, tvol, p.J, p.lam_v, n_cells)

        err = abs((h2 - h1) - (dH_adh + dH_vol))
        if err > max_err:
            max_err = err
        checked += 1

    h_before = total_H(grid, cell_types, vol, tvol, p.J, p.lam_v, n_cells)
    mcs_step(grid, cell_types, vol, tvol, p.J, p.lam_v, 1e-6)
    h_after = total_H(grid, cell_types, vol, tvol, p.J, p.lam_v, n_cells)

    print(f"dH check ({checked} flips): max_err = {max_err:.2e}, low-T dH = {h_after - h_before:.2e}")
    assert max_err < 1e-10
    assert h_after <= h_before + 1e-10

def check_vol():
    np.random.seed(11)
    set_seed(11)
    L = 40
    grid, cell_types, vol, tvol, n_cells = init_spheroid(L, 4, 5, p.V0, max_cells=100)
    for _ in range(50):
        mcs_step(grid, cell_types, vol, tvol, p.J, p.lam_v, p.T)

    counts = np.bincount(grid.ravel(), minlength=len(vol))
    diff = np.max(np.abs(counts[1:n_cells] - vol[1:n_cells]))
    total_px = int(counts[0] + vol[1:n_cells].sum())
    border_ok = (grid[0, :].sum() + grid[-1, :].sum() + grid[:, 0].sum() + grid[:, -1].sum()) == 0

    print("vol check: max_diff =", diff, "total_px =", total_px, "border_ok =", border_ok)
    assert diff == 0
    assert total_px == L*L
    assert border_ok


def check_lq():
    np.random.seed(123)
    N = 4000
    grid = np.arange(1, N + 1, dtype=np.int32).reshape(40, 100)
    ox = np.ones((40, 100), dtype=np.float64)
    cell_types = np.ones(N + 1, dtype=np.int8)
    cell_types[0] = 0
    vol = np.ones(N + 1, dtype=np.int32)
    vol[0] = 0

    oer_norm = (p.oer_m + p.k_m) / (1.0 + p.k_m)
    d = 2.0

    for c_val in (1.0, 0.05, 0.0):
        ox[:] = c_val
        cell_types[1:] = 1
        killed = apply_dose(grid, ox, cell_types, vol, N + 1, d, p.alpha, p.beta, p.oer_m, p.k_m)
        s_obs = (N - killed) / N

        oer = (p.oer_m * c_val + p.k_m) / (c_val + p.k_m)
        r = oer / oer_norm
        s_exp = np.exp(-p.alpha*r*d - p.beta*(r**2)*d*d)
        se = np.sqrt(s_exp * (1.0 - s_exp) / N)

        print(f"LQ c={c_val:.2f}: obs={s_obs:.4f}, exp={s_exp:.4f}, |diff|={abs(s_obs-s_exp):.4f} (se={se:.4f})")
        assert killed == int(np.sum(cell_types[1:] == 3))
        assert abs(s_obs - s_exp) < 4 * se
if __name__ == "__main__":
    check_dH()
    check_vol()
    check_lq()
    print("all checks passed")