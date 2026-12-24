import numpy as np
from numba import njit
import math
DX = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
DY = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)

@njit
def mcs_step(grid, cell_types, vol, tvol, J, lam_v, T):
    L = grid.shape[0]
    rej = 0
    # keep 1-pixel border fixed as medium
    n_attempts = (L - 2) * (L - 2)
    accepted = 0
    for _ in range(n_attempts):
        x = np.random.randint(1, L - 1)
        y = np.random.randint(1, L - 1)
        k = np.random.randint(0, 8)
        nx = x + DX[k]
        ny = y + DY[k]
        s_old = grid[x, y]
        s_new = grid[nx, ny]
        t_old = cell_types[s_old]
        t_new = cell_types[s_new]
        if s_old == s_new:
            continue
        dH_adh = 0.0
        for m in range(8):
            nb = grid[x + DX[m], y + DY[m]]
            t_nb = cell_types[nb]
            if nb != s_old:
                dH_adh -= J[t_old, t_nb]
            if nb != s_new:
                dH_adh += J[t_new, t_nb]
        dH_vol = 0.0
        if s_old != 0:
            v0 = vol[s_old]
            tv0 = tvol[s_old]
            dH_vol += lam_v * ((v0 - 1 - tv0)**2 - (v0 - tv0)**2)
        if s_new != 0:
            v1 = vol[s_new]
            tv1 = tvol[s_new]
            dH_vol += lam_v * (2*(v1 - tv1) + 1)

        dH = dH_adh + dH_vol
        if dH <= 0.0 or np.random.random() < np.exp(-dH / T):
            grid[x, y] = s_new
            if s_old != 0:
                vol[s_old] -= 1
            if s_new != 0:
                vol[s_new] += 1
            accepted += 1
    return accepted

def init_spheroid(L, n_cells_side, cell_size, V0, max_cells=2000):
    grid = np.zeros((L, L), dtype=np.int32)
    max_cells= 2000
    cell_types = np.zeros(max_cells, dtype=np.int8)
    vol = np.zeros(max_cells, dtype=np.int32)
    tvol = np.zeros(max_cells, dtype=np.float64)
    start = L // 2 - (n_cells_side * cell_size) // 2
    cid = 1
    for i in range(n_cells_side):
        for j in range(n_cells_side):
            x0 = start + i*cell_size
            y0 = start + j*cell_size
            grid[x0:x0+cell_size, y0:y0+cell_size] = cid
            cell_types[cid] = 1
            vol[cid] = cell_size * cell_size
            tvol[cid] = V0
            cid += 1
    return grid, cell_types, vol, tvol, cid