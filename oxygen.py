import numpy as np
import time
def solve_oxygen(ox, grid, cell_types, D, dt, iters, gp, gh):
    dx = 0.01
    ox_min = 0.0
    types_grid = cell_types[grid]
    cons = np.zeros_like(ox)
    cons[types_grid == 1] = gp
    cons[types_grid == 2] =gh

    for _ in range(iters):
        ox[grid==0] = 1.0
        lap = (ox[:-2, 1:-1] + ox[2:, 1:-1] +
               ox[1:-1, :-2] + ox[1:-1, 2:] - 4*ox[1:-1, 1:-1])
        ox[1:-1, 1:-1] = ox[1:-1, 1:-1] + dt * (D * lap - cons[1:-1, 1:-1] * ox[1:-1, 1:-1])
        ox[1:-1, 1:-1] = np.clip(ox[1:-1, 1:-1], 0.0, 1.0)

        ox[0, :] = 1.0
        ox[-1, :] = 1.0
        ox[:, 0] = 1.0
        ox[:, -1] = 1.0

    #print("min ox:", ox.min(), "max:", ox.max())
    return ox
def update_hypoxia(ox, grid, cell_types, vol, n_cells, c_hyp , c_reox):
    #vectorize later
    if c_reox is None:
        c_reox = c_hyp + 0.06
    for cid in range(1, n_cells):
        if vol[cid] == 0 or cell_types[cid] == 3:
            continue
        c_mean = ox[grid == cid].mean()
        if c_mean < c_hyp:
            cell_types[cid] = 2
        else:
            cell_types[cid] = 1