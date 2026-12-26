import numpy as np
import random
import math
def apply_dose(grid, ox, cell_types, vol, n_cells, d, alpha, beta, oer_m, k_m):
    alive_n = 0
    killed = 0
    oer_norm = (oer_m+k_m)/ (1.0+ k_m)
    is_map = (np.ndim(d)>0)
    for cid in range(1, n_cells):
        if vol[cid] == 0 or cell_types[cid] == 3:
            continue
        c = ox[grid == cid].mean()
        if c<0:
            c = 0.0
        oer = (oer_m * c + k_m) / (c + k_m)
        r = oer / oer_norm
        d_cell = float(d[grid == cid].mean()) if is_map else float(d)
        a_eff = alpha * r
        b_eff = beta * (r**2)
        if np.ndim(d)==0: 
            d_cell = d
        else: 
            d_cell = float(d[grid== cid].mean())
        S = math.exp(-a_eff * d_cell - b_eff * d_cell**2)
        if np.random.rand() > S:
            cell_types[cid] = 3
            killed += 1
        else:
            alive_n += 1
    #print("kiled:", killed, "of",alive_n)
    return killed
def shrinknecrotic(cell_types, vol, tvol, n_cells, rate=0.8):
    for cid in range(1, n_cells):
        if cell_types[cid]==3 and vol[cid] >0:
            tvol[cid] = tvol[cid] - rate
            if tvol[cid] < 0:
                tvol[cid] = 0.0