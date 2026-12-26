import numpy as np
import params as p
boost_k = p.boost_k
def build_D_map (grid, cell_types, D_med, D_cell, D_nec):
    tgrid = cell_types[grid]
    D = np.full(grid.shape, D_med, dtype=np.float64)
    D[(tgrid==1) | (tgrid==2)] = D_cell
    D[tgrid ==3] = D_nec
    return D

def solve_tracer (phi, phi_b, ox, grid, cell_types, p, iters):
    D = build_D_map(grid, cell_types, p.D_phi_med, p.D_phi_cell, p.D_phi_nec)
    Dc = D[1:-1, 1:-1]
    D_xm = 2.0 * D[:-2, 1:-1] * Dc / (D[:-2, 1:-1] + Dc + 1e-12)
    D_xp = 2.0 * Dc * D[2:, 1:-1] / (Dc + D[2:, 1:-1] + 1e-12)
    D_ym = 2.0 * D[1:-1, :-2] * Dc / (D[1:-1, :-2] + Dc + 1e-12)
    D_yp = 2.0 * Dc * D[1:-1, 2:] / (Dc + D[1:-1, 2:] + 1e-12)
    tgrid = cell_types[grid]
    viable = (tgrid == p.PROL) | (tgrid == p.HYP)
    k_clr = np.zeros_like(phi)
    k_clr[viable] = p.k_clear
    k_tr = np.zeros_like(phi)
    ox_pos = np.maximum(ox, 0.0)
    k_tr[viable] = p.k_trap_max * (p.K_t / (ox_pos[viable] + p.K_t))

    k_tr_in = k_tr[1:-1, 1:-1]
    k_tot_in = k_clr[1:-1, 1:-1] + k_tr_in
    med_in = (grid[1:-1, 1:-1] == 0)
    dt = p.dt_phi
    kw = p.k_wash
    for _ in range(iters):
        p_in = phi[1:-1, 1:-1]
        pb_in = phi_b[1:-1, 1:-1]

        div = (
            D_xp * (phi[2:, 1:-1] - p_in)
            - D_xm * (p_in - phi[:-2, 1:-1])
            + D_yp * (phi[1:-1, 2:] - p_in)
            - D_ym * (p_in - phi[1:-1, :-2])
        )
        new_p = np.clip(p_in + dt * (div - k_tot_in * p_in), 0.0, 1.0)
        new_p[med_in] = 1.0

        new_pb = np.maximum(pb_in + dt * (k_tr_in * p_in - kw * pb_in), 0.0)
        new_pb[med_in] = 0.0

        phi[1:-1, 1:-1] = new_p
        phi_b[1:-1, 1:-1] = new_pb
        phi[0, :] = 1.0
        phi[-1, :] = 1.0
        phi[:, 0] = 1.0
        phi[:, -1] = 1.0
        phi_b[0, :] = 0.0
        phi_b[-1, :] = 0.0
        phi_b[:, 0] = 0.0
        phi_b[:, -1] = 0.0
    phi[grid==0] = 1.0
    return phi, phi_b

def gauss_kernel1d(sigma):
    if sigma <= 0:
        return None
    r = int(np.ceil(3.0 * sigma))
    x = np.arange(-r, r+1, dtype=np.float64)
    k = np.exp(-0.5 * (x/sigma) ** 2)
    return k / k.sum()

def acquire_image (phi_b, sigma, noise_std, shift=(0,0), rng= None):
    img = phi_b.astype(np.float64, copy=True)
    k = gauss_kernel1d(sigma)
    if k is not None:
        r = len(k) // 2
        pad0 = np.pad(img, ((r, r), (0, 0)), mode="edge")
        img = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, pad0)
        pad1 = np.pad(img, ((0, 0), (r, r)), mode="edge")
        img = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, pad1)

    dx, dy = int(shift[0]), int(shift[1])
    if dx != 0:
        img = np.roll(img, dx, axis=0)
        if dx > 0:
            img[:dx, :] = 0.0
        else:
            img[dx:, :] = 0.0
    if dy != 0:
        img = np.roll(img, dy, axis=1)
        if dy > 0:
            img[:, :dy] = 0.0
        else:
            img[:, dy:] = 0.0

    if noise_std > 0:
        if rng is None:
            rng = np.random.default_rng()
        img = img + rng.normal(0.0, noise_std, size=img.shape)

    return np.maximum(img, 0.0)
    mode= 'edge'

def dose_map (img, tumor_mask, d_mean, boost_k):
    d_arr = np.zeros(img.shape, dtype = np.float64)
    if not np.any(tumor_mask):
        return d_arr
    vals = img[tumor_mask]
    vmax = float(vals.max())
    if vmax <= 0.0 or boost_k == 0.0:
        d_arr[tumor_mask] = d_mean
        return d_arr
    i_hat = np.maximum(vals, 0.0)/ vmax
    w = 1.0 + boost_k * i_hat
    d_arr[tumor_mask] = d_mean * (w/w.mean())
    return d_arr