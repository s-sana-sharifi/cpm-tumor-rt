def build_D_map (grid, cell_types, D_med, D_cell, D_nec):
    return grid

def solve_tracer (phi, phi_b, ox, grid, cell_types, p, iters):
    phi[grid==0] = 1.0
    return (phi, phi_b)
def acquire_image (phi_b, sigma, noise_std, shift=(0,0)):
    mode= 'edge'

def dose_map (img, tumor_mask, d_mean, boost_k):
    return 

