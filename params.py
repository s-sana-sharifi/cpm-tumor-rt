import numpy as np
import os
L =100
n_steps = 400
lam_v = 2
V0 = 25.0
MED = 0
PROL = 1
HYP = 2
NEC = 3
J = np.array([
    [0.0,  16.0, 16.0, 16.0],
    [16.0, 6.0,  8.0,  12.0],
    [16.0, 8.0,  6.0,  12.0],
    [16.0, 12.0, 12.0, 14.0]
], dtype=np.float64)
D_ox = 0.2
dt_ox = 0.5
ox_iters = 40
gamma_p = 0.009 #0.015
gamma_h = 0.003 #0.005
c_hyp = 0.22 #0.25
alpha = 0.3
beta = 0.03
oer_m = 3.0
k_m = 0.05
dose = 2
T = 15.0  # 10, 25
#rt_steps =[100, 130, 160, 190, 220]
rt_steps = [120, 160, 200, 240, 280]
shrink_rate = 0.8
div_vol = 44

seed = 42
c_reox= 0.28

D_phi_med = 0.20
D_phi_cell = 0.04
D_phi_nec = 0.12
dt_phi = 0.5 
phi_warmup = 400
phi_iters = 80
k_clear = 0.001
k_trap_max = 0.008
K_t = 0.15
k_wash = 0.005
use_vessels = False
psf_sigma = 2.0
img_noise = 0.05
img_shift = (0,0)
boost_k =  1.5