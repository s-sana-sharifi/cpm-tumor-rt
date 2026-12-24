import numpy as np
import os
L =100
n_steps = 400
T = 15.0
lam_v = 2.0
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
gamma_p = 0.015
gamma_h = 0.005
c_hyp = 0.25
alpha = 0.3
beta = 0.03
oer_m = 3.0
k_m = 0.05
dose = 2.0
rt_steps = [120, 160, 200, 240, 280]
shrink_rate = 0.8
div_vol = 44