# cpm-tumor-rt

2D Cellular Potts Model (CPM) simulation of a growing tumor spheroid coupled to oxygen diffusion and Linear-Quadratic (LQ) radiotherapy (with normalized OER). Written from scratch in Python, with the Metropolis loop compiled via Numba so it runs in a reasonable time.

## How it works

### CPM (`cpm.py`)
The lattice is `L x L` (default `100 x 100`) with a 1-pixel fixed medium border. Each site $i$ holds a cell ID $\sigma_i$ and a cell type $\tau(\sigma_i)$ (`0`: medium, `1`: proliferating, `2`: hypoxic, `3`: necrotic).

The Hamiltonian uses the 8-neighbor Moore neighborhood for adhesion plus a quadratic area/volume term:

$$H = \sum_{\langle i,j \rangle} J(\tau(\sigma_i), \tau(\sigma_j))(1 - \delta_{\sigma_i, \sigma_j}) + \sum_{\sigma} \lambda_V (V_\sigma - V_\sigma^{target})^2$$

Every Monte Carlo step (MCS) tries $(L-2)^2$ random pixel copies from a randomly picked Moore neighbor. Changes in energy $\Delta H$ are computed locally in $O(1)$ and accepted with the usual Metropolis rule:

$$P(\Delta H) = \min(1, \exp(-\Delta H / T))$$

where $T$ is the effective fluctuation temperature. With the defaults (`J_cm = 16`, `J_cc = 6`), the cluster stays together as a compact spheroid.

### Oxygen bath and hypoxia (`oxygen.py`)
Normalized oxygen $C \in [0, 1]$ evolves via explicit finite differences (4-neighbor Laplacian, $\Delta x = 1$):

$$\frac{\partial C}{\partial t} = D_{ox} \nabla^2 C - \gamma(\tau) C$$

I originally only fixed $C = 1$ on the outer box edges, which starved the rim too fast and left a long diffusion transient at `t = 0`. Pinning `ox[grid == 0] = 1.0` fixes that so the medium acts as a saturated oxygen bath. `PROL` cells consume at `gamma_p = 0.009` (diffusion length ~4.7 px) and `HYP` at `gamma_h = 0.003`; `NEC` cells don't consume anything. With `D_ox = 0.2` and `dt_ox = 0.5`, the explicit update stays well inside stability ($4 D_{ox} \Delta t + \gamma_p \Delta t \approx 0.405 < 1$).

Cell state switching uses hysteresis on the cell-averaged oxygen $\langle C \rangle$ so cells right on the border don't keep flipping back and forth every step:
- `PROL` to `HYP` when $\langle C \rangle < 0.22$ (`c_hyp`)
- `HYP` to `PROL` when $\langle C \rangle > 0.28$ (`c_reox`)

### Radiotherapy (`radio.py`)
On scheduled treatment steps, live cells (`PROL` or `HYP`) take dose $d$ (Gy). Radiosensitization uses the Alper-Howard-Flanders OER normalized to $C = 1$:

$$OER(C) = \frac{OER_m C + K_m}{C + K_m}, \qquad r(C) = \frac{OER(C)}{OER(1)}$$

Dividing by `OER(1)` instead of `OER_m` makes normoxic cells get `r = 1`, so `alpha` and `beta` correspond directly to well-oxygenated tissue. Survival follows the LQ model using $d_{eff} = r d$:

$$S(d, C) = \exp(-r\alpha d - r^2 \beta d^2)$$

Dead cells flip to `NEC` and their target volume shrinks by `0.8 px/MCS` until neighbors push them out, letting oxygen slowly reach deeper layers. Only `PROL` cells grow (`+0.15 px/MCS`) and split along the longer axis of their bounding box once `vol >= div_vol`.

## Files

- `params.py`: lattice size, adhesion matrix `J`, oxygen, LQ/OER, and RT schedule parameters
- `cpm.py`: Numba Metropolis loop (`mcs_step`) and initial spheroid setup
- `oxygen.py`: explicit diffusion-consumption solver (with oxygen bath) and hypoxia hysteresis
- `radio.py`: LQ + normalized OER cell kill and necrotic shrinking
- `run.py`: main simulation loop, mitosis, saves `.npz` output for `frac` and `single`
- `plot.py`: comparison plots, snapshots, and gif output
- `sweep.py`: parameter scan over `J_cc` and `T`

## Running it

Needs `numpy`, `numba`, `matplotlib`, and `pillow` (pillow is just for saving the gif):

```bash
pip install numpy numba matplotlib pillow
```

Run the `5 x 2 Gy` fractionated schedule (`rt_steps = [120, 160, 200, 240, 280]`) and a `1 x 10 Gy` single dose at `t = 120` using the same seed:

```bash
python run.py           # runs both (same as: python run.py both)
python run.py frac      # writes out/frac.npz
python run.py single    # writes out/single.npz
```

Make the plots (`out/compare_curves.png`, `out/snaps_frac.png`, and `out/frac.gif`):

```bash
python plot.py
```

Run the adhesion/temperature sweep (`J_cc` in `[2, 6, 14, 24, 34]` with `PROL-HYP` set to `J_cc + 2`, `T` in `[6, 12, 18, 26]`, 3 seeds each; takes a few minutes for all 60 runs):

```bash
python sweep.py
```

Outputs `out/sweep_JT.npz` (stores `surv_rt` right after `t = 280` and `surv_end` at `t = 399`) and `out/sweep_JT.png`. Since `J_cm = 16`, surface tension $\gamma = J_{cm} - J_{cc}/2$ changes sign at `J_cc = 32` (dashed line on the plot).

## Caveats

- `1 x 10 Gy` vs `5 x 2 Gy` is iso-dose, not iso-BED. With $\alpha/\beta = 10$ Gy, single 10 Gy gives $\text{BED} = 20\text{ Gy}_{10}$ while 5 x 2 Gy is $12\text{ Gy}_{10}$, so higher normoxic survival in the fractionated run is expected.
- No connectivity constraint in `cpm.py` yet, so pushing `T` too high can snap individual pixels off a cell. `sweep.py` caps `T` at 26 mostly because of that.
- All 8 Moore neighbors have equal weight (no diagonal correction), which gives mild lattice anisotropy at larger cluster sizes.
- With `k_m = 0.05`, strong resistance only really kicks in close to anoxia ($C \ll 0.05$). Right at `c_hyp = 0.22`, `r` only drops by ~9.5%.
- On steps in `rt_steps`, `ox_snaps` reflects the oxygen field before `apply_dose` kills cells, while `type_snaps` already marks them `NEC`.

## TODO

- local connectivity check in `cpm.py`
- distance-weighted Moore neighborhood
- iso-BED comparison (and maybe track normal tissue with $\alpha/\beta = 3$)