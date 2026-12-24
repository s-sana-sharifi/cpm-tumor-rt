import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.animation import FuncAnimation, PillowWriter
import sys

# 0:med, 1:prol, 2:hyp, 3:nec
CMAP_CELLS = ListedColormap(["#f2f2f2", "#2b8cbe", "#f0a202", "#252525"])
NORM_CELLS = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], CMAP_CELLS.N)
def plot_compare(f, s):
    t = np.arange(len(f["n_prol"]))
    alive_f=f["n_prol"]+f["n_hyp"]
    alive_s = s["n_prol"] + s["n_hyp"]

    hyp_f = f["n_hyp"] / np.maximum(alive_f, 1)
    hyp_s = s["n_hyp"] / np.maximum(alive_s, 1)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(t, alive_f, label="5x2 Gy (frac)", color="tab:blue", lw=1.8)
    ax[0].plot(t, alive_s, label="1x10 Gy (single)", c="tab:red", linewidth=1.6)
    for rt in f["rt_steps"]:
        ax[0].axvline(rt, color="tab:blue", ls="--", alpha=0.25)
    ax[0].set_ylabel("viable cells")
    ax[0].set_xlabel("MCS")
    ax[0].legend(fontsize=8)

    ax[1].plot(t, hyp_f, color="tab:blue", lw=1.8)
    ax[1].plot(t, hyp_s, c="tab:red", lw=1.6)
    ax[1].set_ylabel("hypoxic fraction")
    ax[1].set_xlabel("MCS")
    ax[1].set_ylim(-0.02, 1.02)

    ax[2].plot(t, f["tumor_area"], color="tab:blue", lw=1.8)
    ax[2].plot(t, s["tumor_area"], c="tab:red", lw=1.6)
    ax[2].set_ylabel("tumor area (px)")
    ax[2].set_xlabel("MCS")

    plt.tight_layout()
    plt.savefig("out/compare_curves.png", dpi=180)
    #plt.show()
    plt.close(fig)

def plot_snaps(data, targets=(0, 120, 200, 399), out_file="out/snaps_frac.png"):
    times = data["snap_times"]
    ts = data["type_snaps"]
    oxs = data["ox_snaps"]
    idxs = [int(np.argmin(np.abs(times - tt))) for tt in targets]
    fig, ax = plt.subplots(2, len(idxs), figsize=(11, 5.4))

    for col, idx in enumerate(idxs):
        ax[0, col].imshow(ts[idx], cmap=CMAP_CELLS, norm=NORM_CELLS, origin="lower", interpolation="nearest")
        ax[0, col].set_title(f"t = {times[idx]}")
        ax[0, col].set_xticks([])
        ax[0, col].set_yticks([])

        im = ax[1, col].imshow(oxs[idx], cmap="inferno", vmin=0.0, vmax=0.22, origin="lower")
        ax[1, col].set_xticks([])
        ax[1, col].set_yticks([])

    ax[0, 0].set_ylabel("cells")
    ax[1, 0].set_ylabel("oxygen")
    fig.colorbar(im, ax=ax[1, :], fraction=0.02, pad=0.03)
    plt.savefig(out_file, dpi=180, bbox_inches="tight")
    plt.close(fig)

def make_gif(data, out_file="out/frac.gif"):
    times = data["snap_times"]
    ts = data["type_snaps"]
    oxs = data["ox_snaps"]

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6))
    im0 = ax[0].imshow(ts[0], cmap=CMAP_CELLS, norm=NORM_CELLS, origin="lower", interpolation="nearest")
    im1 = ax[1].imshow(oxs[0], cmap="inferno", vmin=0.0, vmax=0.22, origin="lower")
    ax[0].set_title("cells")
    ax[1].set_title("oxygen")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    ttl = fig.suptitle(f"MCS = {times[0]}")

    def update(i):
        im0.set_data(ts[i])
        im1.set_data(oxs[i])
        ttl.set_text(f"MCS = {times[i]}")
        return im0, im1, ttl

    anim = FuncAnimation(fig, update, frames=len(times), interval=160)
    anim.save(out_file, writer=PillowWriter(fps=6))
    plt.close(fig)

if __name__ == "__main__":
    frac = np.load("out/frac.npz")
    single = np.load("out/single.npz")

    plot_compare(frac, single)
    plot_snaps(frac, out_file="out/snaps_frac.png")
    make_gif(frac, out_file="out/frac.gif")
    print("plots saved in out/")