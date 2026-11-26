"""Mo phong chuyen dong Brown 3D trong hop kin, xuat MP4 (dung NumPy + FuncAnimation)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation, gridspec

N_PARTICLES, BOX, SIGMA, SEED, FPS, MINUTES = 3, 5.0, 0.15, 2026, 10, 10
MAX_TRAIL_POINTS = 1000
CMAPS = ["Blues", "Reds", "Greens"]


def reflect(p, box):
    period = 4.0 * box
    q = np.mod(p + box, period)
    q = np.where(q > 2.0 * box, period - q, q)
    return q - box


def simulate(n_particles, n_steps, box, sigma, seed):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sigma, size=(n_steps, n_particles, 3))
    pos = np.zeros((n_steps + 1, n_particles, 3))
    pos[0] = rng.uniform(-0.2, 0.2, size=(n_particles, 3))
    for n in range(1, n_steps + 1):
        pos[n] = reflect(pos[n - 1] + steps[n - 1], box)
    return pos


def save_csv(pos, path):
    n_frames, n_particles, _ = pos.shape
    rows = [(n, k, *pos[n, k]) for n in range(n_frames) for k in range(n_particles)]
    np.savetxt(path, rows, delimiter=",", header="step,particle,x,y,z", comments="",
               fmt=["%d", "%d", "%.5f", "%.5f", "%.5f"])


def build_animation(pos, box, fps):
    n_frames, n_particles, _ = pos.shape
    stride = max(1, n_frames // MAX_TRAIL_POINTS)
    fig = plt.figure(figsize=(8, 6), dpi=110)
    gs = gridspec.GridSpec(3, 2, width_ratios=[2.6, 1], figure=fig,
                           left=0.02, right=0.97, top=0.95, bottom=0.05, hspace=0.5)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    ax3.set_xlim(-box, box); ax3.set_ylim(-box, box); ax3.set_zlim(-box, box)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
    ax3.set_title("Chuyen dong Brown trong hop kin")
    pairs = [(0, 1, "xy"), (1, 2, "yz"), (0, 2, "xz")]
    axes2d = []
    for r, (_, _, name) in enumerate(pairs):
        ax = fig.add_subplot(gs[r, 1])
        ax.set_xlim(-box, box); ax.set_ylim(-box, box); ax.set_aspect("equal")
        ax.set_title(name, fontsize=8); ax.tick_params(labelsize=6)
        axes2d.append(ax)
    colors = [plt.get_cmap(CMAPS[k % 3])(np.linspace(0.3, 1.0, n_frames)) for k in range(n_particles)]
    sc3d = [ax3.scatter([], [], [], s=4) for _ in range(n_particles)]
    sc2d = [[ax.scatter([], [], s=2) for ax in axes2d] for _ in range(n_particles)]
    legends = [fig.text(0.03, 0.95 - 0.035 * k, "", color=plt.get_cmap(CMAPS[k % 3])(0.9), fontsize=9)
               for k in range(n_particles)]

    def update(f):
        for k in range(n_particles):
            idx = np.append(np.arange(0, f, stride), f)
            p, c = pos[idx, k], colors[k][idx]
            s3 = sc3d[k]
            s3._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
            s3.set_facecolor(c); s3.set_edgecolor(c)
            for s2, (i, j, _) in zip(sc2d[k], pairs):
                s2.set_offsets(p[:, [i, j]]); s2.set_facecolor(c); s2.set_edgecolor(c)
            x, y, z = pos[f, k]
            legends[k].set_text(f"Hat {k + 1}: ({x:.2f},{y:.2f},{z:.2f})")
        return []

    return fig, animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=MINUTES)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--sigma", type=float, default=SIGMA)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="brownian.mp4")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    n_steps = int(a.minutes * 60 * a.fps)
    pos = simulate(N_PARTICLES, n_steps, BOX, a.sigma, a.seed)
    assert np.all(np.abs(pos) <= BOX + 1e-9), "Co hat bay ra khoi hop!"
    if a.csv:
        save_csv(pos, a.csv)
    fig, ani = build_animation(pos, BOX, a.fps)
    writer = animation.FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    ani.save(a.out, writer=writer)
    print("Da luu", a.out)
