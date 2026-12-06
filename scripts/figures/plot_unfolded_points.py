"""vaspkit 风格的展开能带图(点云, 颜色 = 展开权重) + 右侧 A(k,E) 热图。

左栏画 **全部超胞带**在每个路径点上的 (k, E) 点, 颜色深浅 = 展开谱权重
(深紫 = 高权重 = 原胞自己的带; 浅黄/绿 = 低权重 = 折叠副本) —— 与 vaspkit
282 的 ``EBS_UP.dat`` 画出来的图一致, 不像"挑主带"那样在带数变化处错位。

右栏是同一路径上的 A(k,E)(权重按能量展宽求和), 自旋↑/↓ 分别画或相加。

读 ``unfoldfs band`` 的输出目录: ``ENERGY_UP/DW.grd`` + ``WEIGHT_UP/DW.grd``
+ ``MOMENTUM.grd`` + ``KLABELS``。

用法:
    python plot_unfolded_points.py --energy bandfs --ef 7.61375 \\
        --e-min -0.5 --e-max 0.5 --out unfolded_points.pdf --png unfolded_points.png
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_grd(path):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return np.asarray(rows, dtype=float)


def load_labels(path):
    out = []
    if not path or not os.path.exists(path):
        return out
    lines = [ln for ln in open(path, encoding="utf-8", errors="ignore").read().split("\n")
             if ln.strip()]
    for ln in lines[1:]:
        q = ln.split()
        if len(q) < 2:
            continue
        try:
            out.append((q[0].strip(), float(q[1])))
        except ValueError:
            continue
    return out


def load(d):
    """-> dict(dist, up=(E,W), dw=(E,W)) ; 缺自旋分辨文件时退化为总谱。"""
    def grd(*names):
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return read_grd(p)
        return None
    mom = grd("MOMENTUM.grd")
    e_up = grd("ENERGY_UP.grd", "ENERGY.grd")
    w_up = grd("WEIGHT_UP.grd", "WEIGHT.grd")
    e_dw = grd("ENERGY_DW.grd")
    w_dw = grd("WEIGHT_DW.grd")
    dist = mom[0] if mom is not None else np.arange(e_up.shape[1], dtype=float)
    return {
        "dist": dist,
        "up": (e_up, w_up) if e_up is not None else None,
        "dw": (e_dw, w_dw) if (e_dw is not None and w_dw is not None) else None,
    }


def field(dist, e_w, e_grid, sigma, e_f):
    f = np.zeros((len(dist), len(e_grid)))
    for e, w in e_w:
        for ib in range(e.shape[0]):
            f += w[ib][:, None] * np.exp(
                -(e_grid[None, :] - (e[ib][:, None] - e_f)) ** 2
                / (2.0 * sigma ** 2))
    return f


def scatter_bands(ax, dist, e, w, e_f, cmap, vmin_frac, size):
    """(k,E) 点云, 颜色 = 权重(深色高)。"""
    if e is None or w is None:
        return 0
    yy = e - e_f
    ok = np.isfinite(yy) & (w > vmin_frac * np.nanmax(w))
    if not ok.any():
        return 0
    kk = np.broadcast_to(dist[None, :], yy.shape)
    ax.scatter(kk[ok], yy[ok], c=w[ok], s=size, cmap=cmap, vmin=0.0,
               vmax=float(np.nanpercentile(w[ok], 99)), linewidths=0,
               rasterized=True)
    return int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--energy", required=True, help="unfoldfs band 输出目录")
    ap.add_argument("--ef", type=float, required=True,
                    help="能量参考(通常 = VBM 或 E_F; 图上它落在 0)")
    ap.add_argument("--e-fermi", type=float, default=None,
                    help="真正的费米能(若与 --ef 不同, 画一条红虚点线)")
    ap.add_argument("--e-min", type=float, default=-0.5)
    ap.add_argument("--e-max", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--wmin", type=float, default=0.05,
                    help="只画权重 > wmin*w_max 的点")
    ap.add_argument("--point-size", type=float, default=1.2)
    ap.add_argument("--heatmap", choices=["sum", "up"], default="sum",
                    help="右栏: sum = 两自旋相加; up = 只画自旋↑")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--axis-size", type=float, default=12.0)
    args = ap.parse_args()

    d = load(args.energy)
    dist = d["dist"]
    labels = load_labels(os.path.join(args.energy, "KLABELS"))
    e_up, w_up = d["up"]
    e_dw, w_dw = d["dw"] if d["dw"] is not None else (None, None)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))

    # ---------------- 左栏: 点云能带 ----------------
    ax = axes[0]
    cmap = "viridis_r"          # 深紫 = 高权重, 黄 = 低(与 vaspkit 一致的风味)
    n_up = scatter_bands(ax, dist, e_up, w_up, args.ef, cmap, args.wmin,
                         args.point_size)
    n_dw = scatter_bands(ax, dist, e_dw, w_dw, args.ef, cmap, args.wmin,
                         args.point_size)
    ax.axhline(0.0, color="0.3", lw=1.0, ls="--")
    if args.e_fermi is not None and abs(args.e_fermi - args.ef) > 1e-6:
        ax.axhline(args.e_fermi - args.ef, color="tab:red", lw=1.0, ls=":")
    ax.set_ylim(args.e_min, args.e_max)
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylabel("Energy (eV)")
    ax.set_xlabel("Wave vector")
    ax.set_title("(a) unfolded bands (colour = weight)", fontsize=args.axis_size)
    ax.tick_params(labelsize=args.axis_size)

    # ---------------- 右栏: A(k,E) ----------------
    ax = axes[1]
    e_grid = np.linspace(args.e_min, args.e_max, 500)
    if args.heatmap == "up" or e_dw is None:
        f = field(dist, [(e_up, w_up)], e_grid, args.sigma, args.ef)
    else:
        f = field(dist, [(e_up, w_up), (e_dw, w_dw)], e_grid, args.sigma, args.ef)
    vmax = float(np.nanmax(f)) if f.size else 1.0
    # shading="gouraud" = MATLAB 的 shading interp(见 plot_unfolded_vaspkit_style)
    ax.pcolormesh(dist, e_grid, f.T, cmap="jet", vmin=0.0, vmax=0.5 * vmax,
                  shading="gouraud", rasterized=True)
    ax.axhline(0.0, color="white", lw=0.8, ls="--")
    if args.e_fermi is not None and abs(args.e_fermi - args.ef) > 1e-6:
        ax.axhline(args.e_fermi - args.ef, color="white", lw=1.0, ls=":")
    ax.set_ylim(args.e_min, args.e_max)
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylabel("Energy (eV)")
    ax.set_xlabel("Wave vector")
    ax.set_title("(b) spectral function A(k,E)", fontsize=args.axis_size)
    ax.tick_params(labelsize=args.axis_size)

    for a in axes:
        if labels:
            a.set_xticks([x for _, x in labels])
            a.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$"
                               for n, _ in labels])
            for _, x in labels[1:-1]:
                a.axvline(x, color="white" if a is axes[1] else "0.75",
                          lw=0.8, alpha=0.9, zorder=0)

    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=220)
    print("wrote %s | k 点 %d | 点 %d/%d | ef=%.4f e_fermi=%s"
          % (args.out, len(dist), n_up, n_dw, args.ef, args.e_fermi))


if __name__ == "__main__":
    main()
