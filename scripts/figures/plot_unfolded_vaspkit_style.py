"""复现 vaspkit/`unfold_band_plot_mirror.m` 的版式:

左栏 = ``EBS_UP.jpg`` 风格: 全部超胞带按**权重**画成绿色珠串, 能量窗 [−1, 3],
       0 处虚线(能量零点 = VBM);
右栏 = ``up2.jpg`` 风格: 自旋↑ 的 A(k,E) 用 ``pcolor`` 画(jet), 窗 [−0.5, 2],
       白虚线在 0, 高对称点处白色竖线。

能量零点: vaspkit 的 ENERGY.grd = E_absolute − VBM(7.61375 eV); 本脚本用
``--ef`` 传入同一个零点值, 画出来的 y 轴就直接对应。

数据: ``unfoldfs band`` 输出目录里的 ENERGY_UP/DW.grd + WEIGHT_UP/DW.grd +
MOMENTUM.grd + KLABELS。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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


def sqrt_size(w, wmax, smin=0.1, smax=3.0):
    """点面积 ∝ 权重(vaspkit 的珠串感)。"""
    r = np.sqrt(np.clip(w / max(wmax, 1e-12), 0.0, 1.0))
    return smin + (smax - smin) * r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--energy", required=True, help="unfoldfs band 输出目录")
    ap.add_argument("--ef", type=float, required=True,
                    help="能量零点(绝对 eV, vaspkit 用 VBM=7.61375); 图上它 = 0")
    ap.add_argument("--e-min-left", type=float, default=-1.0)
    ap.add_argument("--e-max-left", type=float, default=3.0)
    ap.add_argument("--e-min-right", type=float, default=-0.5)
    ap.add_argument("--e-max-right", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=0.04)
    ap.add_argument("--wmin", type=float, default=0.02,
                    help="左栏只画权重 > wmin*w_max 的点")
    ap.add_argument("--right-spin", choices=["up", "down", "sum"], default="up",
                    help="右栏画哪个自旋(vaspkit 的 up2.jpg 是 up)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--axis-size", type=float, default=15.0)
    ap.add_argument("--label-size", type=float, default=20.0)
    ap.add_argument("--u-param", default="2",
                    help="左栏左上角的 U 值标注(空串则不画; 默认 2)")
    ap.add_argument("--vmax-frac", type=float, default=0.45,
                    help="右栏色标上限 = 该比例的场最大值")
    args = ap.parse_args()

    d = args.energy
    e_up = read_grd(os.path.join(d, "ENERGY_UP.grd"))
    w_up = read_grd(os.path.join(d, "WEIGHT_UP.grd"))
    e_dw = read_grd(os.path.join(d, "ENERGY_DW.grd"))
    w_dw = read_grd(os.path.join(d, "WEIGHT_DW.grd"))
    dist = read_grd(os.path.join(d, "MOMENTUM.grd"))[0]
    labels = load_labels(os.path.join(d, "KLABELS"))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))

    # ---------------- 左栏: 珠串能带 ----------------
    ax = axes[0]
    wmax_all = max(float(np.nanmax(w_up)), float(np.nanmax(w_dw)))
    for e, w, color in ((e_up, w_up, "tab:blue"), (e_dw, w_dw, "tab:green")):
        yy = e - args.ef
        ok = (yy >= args.e_min_left) & (yy <= args.e_max_left) & (w > args.wmin * wmax_all)
        if not ok.any():
            continue
        kk = np.broadcast_to(dist[None, :], yy.shape)
        ax.scatter(kk[ok], yy[ok], s=sqrt_size(w[ok], wmax_all), c=color,
                   alpha=0.75, linewidths=0, rasterized=True)
    ax.axhline(0.0, color="0.2", lw=0.9, ls="--")
    for name, x in labels:
        ax.axvline(x, color="0.82", lw=0.6, ls=":", zorder=0)
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylim(args.e_min_left, args.e_max_left)
    ax.set_yticks(np.arange(-1.0, 3.01, 0.5))
    ax.set_ylabel("Energy (eV)", fontsize=args.label_size)
    ax.set_xlabel("Wave vector", fontsize=args.label_size)
    ax.tick_params(labelsize=args.axis_size)
    if labels:
        ax.set_xticks([x for _, x in labels])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels],
                           fontsize=args.label_size)
    if args.u_param:
        ax.text(0.02, 0.97, "U = %s" % args.u_param, transform=ax.transAxes,
                ha="left", va="top", fontsize=args.label_size)
    ax.legend(handles=[Line2D([], [], color="tab:blue", marker="o", ls="none",
                              label="Spin-up"),
                       Line2D([], [], color="tab:green", marker="o", ls="none",
                              label="Spin-down")],
              loc="center", fontsize=12, framealpha=0.9)
    ax.set_title("unfolded bands", fontsize=13)

    # ---------------- 右栏: A(k,E) ----------------
    ax = axes[1]
    eg = np.arange(args.e_min_right, args.e_max_right, 0.005)
    field = np.zeros((len(eg), len(dist)))
    pairs = {"up": ((e_up, w_up),), "down": ((e_dw, w_dw),),
             "sum": ((e_up, w_up), (e_dw, w_dw))}[args.right_spin]
    for e, w in pairs:
        for k in range(len(dist)):
            ek = e[:, k]
            wk = w[:, k]
            field[:, k] += (wk[None, :] * np.exp(
                -(eg[:, None] - (ek[None, :] - args.ef)) ** 2
                / (2 * args.sigma ** 2))).sum(axis=1)
    vmax = float(np.nanmax(field)) if field.size else 1.0
    # ⚠ shading="gouraud" = MATLAB 的 shading interp: 相邻 k 列的权重变化
    #   是真实的谱权重高频变化(vaspkit 的数据同样如此), 不插值会画成硬边。
    ax.pcolormesh(dist, eg, field, cmap="jet", vmin=0.0,
                  vmax=args.vmax_frac * vmax,
                  shading="gouraud", rasterized=True)
    ax.axhline(0.0, color="white", lw=0.6, ls="--")
    for name, x in labels[1:-1]:
        ax.axvline(x, color="white", lw=0.6, ls="-")
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylim(args.e_min_right, args.e_max_right)
    ax.set_yticks([args.e_min_right, 0.5, 1.5])
    ax.set_ylabel("Energy (eV)", fontsize=args.label_size)
    ax.set_xlabel("Wave vector", fontsize=args.label_size)
    ax.tick_params(labelsize=args.axis_size)
    if labels:
        ax.set_xticks([x for _, x in labels])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels],
                           fontsize=args.label_size)
    ax.set_title("spectral function A(k,E)", fontsize=13)

    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=220)
    print("wrote", args.out, "| k", len(dist), "| ef", args.ef,
          "| right", args.right_spin)


if __name__ == "__main__":
    main()
