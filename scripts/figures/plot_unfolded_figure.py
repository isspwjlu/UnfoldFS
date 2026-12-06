"""展开能带的定稿图(两栏), 版式对齐 xyli 的 MATLAB 脚本 `unfold_band_plot_mirror.m`。

左栏: **展开能带**(实线), 自旋↑ 蓝 / 自旋↓ 绿, E_F 处虚线, 高对称点标注;
右栏: 同一路径上的 **A(k,E)** 谱函数热图(jet 色标), E_F 处白色虚线。

数据两种来源:
* ``--dat``: vaspkit 风格的 .dat(每个文件一个自旋通道, 行 = k, E, w);
* ``--energy``: 我方 ``unfoldfs band`` 的输出目录(ENERGY.grd / WEIGHT_UP.grd /
  WEIGHT_DW.grd / MOMENTUM.grd / KLABELS)。

用法:
    python plot_unfolded_figure.py --dat "EBS_UP.dat,EBS_DW.dat" --ef 7.9249 \\
        --labels "GAMMA:0.000,X:0.828,M:1.656,GAMMA:2.822,Y:3.650" \\
        --out unfolded.png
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

UP_COLOR = "#1f3fbf"
DOWN_COLOR = "#1e7a1e"


def read_dat(path):
    """读 vaspkit 风格 .dat -> [(k, E, w), ...] 每条一个带。"""
    bands, cur = [], []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                if cur:
                    bands.append(np.asarray(cur))
                    cur = []
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                cur.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    if cur:
        bands.append(np.asarray(cur))
    return bands


def read_grd(path):
    """读 .grd —— **每行一条带, 每列一个 k 点** ⇒ (n_bands, n_k)。"""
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
    """KLABELS -> [(名字, 距离)]。"""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = [ln for ln in fh.read().split("\n") if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 2:
            continue
        try:
            out.append((parts[0].strip(), float(parts[1])))
        except ValueError:
            continue
    return out


def bands_from_energy_dir(d):
    """从我方展开输出取 (up_bands, down_bands, dist)。

    EIGENVAL 的带轴是 [自旋0 的带..., 自旋1 的带...] ⇒ 前一半是自旋0(↑)。
    """
    en = read_grd(os.path.join(d, "ENERGY.grd")).T        # (n_k, n_band)
    w_up = read_grd(os.path.join(d, "WEIGHT_UP.grd")).T
    w_dw = read_grd(os.path.join(d, "WEIGHT_DW.grd")).T
    mom = os.path.join(d, "MOMENTUM.grd")
    if os.path.exists(mom):
        dist = read_grd(mom)[0]
    else:
        dist = np.arange(en.shape[0], dtype=float)
    n_band = en.shape[1]
    half = n_band // 2
    up = [(dist, en[:, b], w_up[:, b]) for b in range(half)]
    dn = [(dist, en[:, half + b], w_dw[:, half + b]) for b in range(n_band - half)]
    return up, dn, dist


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dat", default="", help="逗号分隔的 .dat(自旋0,自旋1)")
    ap.add_argument("--energy", default="", help="unfoldfs band 的输出目录")
    ap.add_argument("--labels", default="", help="名:距离,逗号分隔(或用 --klabels)")
    ap.add_argument("--klabels", default="", help="KLABELS 文件")
    ap.add_argument("--labels-right", default="",
                    help="右栏的高对称点标签(名:距离,逗号分隔)")
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--e-min", type=float, default=-1.0)
    ap.add_argument("--e-max", type=float, default=3.0)
    ap.add_argument("--e-window", type=float, default=None,
                    help="左栏只画 E_F 附近 ±W eV 的带(默认全画)")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--min-weight", type=float, default=0.05,
                    help="左栏只画最大展开权重 ≥ 该值的带")
    ap.add_argument("--lang", choices=["zh", "en"], default="en")
    args = ap.parse_args()

    # --- 取数据 ---
    up, dn, dist = [], [], None
    if args.energy:
        up, dn, dist = bands_from_energy_dir(args.energy)
    else:
        files = [f.strip() for f in args.dat.split(",") if f.strip()]
        for i, f in enumerate(files):
            bands = read_dat(f)
            d = np.asarray([b[0, 0] for b in bands]) if bands else np.zeros(0)
            if dist is None:
                dist = d
            packed = [(b[:, 0], b[:, 1], b[:, 2]) for b in bands]
            (up if i == 0 else dn).extend(packed)

    labels = load_labels(args.klabels) if args.klabels else []
    if not labels and args.labels:
        for item in args.labels.split(","):
            name, _, d = item.partition(":")
            labels.append((name.strip(), float(d)))
    # 右栏的高对称点标签可以单独给(参考图: 左栏 Γ-X-S-Γ-Y, 右栏 Γ-X-M-Γ-Y)
    labels_r = labels
    if args.labels_right:
        labels_r = []
        for item in args.labels_right.split(","):
            name, _, d = item.partition(":")
            labels_r.append((name.strip(), float(d)))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # ---------------- 左栏: 展开能带 ----------------
    ax = axes[0]
    # ⚠ 画序: 先自旋↑再自旋↓ —— AFM 的两条自旋带**能量简并** ⇒ 绿色盖住
    #   蓝色, 只在两者形状不同处(如 X 点附近)露出蓝线 ✓ 与参考图一致。
    for bands, color, tag in ((up, UP_COLOR, "Spin-up"), (dn, DOWN_COLOR, "Spin-down")):
        first = True
        for k, e, w in bands:
            # 只画**有展开权重**的带(权重全 0 的是折叠副本, 参考图里没有)
            if float(np.max(w)) < args.min_weight:
                continue
            if args.e_window is None or np.any(
                    np.abs(e - args.ef) <= args.e_window):
                ax.plot(k, e - args.ef, color=color, lw=1.1,
                        label=tag if first else None)
                first = False
    ax.axhline(0.0, color="0.45", lw=1.0, ls="--")
    ax.set_ylabel("Energy (eV)")
    ax.set_xlabel("Wave vector")
    ax.set_ylim(args.e_min, args.e_max)
    if labels:
        ax.set_xticks([d for _, d in labels])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels])
    ax.legend(loc="center right", fontsize=9, framealpha=0.9)
    ax.set_title("(a) unfolded bands", fontsize=11)

    # ---------------- 右栏: A(k,E) ----------------
    ax = axes[1]
    e_grid = np.linspace(-0.5, 1.8, 400)
    # 热图优先用 .grd(每条带同样多的 k 点 ⇒ 能拼成规则网格); .dat 里各带的
    # k 点数可以不同 ⇒ 拼不出网格。
    grd_up, grd_dn, grd_dist = [], [], None
    if args.energy:
        grd_up, grd_dn, grd_dist = up, dn, dist
    elif args.dat:
        stem = os.path.dirname(args.dat.split(",")[0].strip())
        if stem and os.path.exists(os.path.join(stem, "ENERGY.grd")):
            en = read_grd(os.path.join(stem, "ENERGY.grd")).T
            wu = read_grd(os.path.join(stem, "WEIGHT_UP.grd")).T
            wd = read_grd(os.path.join(stem, "WEIGHT_DW.grd")).T
            mom = os.path.join(stem, "MOMENTUM.grd")
            grd_dist = read_grd(mom)[0] if os.path.exists(mom) else np.arange(
                en.shape[0], dtype=float)
            half = en.shape[1] // 2
            grd_up = [(grd_dist, en[:, b], wu[:, b]) for b in range(half)]
            grd_dn = [(grd_dist, en[:, half + b], wd[:, half + b])
                      for b in range(en.shape[1] - half)]
    if grd_up:
        up, dn, dist = grd_up, grd_dn, grd_dist
    field = np.zeros((len(dist), len(e_grid)))
    for bands in (up, dn):
        for k, e, w in bands:
            if len(k) != len(dist):
                continue
            field += (w[:, None] * np.exp(
                -(e_grid[None, :] - e[:, None]) ** 2 / (2 * args.sigma ** 2)))
    vmax = float(np.nanmax(field)) if field.size else 1.0
    im = ax.pcolormesh(dist, e_grid, field.T, cmap="jet", vmin=0.0,
                       vmax=0.5 * vmax, shading="auto")
    ax.axhline(0.0, color="white", lw=1.0, ls="--")
    for name, d in labels_r:
        ax.axvline(d, color="white", lw=0.7, alpha=0.85)
    if labels_r:
        ax.set_xticks([d for _, d in labels_r])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels_r])
    ax.set_ylabel("Energy (eV)")
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylim(-0.5, 1.8)
    ax.set_title("(b) spectral function A(k,E)", fontsize=11)

    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
