"""画 **展开能带**（unfolded band structure）的图。

输入是 vaspkit 风格的 ``.dat``（含展开后的态的能量与权重）—— 我的
``unfoldfs band`` 与 vaspkit 282 输出的都是这个格式, 所以两者可以直接叠图
对比。

用法:
    python plot_unfolded_band.py --dat "EBS_UP.dat,EBS_DW.dat" \\
        --labels "GAMMA:0,X:1,S:2" --ef 8.0 --out bands.pdf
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


def read_vaspkit_dat(path):
    """读 vaspkit 风格 .dat -> [(k, E, w), ...] 每个元素是一条带。"""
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
    """读 vaspkit 风格的 .grd —— **每行一条带, 每列一个 k 点** ⇒ (n_bands, n_k)。"""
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


def heatmap_from_grd(energy_path, weight_path, e_f, sigma=0.1, e_min=-0.5,
                     e_max=1.5, n_e=400, momentum_path=None):
    """由展开的 ENERGY.grd / WEIGHT.grd 重建沿路径的 A(k,E) 谱函数。

    .grd 是**每行一条带、每列一个 k 点** ⇒ 转置成 (n_k, n_band) 才好用。
    """
    en = read_grd(energy_path)      # (n_bands, n_k)
    wt = read_grd(weight_path)      # (n_bands, n_k)
    en = en.T                       # (n_k, n_bands)
    wt = wt.T
    n_k = en.shape[0]
    if momentum_path and os.path.exists(momentum_path):
        k = read_grd(momentum_path)[0]
    else:
        k = np.arange(n_k, dtype=float)
    e_grid = np.linspace(e_min, e_max, n_e)
    field = np.zeros((n_k, n_e))
    for ib in range(en.shape[1]):
        e_b = en[:, ib]
        w_b = wt[:, ib]
        field += (w_b[:, None]
                  * np.exp(-(e_grid[None, :] - e_b[:, None]) ** 2
                           / (2.0 * sigma * sigma)))
    return k, e_grid, field


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dat", default="", help="逗号分隔的 .dat")
    ap.add_argument("--titles", default="")
    ap.add_argument("--labels", default="", help="名:距离,逗号分隔")
    ap.add_argument("--ef", type=float, required=True, help="费米能 (eV)")
    ap.add_argument("--out", default="")
    ap.add_argument("--png", default="")
    ap.add_argument("--e-min", type=float, default=None)
    ap.add_argument("--e-max", type=float, default=None)
    ap.add_argument("--e-window", type=float, default=None,
                    help="只画 E_F 附近 ±W eV 的带(默认整条带都画)")
    ap.add_argument("--min-points", type=int, default=3,
                    help="一条带在窗口内至少要有这么多个点才画")
    ap.add_argument("--colormap", default="turbo")
    ap.add_argument("--heatmap", default="",
                    help="由 .grd 目录重建 A(k,E) 热图(逗号分隔目录)")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--energies-relative", action="store_true",
                    help=".grd 里的能量已相对 E_F(vaspkit 的格式)")
    ap.add_argument("--weight-suffix", default="UP",
                    help="自旋分辨的权重文件名后缀(WEIGHT_UP.grd)")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    args = ap.parse_args()

    if args.heatmap:
        import matplotlib.cm as cm
        for spec in args.heatmap.split(","):
            stem = spec.strip()
            wname = "WEIGHT.grd"
            if not os.path.exists(os.path.join(stem, wname)):
                wname = "WEIGHT_%s.grd" % args.weight_suffix
            k, e_grid, field = heatmap_from_grd(
                os.path.join(stem, "ENERGY.grd"),
                os.path.join(stem, wname), args.ef,
                sigma=args.sigma, e_min=args.e_min if args.e_min is not None else -0.5,
                e_max=args.e_max if args.e_max is not None else 1.5,
                momentum_path=os.path.join(stem, "MOMENTUM.grd"))
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            vmax = float(np.nanmax(field))
            # vaspkit 的 .grd 里的能量**已经**相对 E_F; 我方 .grd 是绝对能量
            shift = 0.0 if args.energies_relative else args.ef
            im = ax.pcolormesh(k, e_grid - shift, field.T, cmap="turbo",
                               vmin=0.0, vmax=vmax, shading="auto")
            ax.axhline(0.0, color="white", lw=1.0, ls="--")
            for item in (args.labels or "").split(","):
                if not item.strip():
                    continue
                name, _, dist = item.partition(":")
                ax.axvline(float(dist), color="white", lw=0.8, alpha=0.7)
                ax.text(float(dist), 0.98, f" {name}", fontsize=9, va="top",
                        ha="left", color="white",
                        transform=ax.get_xaxis_transform())
            ax.set_xlabel("k path (1/Å)")
            ax.set_ylabel("Energy (eV)")
            out = stem + "_heatmap.png"
            fig.tight_layout()
            fig.savefig(out, dpi=200)
            print("wrote", out)
        return

    files = [f.strip() for f in args.dat.split(",") if f.strip()]
    titles = ([t.strip() for t in args.titles.split(",")] if args.titles
              else [os.path.basename(f) for f in files])
    n = len(files)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False)
    axes = axes[0]
    for i, f in enumerate(files):
        ax = axes[i]
        bands = read_vaspkit_dat(f)
        if args.e_window is not None:
            # 只保留 E_F 附近 ±W 的带(整条带都落在窗口里才算)
            lo, hi = args.ef - args.e_window, args.ef + args.e_window
            keep = []
            for b in bands:
                m = (b[:, 1] >= lo) & (b[:, 1] <= hi)
                if m.sum() >= args.min_points:
                    keep.append(b)
            bands = keep
        allw = np.concatenate([b[:, 2] for b in bands]) if bands else np.array([1.0])
        vmin, vmax = float(allw.min()), float(allw.max())
        for b in bands:
            sc = ax.scatter(b[:, 0], b[:, 1] - args.ef, c=b[:, 2], s=4.0,
                            cmap=args.colormap, vmin=vmin, vmax=vmax,
                            linewidths=0)
        ax.axhline(0.0, color="crimson", lw=1.2, ls="--")
        # 先定坐标范围, 再画高对称点标注(标注要用到 ylim)
        ax.set_ylim(args.e_min if args.e_min is not None else -3.0,
                    args.e_max if args.e_max is not None else 3.0)
        ax.set_xlim(0.0, float(np.concatenate(
            [b[:, 0] for b in bands]).max()) if bands else 1.0)
        if args.labels:
            for item in args.labels.split(","):
                name, _, dist = item.partition(":")
                ax.axvline(float(dist), color="0.5", lw=0.6)
                ax.text(float(dist), 0.98, f" {name}", fontsize=9,
                        va="top", ha="left", transform=ax.get_xaxis_transform())
        ax.set_xlabel("k path (1/Å)")
        ax.set_ylabel("$E - E_F$ (eV)")
        ax.set_title(f"({chr(ord('a') + i)}) {titles[i]}", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=180)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
