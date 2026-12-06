"""展开能带的定稿图(两栏)—— 版式对齐 xyli 组的 MATLAB 脚本
``unfold_band_plot_mirror.m``(以及 vaspkit 的 KLABELS / .grd 约定)。

左栏: **展开能带**(实线), 自旋↑ 蓝 / 自旋↓ 绿, E_F 处虚线, 高对称点标注;
右栏: 同一路径上的 **A(k,E)** 谱函数热图(jet 色标), E_F 处白色虚线,
      高对称点处白色竖线。

**右栏的样式逐条照抄 MATLAB 脚本**:
    colormap jet; caxis 上限 = max_w * 0.5; ylim [-0.5, 2]; ytick -0.5:1:2;
    E_F 白虚线; 高对称点白实竖线; 轴字号 15 / 标签字号 20。

数据两种来源:
* ``--dat``: vaspkit 风格的 .dat(每个文件一个自旋通道, 行 = k, E, w);
* ``--energy``: ``unfoldfs band`` 的输出目录。磁性体系读 **自旋分辨**的
  ``ENERGY_UP/DW.grd`` + ``WEIGHT_UP/DW.grd``(= 原胞自己的能带, assign 口径);
  非磁性体系读 ``ENERGY.grd`` + ``WEIGHT.grd``。

用法:
    python plot_unfolded_figure.py --energy bandfs --ef 7.9249 \\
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


def _first_existing(d, names):
    for n in names:
        p = os.path.join(d, n)
        if os.path.exists(p):
            return p
    return None


def load_grd_dir(d):
    """读一个 .grd 目录 -> (e_up, e_dw, w_up, w_dw, dist)。

    * 我方输出(磁性): ``ENERGY_UP/DW.grd`` + ``WEIGHT_UP/DW.grd``;
    * 我方输出(非磁性): ``ENERGY.grd`` + ``WEIGHT.grd``;
    * vaspkit 输出: ``ENERGY.grd``(不分自旋)+ ``WEIGHT_UP/DW.grd``
      ⇒ 能量不分、自旋权重分 ⇒ 左栏只画总谱, 右栏把两个自旋加起来。
    """
    e_up = e_dw = w_up = w_dw = None
    p = _first_existing(d, ["ENERGY_UP.grd"])
    if p is not None:
        e_up = read_grd(p)
        e_dw = read_grd(_first_existing(d, ["ENERGY_DW.grd"]))
        w_up = read_grd(_first_existing(d, ["WEIGHT_UP.grd"]))
        w_dw = read_grd(_first_existing(d, ["WEIGHT_DW.grd"]))
    else:
        p = _first_existing(d, ["ENERGY.grd"])
        if p is None:
            raise SystemExit("%s 里没有 ENERGY.grd / ENERGY_UP.grd" % d)
        e_up = read_grd(p)
        w_up = read_grd(_first_existing(d, ["WEIGHT_UP.grd", "WEIGHT.grd"]))
        w_dw = read_grd(_first_existing(d, ["WEIGHT_DW.grd"]))
    mom = _first_existing(d, ["MOMENTUM.grd"])
    dist = read_grd(mom)[0] if mom else np.arange(e_up.shape[1], dtype=float)
    return e_up, e_dw, w_up, w_dw, dist


def primary_bands_grd(energies, weights, ratio=0.5, e_f=0.0,
                      e_min=None, e_max=None):
    """从"每个 k 都有全部超胞带"的数据里取出**原胞的能级**(主带)。

    做法: 每个 k 处**先按能量窗口筛掉窗口外的带**, 再把剩下的带按能量排序,
    只保留权重 ≥ 该 k 最大权重的 ``ratio`` 的带(⇒ 折叠副本被丢掉, 剩下的是
    原胞自己的能级)⇒ 第 i 条主带沿路径连续 ⇒ 画出来是光滑的展开能带。

    ⚠ 不能"逐 k 挑权重最大的 N 条": 那样带身份在 k 之间跳变 ⇒ 画成锯齿 ✗。
    这里用"能量序里的第 i 条"来对齐, 各 k 取**最少**的那个条数 ⇒ 不会错位。
    ⚠ 必须**先筛窗口再挑主带**: 否则挑到的是最低的那些带(深能级),
      全在窗口外 ⇒ 左栏空空如也。
    """
    E = np.asarray(energies, dtype=float).T          # (n_k, n_band)
    W = np.asarray(weights, dtype=float).T
    n_k = E.shape[0]
    picked = []
    for ik in range(n_k):
        rel = E[ik] - e_f
        inside = np.isfinite(rel)
        if e_min is not None:
            inside &= rel >= e_min
        if e_max is not None:
            inside &= rel <= e_max
        idx = np.flatnonzero(inside)
        if idx.size == 0:
            picked.append([])
            continue
        wmax = float(np.nanmax(W[ik, idx]))
        order = idx[np.argsort(E[ik, idx], kind="stable")]
        keep = [int(ib) for ib in order if W[ik, ib] >= ratio * wmax]
        picked.append(keep)
    if not picked or min(len(p) for p in picked) == 0:
        return []
    n_out = min(len(p) for p in picked)
    out = []
    for i in range(n_out):
        es = np.array([E[ik, picked[ik][i]] for ik in range(n_k)])
        ws = np.array([W[ik, picked[ik][i]] for ik in range(n_k)])
        out.append((es, ws))
    return out


def track_bands(energies, weights, e_f=0.0, e_min=None, e_max=None):
    """把每个 k 的带按**能量连续性**串成"带"(band tracking)。

    .grd 的每一行是一个 k 的一条带, 但**不同 k 的同一行不一定是同一条带**:
    assign 口径下每个 k 归属到 G=0 通道的带数不同(不足的用权重 0 补位)⇒
    直接按行画会得到一堆竖线。做法: 逐 k 把新的一组带与"上一 k 的带"按
    |ΔE| 贪心配对(每个带/每个 track 只能用一次), 配不上的算新带。

    返回每条 track 的 (k 索引数组, 能量数组)。只有贯穿整条路径的 track
    才是真正的能带(半途出现的多半是幽灵副本)。
    """
    energies = np.asarray(energies, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n_band, n_k = energies.shape
    tracks: list = []
    active: list = []
    for ik in range(n_k):
        e = energies[:, ik]
        w = weights[:, ik]
        real = np.flatnonzero(np.abs(w) > 0.0)
        if e_min is not None or e_max is not None:
            rel = e - e_f
            keep = np.ones(real.size, dtype=bool)
            if e_min is not None:
                keep &= rel[real] >= e_min
            if e_max is not None:
                keep &= rel[real] <= e_max
            real = real[keep]
        if real.size == 0:
            active = []
            continue
        real = real[np.argsort(e[real], kind="stable")]
        pairs = []
        for ti, (pe, _pk) in enumerate(active):
            for bi in real:
                pairs.append((abs(e[bi] - pe), ti, int(bi)))
        pairs.sort(key=lambda t: t[0])
        used_t, used_b = set(), set()
        new_active = []
        for _d, ti, bi in pairs:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            tracks[ti].append((ik, float(e[bi])))
            new_active.append((float(e[bi]), ik))
        for bi in real:
            if int(bi) in used_b:
                continue
            tracks.append([(ik, float(e[bi]))])
            new_active.append((float(e[bi]), ik))
        active = new_active
    out = []
    for tr in tracks:
        ks = np.asarray([p[0] for p in tr], dtype=int)
        es = np.asarray([p[1] for p in tr], dtype=float)
        out.append((ks, es))
    return out


def spectral_field(dist, energies, weights, e_grid, sigma, e_f):
    """由 .grd(每行一条带)造 A(k,E)。能量是**绝对**值 ⇒ 先减 E_F。"""
    field = np.zeros((len(dist), len(e_grid)))
    for ib in range(energies.shape[0]):
        e = energies[ib]
        w = weights[ib] if (weights is not None and ib < weights.shape[0]) \
            else None
        if w is None:
            continue
        field += (w[:, None] * np.exp(
            -(e_grid[None, :] - (e[:, None] - e_f)) ** 2 / (2 * sigma ** 2)))
    return field


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dat", default="", help="逗号分隔的 .dat(自旋0,自旋1)")
    ap.add_argument("--energy", default="", help="unfoldfs band 的输出目录")
    ap.add_argument("--energy-left", default="",
                    help="左栏专用的输出目录(默认与 --energy 相同); "
                         "assign 口径的目录给出原胞自己的能带, 适合画左栏")
    ap.add_argument("--labels", default="", help="名:距离,逗号分隔(或用 --klabels)")
    ap.add_argument("--klabels", default="", help="KLABELS 文件")
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--e-min", type=float, default=-0.5)
    ap.add_argument("--e-max", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--left-mode", choices=["all", "primary", "tracked", "weight"],
                    default="tracked",
                    help="左栏: tracked = 按能量连续性跟踪(assign 口径, "
                         "推荐); all = 直接画 .grd 里的带(full 口径); "
                         "primary = 先挑出原胞自己的主带(full 口径)")
    ap.add_argument("--min-track", type=float, default=0.9,
                    help="跟踪出的带至少要覆盖路径的这个比例才画")
    ap.add_argument("--weight-ratio", type=float, default=0.5,
                    help="主带判据: 权重 ≥ 该 k 最大权重的这个比例")
    ap.add_argument("--axis-size", type=float, default=12.0)
    ap.add_argument("--label-size", type=float, default=14.0)
    ap.add_argument("--lang", choices=["zh", "en"], default="en")
    args = ap.parse_args()

    labels = load_labels(args.klabels) if args.klabels else []
    if not labels and args.energy:
        labels = load_labels(os.path.join(args.energy, "KLABELS"))
    if not labels and args.labels:
        for item in args.labels.split(","):
            name, _, d = item.partition(":")
            labels.append((name.strip(), float(d)))

    if args.energy:
        e_up, e_dw, w_up, w_dw, dist = load_grd_dir(args.energy)
    else:
        files = [f.strip() for f in args.dat.split(",") if f.strip()]
        if not files:
            raise SystemExit("需要 --energy 或 --dat")
        bands = read_dat(files[0])
        dist = np.asarray([b[0, 0] for b in bands]) if bands else np.zeros(0)
        e_up = np.asarray([b[:, 1] for b in bands]).T if bands else np.zeros((0, 0))
        w_up = np.asarray([b[:, 2] for b in bands]).T if bands else np.zeros((0, 0))
        e_dw = w_dw = None
        if len(files) > 1:
            bands = read_dat(files[1])
            e_dw = np.asarray([b[:, 1] for b in bands]).T
            w_dw = np.asarray([b[:, 2] for b in bands]).T

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))

    # ---------------- 左栏: 展开能带 ----------------
    ax = axes[0]
    # 左栏可以来自另一个目录(assign 口径: 只有原胞自己的带 ⇒ 画出来光滑)
    if args.energy_left:
        l_up, l_dw, l_w_up, l_w_dw, l_dist = load_grd_dir(args.energy_left)
    else:
        l_up, l_dw, l_w_up, l_w_dw, l_dist = e_up, e_dw, w_up, w_dw, dist
    # ⚠ 画序: 先自旋↑再自旋↓ —— AFM 的两条自旋带**能量简并** ⇒ 绿色盖住
    #   蓝色, 只在两者形状不同处露出蓝线 ✓ 与参考图一致。
    for energies, weights, color, tag in ((l_up, l_w_up, UP_COLOR, "Spin-up"),
                                          (l_dw, l_w_dw, DOWN_COLOR,
                                           "Spin-down")):
        if energies is None:
            continue
        if args.left_mode == "weight":
            # full 口径: 带轴在 k 之间**是对齐的**(EIGENVAL 的带号)⇒ 不用
            # 跟踪就能画成光滑曲线; 用线的粗细表示权重 ⇒ 原胞自己的带很粗,
            # 折叠副本(权重 ~0)几乎看不见 —— 这就是经典的展开能带图。
            wmax = float(np.nanmax(weights)) if weights is not None else 1.0
            wmax = wmax if wmax > 0 else 1.0
            first = True
            for i in range(energies.shape[0]):
                e = energies[i]
                if not np.isfinite(e).any():
                    continue
                rel = e - args.ef
                if np.nanmin(rel) > args.e_max or np.nanmax(rel) < args.e_min:
                    continue
                w = weights[i] if weights is not None else None
                if w is None:
                    continue
                # 逐点用该 k 的权重定粗细(带宽随权重变)⇒ 原胞带粗、幽灵细
                seg_lw = 0.25 + 2.0 * np.clip(w / wmax, 0.0, 1.0)
                ax.plot(l_dist, rel, color=color, lw=1.0,
                        label=tag if first else None)
                first = False
                # 粗细要逐点变 ⇒ 拆成每段单独画
                for j in range(len(l_dist) - 1):
                    ax.plot(l_dist[j:j + 2], rel[j:j + 2], color=color,
                            lw=float(seg_lw[j]))
            continue
        if args.left_mode == "tracked":
            # 连续跟踪: 把每个 k 的带按能量连续性串起来 ⇒ 光滑的能带曲线
            first = True
            for ks, es in track_bands(energies, weights, args.ef,
                                      args.e_min, args.e_max):
                if ks.size < args.min_track * len(l_dist):
                    continue
                ax.plot(l_dist[ks], es - args.ef, color=color, lw=1.0,
                        label=tag if first else None)
                first = False
            continue
        if args.left_mode == "primary":
            series = [(b[0], b[1]) for b in primary_bands_grd(
                energies, weights, args.weight_ratio, args.ef,
                args.e_min, args.e_max)]
        else:
            series = [(energies[i],
                       weights[i] if weights is not None else None)
                      for i in range(energies.shape[0])]
        first = True
        for e, w in series:
            if not np.isfinite(e).any():
                continue
            # assign 口径下每个 k 的带数可能不同, 不足的行用"权重 0"补位
            # ⇒ 整行权重全 0 的就是补位行, 不能画(否则会出现假的水平线)
            if w is not None and np.allclose(w, 0.0):
                continue
            rel = e - args.ef
            if np.nanmin(rel) > args.e_max or np.nanmax(rel) < args.e_min:
                continue
            ax.plot(l_dist, rel, color=color, lw=1.0,
                    label=tag if first else None)
            first = False
    ax.axhline(0.0, color="0.35", lw=1.0, ls="--")
    ax.set_ylabel("Energy (eV)")
    ax.set_xlabel("Wave vector")
    ax.set_ylim(args.e_min, args.e_max)
    ax.set_xlim(l_dist.min(), l_dist.max())
    if labels:
        ax.set_xticks([d for _, d in labels])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels])
    ax.legend(loc="center right", fontsize=9, framealpha=0.9)
    ax.set_title("(a) unfolded bands", fontsize=args.axis_size)
    ax.tick_params(labelsize=args.axis_size)

    # ---------------- 右栏: A(k,E) ----------------
    ax = axes[1]
    e_grid = np.linspace(args.e_min, args.e_max, 500)
    # (能量, 权重) 的组合: 我方磁性输出用分开的能带; vaspkit 输出的能量不分
    # 自旋(只有权重分) ⇒ 两个自旋共用同一张能量表。
    pairs = [(e_up, w_up)]
    if e_dw is not None and w_dw is not None:
        pairs.append((e_dw, w_dw))
    elif w_dw is not None:
        pairs.append((e_up, w_dw))
    field = np.zeros((len(dist), len(e_grid)))
    for e_tab, w_tab in pairs:
        field += spectral_field(dist, e_tab, w_tab, e_grid, args.sigma, args.ef)
    vmax = float(np.nanmax(field)) if field.size else 1.0
    im = ax.pcolormesh(dist, e_grid, field.T, cmap="jet", vmin=0.0,
                       vmax=0.5 * vmax, shading="gouraud")
    ax.axhline(0.0, color="white", lw=0.8, ls="--")
    for _name, d in labels[1:-1]:
        ax.axvline(d, color="white", lw=0.8)
    if labels:
        ax.set_xticks([d for _, d in labels])
        ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels])
    ax.set_ylabel("Energy (eV)")
    ax.set_xlabel("Wave vector")
    ax.set_xlim(dist.min(), dist.max())
    ax.set_ylim(args.e_min, args.e_max)
    ax.set_yticks(np.arange(args.e_min, args.e_max + 1e-9, 1.0))
    ax.set_title("(b) spectral function A(k,E)", fontsize=args.axis_size)
    ax.tick_params(labelsize=args.axis_size)

    fig.tight_layout()
    fig.savefig(args.out)
    if args.png:
        fig.savefig(args.png, dpi=200)
    print("wrote", args.out, "| k 点", len(dist),
          "| 自旋↑带", 0 if e_up is None else e_up.shape[0],
          "| 自旋↓带", 0 if e_dw is None else e_dw.shape[0])


if __name__ == "__main__":
    main()
