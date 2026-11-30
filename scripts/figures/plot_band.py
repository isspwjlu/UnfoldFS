"""展开能带对比图(最终画法, 按用户 2026-11-19 的三条要求):

  1. y 轴 = E - E_F, E_F 处在 0(白色虚线);
  2. 超胞面板 = `--unfold-mode full` + **按画窗归一化的线性色标**
     (弱副本暗但可见, 强带亮);
  3. 原胞面板 = **原 band 本身、纯蓝线**(不画 unfolded)。

用法:
  python plot_band_final.py --ef -2.703913 \
      --prim-dat prim.dat --unfold sc3x1x1.dat,scsqrt3.dat \
      --titles "3×1×1 超胞反折叠,√3×√3 R30° 超胞反折叠" \
      --labels "GAMMA:0,M:1.078,K:1.700,GAMMA:2.945" \
      --out out.png [--e-min -4.2] [--e-max 1.0] [--sigma 0.05]
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
from unfoldfs import band

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def read_dat(path):
    """-> (dist (n_k,), energy (n_band, n_k), weight (n_band, n_k))"""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            q = line.split()
            rows.append((float(q[0]), float(q[1]), float(q[2]), int(q[3])))
    bands = sorted({r[3] for r in rows})
    dists = sorted({round(r[0], 9) for r in rows})
    bi = {b: i for i, b in enumerate(bands)}
    ki = {d: i for i, d in enumerate(dists)}
    en = np.full((len(bands), len(dists)), np.nan)
    w = np.zeros((len(bands), len(dists)))
    for d, e, ww, b in rows:
        en[bi[b], ki[round(d, 9)]] = e
        w[bi[b], ki[round(d, 9)]] = ww
    return np.array(dists), en, w


def heatmap_panel(ax, dist, en, w, e_f, lo, hi, sigma, cmap="jet",
                  rasterized=False, norm=None, wcol=None):
    """A(k,E) 热图: 颜色 = 按画窗归一化的权重, y 轴 = E - E_F。

    ``norm`` 可传 matplotlib 的 Normalize/LogNorm; 缺省是线性 0..1。
    ``wcol``: 直接给定**颜色值**(与 w 同形)⇒ 绕开"按画窗归一化的权重"这一步,
    用来画别的编码(例如"到原胞带的能量偏差")。给定它时 norm/vmin/vmax 直接
    作用在 wcol 上。
    """
    step = max((hi - lo) / 1400.0, 1e-3)
    e_grid = np.arange(lo, hi + 0.5 * step, step)
    bl = np.nanmin(en, axis=1)[:, None]
    bh = np.nanmax(en, axis=1)[:, None]
    mask = np.broadcast_to((bh >= lo) & (bl <= hi), w.shape)
    if wcol is None:
        wcol = band._band_figure_colors(w, "linear", mask=mask).reshape(w.shape)
    else:
        wcol = np.asarray(wcol, dtype=float).reshape(w.shape)
    # 路径端点被算两次 => 去重(否则 pcolormesh 画退化格)
    keep = np.concatenate([[True], np.diff(dist) > 0])
    A = band.band_spectral_function(dist[keep], en[:, keep], wcol[:, keep],
                                    e_grid, sigma)
    if norm is None:
        im = ax.pcolormesh(dist[keep], e_grid - e_f, A, cmap=cmap, vmin=0.0,
                           vmax=1.0, shading="auto", rasterized=rasterized)
    else:
        im = ax.pcolormesh(dist[keep], e_grid - e_f, A, cmap=cmap, norm=norm,
                           shading="auto", rasterized=rasterized)
    ax.axhline(0.0, color="w", linestyle="--", linewidth=0.9, zorder=3)
    ax.set_ylim(lo - e_f, hi - e_f)
    ax.set_xlim(dist[0], dist[-1])
    return im


def track_bands(en):
    """沿路径把**按能量排序**的带号还原成**物理带**。

    展开结果里每条带的能量按能量升序排列 ⇒ 能级交叉处**带号会重排**: 同一条
    物理带在相邻路径点上可能占不同的带号。直接按带号判定主带/副本, 就会在
    交叉处出现"点状"锯齿。

    这里逐路径点做**全局最优匹配**(匈牙利算法, 最小化能量差), 把带号重排成
    物理带。实测 1T-TaS2 3x1x1: 重排前物理带能量跳变 max 15.8 eV(带号跳错),
    重排后 max 0.42 eV(真实色散的平滑度)。

    返回 (phys, wphys): 形状与 en 相同, 第 p 行是第 p 条物理带。
    """
    from scipy.optimize import linear_sum_assignment
    en = np.asarray(en, dtype=float)
    n_band, n_k = en.shape
    track = np.zeros((n_band, n_k), dtype=int)
    track[:, 0] = np.arange(n_band)
    for i in range(1, n_k):
        cost = np.abs(en[:, i - 1][:, None] - en[:, i][None, :])
        _, col = linear_sum_assignment(cost)
        track[:, i] = col
    phys = np.zeros_like(en)
    for i in range(n_k):
        phys[track[:, i], i] = en[:, i]
    return phys


def folded_panel(ax, dist, en, w, e_f, lo, hi, sigma,
                 cmap="turbo", rasterized=False, main_thresh=0.5,
                 replica_value=0.12, bg=None, n_energy=1400, vmax=1.0,
                 replica_sigma=None, refine=12):
    """**折叠图像**面板: 按 vaspkit/MATLAB 的方式铺 (k, E) 谱函数。

    物理: 折叠关系是 **超胞在 K 点的 N 条带 = 各候选原胞动量上各自的原胞带**,
    完备性 Σ_j w_j = 1。本函数用 ``full`` 模式的 .dat: 每条超胞带**只画一次**,
    ``w`` 是它在**匹配候选**(k' = 路径点 k 的那个候选)上的权重:
      * **主带** (w ≈ 1) ⇒ 就是原胞在 k 的带;
      * **折叠副本** (w ≈ 0) ⇒ 属于其它候选动量, 即原胞在另两个候选上的带。

    ⚠ **不要**把每个候选通道各画一遍(即已删除的 ``--unfold-mode fold``):
      同一超胞能量在 det(M) 个通道里完全相同, 重复画只会把图叠成过饱和亮块;
      副本本来就已经在 ``full`` 的全部超胞带里, 只是 w=0, 用 ``replica_value``
      给个固定显示值即可。

    ⚠ **为什么不用带号**: 展开结果的带号是**每点按能量重排的名次**, 同一条
    物理带在能级交叉处会换手 ⇒ 按带号画必然出现点状锯齿(实测能量跳变
    max 15.8 eV)。vaspkit 的 ``ENERGY.grd``/``WEIGHT.grd`` 与
    ``unfold_band_plot_mirror.m`` 也不按带号画, 而是直接
    ``pcolor(momentum, energy, weight)`` 把 (k, E) 网格铺开。本函数照此办理。

    ⚠ **为什么要在 k 方向加密** (``refine``): 路径上相邻 k 点的能量间隔最大
    0.48 eV, 远大于高斯宽度 ⇒ 相邻点的高斯不重叠 ⇒ 图上出现点状虚线
    (实测 30.5% 的相邻点间隔超过 σ)。⇒ 在 k 方向加密:
    能量用 **PCHIP 插值**(单调保形, 比线性光滑、不象样条那样过冲),
    权重取**最近邻**(主带/副本的身份是离散的; 若插值会在两者之间造出
    假的中间权重, 主带会出现红白条纹)。加密倍数按**区间最大能量变化**
    自适应(ΔE_step ≤ 0.25σ_min), ``refine`` 只是下限 —— 固定倍数在
    最陡的带处会串珠(实测 24 倍不够)。

    ``replica_value``: 副本(权重≈0)的带用这个固定值画出来。它们的真实权重
    就是 0, 用权重着色必然不可见 ⇒ 只能给一个约定的显示值。设 0 则不画副本。
    ``replica_sigma``: 副本的高斯宽度(默认同 ``sigma``)。
    """
    en = np.asarray(en, dtype=float)
    w = np.asarray(w, dtype=float)
    dist = np.asarray(dist, dtype=float)
    e_grid = np.linspace(lo, hi, n_energy)

    # --- k 方向加密: 能量 PCHIP 插值, 权重最近邻 ---
    #
    # ⚠ 加密倍数**按局部色散斜率自适应**, 不再用固定倍数: 每列沉积的是一条
    #   竖直高斯, 相邻列的能量差一旦超过高斯宽度, 陡带上的沉积彼此脱开,
    #   图上出现**串珠状虚线**(实测固定 24 倍在最陡的带处仍会脱开)。
    #   判据: 每个路径区间取各带最大能量变化 ΔE, 加密到 ΔE_step ≤ 0.25σ_min
    #   (副本的高斯更窄, σ_min = min(sigma, replica_sigma)); 下限 = refine
    #   (平缓区间维持原倍数即可), 上限 600 防内存失控。
    sig_r = sigma if replica_sigma is None else replica_sigma
    sig_min = min(sigma, sig_r)
    if refine and refine > 1:
        seg = np.nanmax(np.abs(np.diff(en, axis=1)), axis=0)
        dens = np.clip(np.ceil(seg / (0.25 * sig_min)).astype(int),
                       int(refine), 600)
        dens = np.where(np.isfinite(seg), dens, int(refine))
        cols = [dist[i] + np.diff(dist)[i] * np.arange(1, int(n)) / int(n)
                for i, n in enumerate(dens)]
        d_new = np.unique(np.concatenate([dist] + cols))
    else:
        d_new = dist
    A = np.zeros((d_new.size, n_energy), dtype=float)
    for b in range(en.shape[0]):
        # 能量插值: PCHIP(单调保形三次插值, 不过冲)优先 —— 比线性光滑,
        # 不会像三次样条那样在交叉处甩出过冲; k 点有重复/不足两个时退回线性。
        eb = en[b]
        m = np.isfinite(eb)
        e_new = None
        if m.sum() >= 2 and np.all(np.diff(dist[m]) > 0):
            try:
                from scipy.interpolate import PchipInterpolator
                e_new = PchipInterpolator(dist[m], eb[m],
                                          extrapolate=False)(d_new)
            except Exception:
                e_new = None
        if e_new is None:
            e_new = np.interp(d_new, dist, eb)
        # ⚠ 沉积振幅用**权重的线性插值**, 不用最近邻: 主带与折叠副本在能级
        #   交叉处交换身份, 真实权重沿 k 是光滑函数(超胞本征态在避免交叉处
        #   连续混合); 最近邻把这次交换画成区间中点处的一刀**竖直切断**
        #   (亮脊在翻转列戛然而止 —— "竖线劈裂"假象)。线性插值给出光滑交接;
        #   与 replica_value 取 max 保证副本行(w≈0)仍是约定的显示值 0.11,
        #   纯主带行(w≡1)插值后仍是 1, 不会出现假条纹。
        w_new = np.interp(d_new, dist, w[b])
        is_main = w_new > main_thresh
        val = np.maximum(w_new, replica_value)
        sg = np.where(is_main, sigma, sig_r)
        ok = np.isfinite(e_new) & (val > 0.0)
        if not ok.any():
            continue
        diff = e_grid[None, :] - e_new[ok][:, None]
        A[ok] += val[ok][:, None] * np.exp(-0.5 * (diff / sg[ok][:, None]) ** 2)
    if bg:
        ax.set_facecolor(bg)
    # ⚠ 渲染用**均匀 k 网格 + imshow**, 不直接 pcolormesh 非均匀列: 自适应加密
    #   的列宽差异极大(陡带区间比平缓区密 20 倍), Agg 栅格化时亚像素宽的四边形
    #   与像素网格拍频, 会在图上留下周期性的**竖直细缝**(劈裂假象; A 数组本身
    #   已验证无缺陷)。重采样到均匀网格后 imshow 渲染, 无拍频; 显示级双线性
    #   插值让脊更细。显示插值不改数据: 带位置由 PCHIP 决定, 权重身份仍是
    #   最近邻。
    n_plot = min(4 * d_new.size, 2400)
    d_plot = np.linspace(d_new[0], d_new[-1], n_plot)
    A_plot = np.empty((n_plot, A.shape[1]))
    for i in range(A.shape[1]):
        A_plot[:, i] = np.interp(d_plot, d_new, A[:, i])
    im = ax.imshow(A_plot.T, origin="lower", aspect="auto",
                   extent=(d_plot[0], d_plot[-1],
                           e_grid[0] - e_f, e_grid[-1] - e_f),
                   cmap=cmap, vmin=0.0, vmax=vmax,
                   interpolation="bilinear", rasterized=rasterized)
    return im


def lines_panel(ax, dist, en, e_f, lo, hi):
    """原胞: 原 band 本身, 纯蓝线。"""
    keep = np.concatenate([[True], np.diff(dist) > 0])
    for b in range(en.shape[0]):
        e = en[b, keep] - e_f
        m = np.isfinite(e)
        if m.sum() >= 2:
            ax.plot(dist[keep][m], e[m], color="#1f3fbf", linewidth=1.0,
                    solid_capstyle="round")
    ax.axhline(0.0, color="k", linestyle="--", linewidth=0.9, zorder=3)
    ax.set_ylim(lo - e_f, hi - e_f)
    ax.set_xlim(dist[0], dist[-1])


def wrap_text(text, width=56):
    """按显示宽度折行"""
    import textwrap
    return chr(10).join(textwrap.wrap(text, width))


LBL = {
    "kx": {"zh": "k-path (2π/Å)", "en": r"k-path  (2$\pi$/Å)"},
    "ey": {"zh": "E − E$_F$  (eV)", "en": r"$E-E_F$  (eV)"},
    "sw": {"zh": "spectral weight (归一化, 按画窗)", "en": "spectral weight (normalized to the plotted window)"},
    "low": {"zh": "Low", "en": "Low"},
    "high": {"zh": "High", "en": "High"},
    "pan_a": {"zh": "原胞 band (直接算)", "en": "primitive band (direct calc.)"},
    "bands": {"zh": "条带", "en": "bands"},
}


def add_hbar(fig, rect, lang="zh"):
    """底部横向色条(左 Low 右 High)"""
    cax = fig.add_axes(rect)
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1),
                                      cmap=plt.get_cmap("jet"))
    sm.set_array(np.linspace(0, 1, 256))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set_visible(False)
    cax.text(-0.012, 0.5, LBL["low"][lang], transform=cax.transAxes, ha="right",
             va="center", fontsize=10)
    cax.text(1.012, 0.5, LBL["high"][lang], transform=cax.transAxes, ha="left",
             va="center", fontsize=10)
    cax.set_xlabel(LBL["sw"][lang], fontsize=8, labelpad=2)
    return cax


def kpath_marks(ax, labels, dark):
    """k 路径的竖线 + 高对称点标签。

    ⚠ 标签画在**坐标区外面**(白底), 所以文字一律黑色; 竖线在热图(深底)上
    用白线、在原胞(白底)面板上用灰线。
    ⚠ 位于坐标区两端的标签改成左/右对齐, 否则会被裁掉。
    """
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    for name, d in labels:
        ax.axvline(d, color="w" if dark else "0.6", linewidth=0.5,
                   alpha=0.6, zorder=2)
        if d - x0 < 0.06 * span:
            ha = "left"
        elif x1 - d < 0.06 * span:
            ha = "right"
        else:
            ha = "center"
        ax.text(d, -0.105, name, transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=9, color="k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--prim-dat", required=True)
    ap.add_argument("--unfold", required=True, help="逗号分隔的 .dat")
    ap.add_argument("--titles", required=True)
    ap.add_argument("--labels", default="", help="名:距离,逗号分隔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--e-min", type=float, default=-4.2)
    ap.add_argument("--e-max", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--suptitle", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--split-dir", default="", help="每个面板另存一张单独的图")
    ap.add_argument("--split-prefix", default="panel")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh",
                    help="图内固定文字的语言")
    ap.add_argument("--split-suptitle", default="",
                    help="小图用的标题(默认沿用 --suptitle)")
    args = ap.parse_args()

    labels = []
    for item in args.labels.split(","):
        if item.strip():
            name, pos = item.split(":")
            labels.append((name.strip(), float(pos)))

    dp, ep, wp = read_dat(args.prim_dat)
    figs = [(t.strip(), read_dat(p.strip()))
            for t, p in zip(args.titles.split(","), args.unfold.split(","))]

    n = len(figs) + 1
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5.6), squeeze=False)
    axes = axes[0]

    # ---- (a) 原胞: 蓝线 ----
    lines_panel(axes[0], dp, ep, args.ef, args.e_min, args.e_max)
    axes[0].set_title(f"(a) {LBL['pan_a'][args.lang]}\n"
                      f"{ep.shape[0]} {LBL['bands'][args.lang]}", fontsize=11)
    if args.split_dir:
        os.makedirs(args.split_dir, exist_ok=True)
        f1, a1 = plt.subplots(figsize=(6.4, 6.6))
        lines_panel(a1, dp, ep, args.ef, args.e_min, args.e_max)
        a1.set_title(f"(a) {LBL['pan_a'][args.lang]}\n"
                     f"{ep.shape[0]} {LBL['bands'][args.lang]}", fontsize=11)
        a1.set_xlabel("k-path (2π/Å)", labelpad=32)
        a1.set_ylabel("E − E$_F$  (eV)")
        a1.tick_params(labelsize=8)
        kpath_marks(a1, labels, dark=False)
        f1.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.20)
        st = args.split_suptitle or args.suptitle
        if st:
            f1.suptitle(st, fontsize=12, y=0.975)
        if args.note:
            f1.text(0.5, 0.945, wrap_text(args.note, 58), ha="center",
                    va="top", fontsize=8.5, color="0.35")
        out1 = os.path.join(args.split_dir, f"{args.split_prefix}_a.png")
        f1.savefig(out1, dpi=160)
        plt.close(f1)
        print("  wrote", out1)

    # ---- (b)(c)... 超胞反折叠: 热图 ----
    for i, (ax, (title, (d, e, w))) in enumerate(zip(axes[1:], figs)):
        heatmap_panel(ax, d, e, w, args.ef, args.e_min, args.e_max,
                      args.sigma)
        ax.set_title(f"({chr(ord('b') + i)}) {title}\n"
                     f"{e.shape[0]} {LBL['bands'][args.lang]}", fontsize=11)
        if args.split_dir:
            f1, a1 = plt.subplots(figsize=(6.4, 6.6))
            heatmap_panel(a1, d, e, w, args.ef, args.e_min, args.e_max,
                          args.sigma)
            a1.set_title(f"({chr(ord('b') + i)}) {title}\n"
                         f"{e.shape[0]} {LBL['bands'][args.lang]}", fontsize=11)
            a1.set_xlabel(LBL["kx"][args.lang], labelpad=32)
            a1.set_ylabel(LBL["ey"][args.lang])
            a1.tick_params(labelsize=8)
            kpath_marks(a1, labels, dark=True)
            add_hbar(f1, [0.24, 0.085, 0.46, 0.014], args.lang)
            f1.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.24)
            st = args.split_suptitle or args.suptitle
            if st:
                f1.suptitle(st, fontsize=12, y=0.975)
            if args.note:
                f1.text(0.5, 0.945, wrap_text(args.note, 58), ha="center",
                        va="top", fontsize=8.5, color="0.35")
            out1 = os.path.join(args.split_dir,
                                f"{args.split_prefix}_{chr(ord('b') + i)}.png")
            f1.savefig(out1, dpi=160)
            plt.close(f1)
            print("  wrote", out1)

    for i, ax in enumerate(axes):
        ax.set_xlabel("k-path (2π/Å)", labelpad=32)
        ax.set_ylabel("E − E$_F$  (eV)")
        ax.tick_params(labelsize=8)
        kpath_marks(ax, labels, dark=(i > 0))
    # 底部横向色条(左 Low 右 High)
    add_hbar(fig, [0.40, 0.055, 0.22, 0.016], args.lang)
    if args.suptitle:
        fig.suptitle(args.suptitle, fontsize=13, y=0.985)
    if args.note:
        fig.text(0.5, 0.008, args.note, ha="center", fontsize=9,
                 color="0.35")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.865, bottom=0.25,
                        wspace=0.24)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
