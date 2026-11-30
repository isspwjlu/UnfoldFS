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


def _match_traj(en, w):
    """逐区间把左端行与右端行按 |ΔE| + 0.25|Δw| 最小配对(匈牙利算法)。

    返回 perm (n_k-1, n_band): ``perm[i][j]`` = 左端第 j 行在右端的行号。
    只在相邻两点间局部配对, 不做跨路径的全局链式追踪。

    ⚠ 权重差项: 真实带的谱权重沿 k 光滑变化, 交叉两侧的两条带权重
      截然不同(主带 w≈1, 副本 w≈0)。只用 |ΔE| 时, 近简并交叉处
      "弹跳"配对(能量更连续)会赢, 主带被画成 V 形拐点(实测
      dist≈0.23/0.35/2.53 处的残留刻痕即此); 加权重差项后配对沿
      权重光滑的物理带延续, 拐点消失。
    """
    from scipy.optimize import linear_sum_assignment
    n_band, n_k = en.shape
    perm = np.empty((max(n_k - 1, 0), n_band), dtype=int)
    for i in range(n_k - 1):
        cost = (np.abs(en[:, i][:, None] - en[:, i + 1][None, :])
                + 0.25 * np.abs(w[:, i][:, None] - w[:, i + 1][None, :]))
        perm[i] = linear_sum_assignment(cost)[1]
    return perm


def _traj_dens(en, perm, sig_min, refine):
    """自适应加密倍数: 判据 = **匹配后轨迹**的区间能量变化。

    原始行差在交叉处被换手夸大, 会把平缓区间误判成陡带。判据:
    每区间取各轨迹 |ΔE| 的最大值, 加密到 ΔE_step ≤ 0.25·sig_min;
    下限 = refine(平缓区间维持原倍数即可), 上限 600 防内存失控。
    """
    n_band, n_k = en.shape
    if refine and refine > 1 and n_k > 1:
        seg = np.abs(en[perm, np.arange(1, n_k)[:, None]]
                     - en[:, :-1].T).max(axis=1)
        dens = np.clip(np.ceil(seg / (0.25 * sig_min)).astype(int),
                       int(refine), 600)
        return np.where(np.isfinite(seg), dens, int(refine))
    return np.ones(max(n_k - 1, 0), dtype=int)


def heatmap_panel(ax, dist, en, w, e_f, lo, hi, sigma, cmap="jet",
                  rasterized=False, norm=None, wcol=None, refine=24,
                  n_plot=None):
    """A(k,E) 热图: 颜色 = 按画窗归一化的权重, y 轴 = E - E_F。

    ``norm`` 可传 matplotlib 的 Normalize/LogNorm; 缺省是线性 0..1。
    ``wcol``: 直接给定**颜色值**(与 w 同形)⇒ 绕开"按画窗归一化的权重"这一步,
    用来画别的编码(例如"到原胞带的能量偏差")。给定它时 norm/vmin/vmax 直接
    作用在 wcol 上。

    ⚠ 2026-11-29 起与 ``folded_panel`` 同一套**轨迹**口径(匹配/加密/渲染的
      理由见其 docstring): 逐区间匈牙利配对(代价含权重差项)→ 能量与颜色都
      **沿匹配轨迹**线性插值(单层沉积: 颜色就是权重, 不分主带/副本)→
      重采样到均匀 k 网格后 imshow。旧实现(逐行沉积 + pcolormesh)在能级
      交叉处把行画成 X 交叉、颜色在中点垂直切断, 非均匀列还与像素网格
      拍频出竖缝 —— CDW 图(fig7)实测有点状竖纹与块状像素。
    """
    en = np.asarray(en, dtype=float)
    dist = np.asarray(dist, dtype=float)
    w = np.asarray(w, dtype=float)
    # 路径端点被算两次 => 去重(否则配对/沉积画退化区间)
    keep = np.concatenate([[True], np.diff(dist) > 0])
    dist = dist[keep]
    en = en[:, keep]
    w = w[:, keep]
    if wcol is None:
        bl = np.nanmin(en, axis=1)[:, None]
        bh = np.nanmax(en, axis=1)[:, None]
        mask = np.broadcast_to((bh >= lo) & (bl <= hi), w.shape)
        wcol = band._band_figure_colors(w, "linear", mask=mask).reshape(w.shape)
    else:
        wcol = np.asarray(wcol, dtype=float).reshape(w.shape)[:, keep]
    step = max((hi - lo) / 1400.0, 1e-3)
    e_grid = np.arange(lo, hi + 0.5 * step, step)

    perm = _match_traj(en, w)
    dens = _traj_dens(en, perm, sigma, refine)
    n_band, n_k = en.shape
    A = np.zeros((int(dens.sum()), e_grid.size))
    d_cols = np.empty(int(dens.sum()))
    tc = max(1, int(2.0e6 // max(n_band * e_grid.size, 1)))
    c0 = 0
    for i in range(n_k - 1):
        n = int(dens[i])
        t = np.arange(n) / n
        e_l, e_r = en[:, i], en[perm[i], i + 1]
        c_l, c_r = wcol[:, i], wcol[perm[i], i + 1]
        good = (np.isfinite(e_l) & np.isfinite(e_r)
                & np.isfinite(c_l) & np.isfinite(c_r))
        d_cols[c0:c0 + n] = dist[i] + (dist[i + 1] - dist[i]) * t
        if good.any():
            E_tr = e_l[good][:, None] + (e_r[good] - e_l[good])[:, None] * t
            C_tr = c_l[good][:, None] + (c_r[good] - c_l[good])[:, None] * t
            for t0 in range(0, n, tc):
                t1 = min(n, t0 + tc)
                diff = e_grid[None, None, :] - E_tr[:, t0:t1, None]
                g = C_tr[:, t0:t1, None] * np.exp(-0.5 * (diff / sigma) ** 2)
                A[c0 + t0:c0 + t1] += g.sum(axis=0)
        c0 += n
    # 渲染用**均匀 k 网格 + imshow**(理由见 folded_panel 的渲染管线注释:
    # 面积平均重采样 + imshow; pcolormesh 的亚像素四边形在低 dpi 下摩尔纹
    # 点串)。列数由 _display_cols 按栅格宽度自适应。
    if n_plot is None:
        n_plot = _display_cols(ax, d_cols.size)
    d_plot = np.linspace(dist[0], dist[-1], int(n_plot))
    A_plot = _resample_avg(A, d_cols, d_plot)
    kw = {} if norm is not None else dict(vmin=0.0, vmax=1.0)
    im = ax.imshow(A_plot.T, origin="lower", aspect="auto",
                   extent=(d_plot[0], d_plot[-1],
                           e_grid[0] - e_f, e_grid[-1] - e_f),
                   cmap=cmap, norm=norm, interpolation="bilinear",
                   rasterized=rasterized, zorder=1, **kw)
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


def _display_cols(ax, d_cols_size, floor=384, cap=2400):
    """显示网格的列数: 与**栅格宽度**匹配。

    pcolormesh 的四边形比显示像素窄得多时(固定 2400 列 ≫ 窄面板的
    ~340 个栅格像素), Agg 栅格化的亚像素四边形与像素网格拍频 —— 陡带
    呈点状虚线(实测 fig1 的 (b)(c) 面板, PDF 按 300 dpi 栅格化, 与
    ``prb_style.save`` 一致)。目标: 四边形宽 ≥ ~1 像素 ⇒ 列数 ≈
    1.2 × 面板栅格宽。同时**下采样不能超过 ~8 倍**: ``np.interp`` 跳列
    取样会把陡带高斯斑的间距拉开 d_cols/8 倍(d_cols 很大时按它放宽下限)。
    """
    w_px = ax.get_position().width * ax.figure.get_size_inches()[0] * 300
    return int(np.clip(max(1.2 * w_px, d_cols_size / 8.0), floor, cap))


def _resample_avg(A, d_cols, d_plot):
    """把非均匀列的沉积数组**面积平均**重采样到均匀显示网格。

    ⚠ 不能用 ``np.interp``(跳列点采样): 陡脊在固定 E 行上的 k 向宽度只有
      ~十几个沉积子列(σ/ΔE_step), 点采样会隔列跳过 bump ⇒ 渲染成**点串**
      (实测 fig1 (b)(c) 面板的陡带橙蓝交替点链 —— 沉积数组本身逐位验证是
      连续的, 峰值 0.999)。面积平均对每个显示列取其 k 跨度内所有子列的
      均值, 给出连续的脊; 这也正是有限 k 分辨率下像素积分的物理口径。
    """
    half = 0.5 * (d_plot[1] - d_plot[0])
    lo_i = np.searchsorted(d_cols, d_plot - half, side="left")
    hi_i = np.searchsorted(d_cols, d_plot + half, side="right")
    cs = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(A, axis=0)])
    n = (hi_i - lo_i)[:, None]
    return (cs[hi_i] - cs[lo_i]) / np.maximum(n, 1)


def folded_panel(ax, dist, en, w, e_f, lo, hi, sigma,
                 cmap="turbo", rasterized=False, main_thresh=0.5,
                 replica_value=0.12, bg=None, n_energy=1400, vmax=1.0,
                 replica_sigma=None, refine=12, n_plot=None):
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

    ⚠ **为什么按"轨迹"而不是按"行"插值** (2026-11-29 画法修订): 展开结果的
      行是**每点按能量重排的名次**, 能级交叉处同一条物理带会换手 ⇒ 对行插值
      (无论能量 PCHIP 还是权重线性)都会在换手区间把两条真实轨迹画成 X 交叉,
      并把亮脊的权重在中点垂直切断 —— 陡带的"串珠/竖线劈裂"都源于此
      (实测换手处行间能量跳变 max 15.8 eV)。本函数先**逐区间做匈牙利匹配**
      (最小化 |ΔE|, 只在相邻两点间局部配对, 不做跨路径的全局链式追踪), 把行
      重连成物理轨迹; 能量与权重都**沿轨迹**线性插值 —— 主带轨迹的显示值
      恒 ≥ ``replica_value``, 不再中途归零。加密 ≥24 倍时区间内线性插值与
      光滑插值逐像素不可分, 不必再上三次插值。

    ⚠ **两层语义**(底层副本 / 顶层主带; 用户 2026-11-29 指定): 主带轨迹
      (区间两端权重任一 > ``main_thresh``)沉积进 A_main, 其余沉积进 A_rep,
      显示时用**单数组** ``where(A_main ≥ replica_value, A_main, A_rep)``
      合成 —— 副本(蓝)永远画在主带(红)之下, 主脊在任何副本交叠处都保持
      全亮度, 不会被低权重层的裙边压暗。(合成单数组后一次 imshow 渲染;
      叠两个渲染层在亚像素四边形下会层间透色。)

    ⚠ **为什么要在 k 方向加密** (``refine``): 路径上相邻 k 点的能量间隔最大
    ~0.17 eV, 远大于高斯宽度 ⇒ 相邻点的高斯不重叠 ⇒ 图上出现点状虚线。
    加密倍数按**匹配后轨迹**的区间能量变化自适应(ΔE_step ≤ 0.25σ_min;
    原始行差在交叉处被换手夸大, 不能用作判据), ``refine`` 只是下限,
    上限 600 防内存失控。

    ``replica_value``: 副本(权重≈0)的带用这个固定值画出来。它们的真实权重
    就是 0, 用权重着色必然不可见 ⇒ 只能给一个约定的显示值。设 0 则不画副本。
    ``replica_sigma``: 副本的高斯宽度(默认同 ``sigma``)。
    """
    en = np.asarray(en, dtype=float)
    w = np.asarray(w, dtype=float)
    dist = np.asarray(dist, dtype=float)
    e_grid = np.linspace(lo, hi, n_energy)
    n_band, n_k = en.shape

    sig_r = sigma if replica_sigma is None else replica_sigma
    sig_min = min(sigma, sig_r)

    # --- 1) 轨迹匹配 + 2) 自适应加密: 共享 helper(理由见 _match_traj /
    #       _traj_dens 的 docstring) ---
    perm = _match_traj(en, w)
    dens = _traj_dens(en, perm, sig_min, refine)

    # --- 3) 轨迹段沉积: 每区间把 [dist[i], dist[i+1]) 分成 n 个子列, 能量与
    #       权重都沿匹配轨迹线性插值; 主带轨迹沉积进 A_main, 副本轨迹沉积进
    #       A_rep。两层分开铺, 分层渲染才有"副本压不暗主脊"的保证。 ---
    A_main = np.zeros((int(dens.sum()), n_energy))
    A_rep = np.zeros_like(A_main)
    d_cols = np.empty(int(dens.sum()))
    tc = max(1, int(2.0e6 // max(n_band * n_energy, 1)))
    c0 = 0
    for i in range(n_k - 1):
        n = int(dens[i])
        t = np.arange(n) / n
        e_l, e_r = en[:, i], en[perm[i], i + 1]
        w_l, w_r = w[:, i], w[perm[i], i + 1]
        good = (np.isfinite(e_l) & np.isfinite(e_r)
                & np.isfinite(w_l) & np.isfinite(w_r))
        d_cols[c0:c0 + n] = dist[i] + (dist[i + 1] - dist[i]) * t
        if good.any():
            e_l, e_r = e_l[good], e_r[good]
            w_l, w_r = w_l[good], w_r[good]
            E_tr = e_l[:, None] + (e_r - e_l)[:, None] * t
            W_tr = w_l[:, None] + (w_r - w_l)[:, None] * t
            is_main = np.maximum(w_l, w_r) > main_thresh
            val = np.maximum(W_tr, replica_value)
            sg = np.where(is_main, sigma, sig_r)[:, None, None]
            msk = is_main[:, None, None]
            for t0 in range(0, n, tc):
                t1 = min(n, t0 + tc)
                diff = e_grid[None, None, :] - E_tr[:, t0:t1, None]
                g = val[:, t0:t1, None] * np.exp(-0.5 * (diff / sg) ** 2)
                A_main[c0 + t0:c0 + t1] += np.where(msk, g, 0.0).sum(axis=0)
                A_rep[c0 + t0:c0 + t1] += np.where(~msk, g, 0.0).sum(axis=0)
        c0 += n
    if bg:
        ax.set_facecolor(bg)
    # ⚠ 渲染管线(2026-11-29 定稿):
    #   ① 沉积在自适应加密的非均匀列上 → **面积平均**重采样到均匀显示网格
    #     (_resample_avg; np.interp 的跳列点采样会隔列跳过陡脊的窄 bump,
    #     把它打成点串);
    #   ② 主带/副本用**单数组**合成(分层语义, 见下);
    #   ③ **imshow** 渲染 —— 不能用 pcolormesh: 显示列数多于显示像素时
    #     (低 dpi 预览 160 dpi 下窄面板只有 ~180 px), QuadMesh 对每个亚像素
    #     四边形各自反走样, 陡带阶梯上出现**橙蓝交替的摩尔纹点串**(实测:
    #     同一数组 160 dpi pcolormesh 点串、300 dpi 消失、imshow 两种 dpi
    #     都干净; ①的 np.interp 点采样是另一个独立的点串来源)。
    if n_plot is None:
        n_plot = _display_cols(ax, d_cols.size)
    d_plot = np.linspace(dist[0], dist[-1], int(n_plot))
    A_rep_p = _resample_avg(A_rep, d_cols, d_plot)
    A_main_p = _resample_avg(A_main, d_cols, d_plot)
    # 分层语义(用户 2026-11-29 指定: 副本在下、主带在上)用**单数组合成**实现:
    #   A_disp = where(A_main ≥ replica_value, A_main, A_rep)
    # 主脊在任何副本交叠处保持全亮度, 主带的暗裙不盖副本的亮芯 —— 与
    # "副本层铺底 + 主带层掩裙叠顶"逐像素等价; 且单层渲染不存在层间 alpha
    # 透色。
    tiny = replica_value if replica_value > 0 else 0.0
    A_disp = np.where(A_main_p >= tiny, A_main_p, A_rep_p)
    im = ax.imshow(A_disp.T, origin="lower", aspect="auto",
                   extent=(d_plot[0], d_plot[-1],
                           e_grid[0] - e_f, e_grid[-1] - e_f),
                   cmap=cmap, vmin=0.0, vmax=vmax,
                   interpolation="bilinear", rasterized=rasterized, zorder=1)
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
