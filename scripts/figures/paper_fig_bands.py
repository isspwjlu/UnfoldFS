"""论文图 1: 展开能带(PRB 版式)。

口径(与 ``scripts/figures/README.md`` 一致):
  * y 轴 = E − E_F, E_F = 0;
  * 原胞面板 = **原 band 本身、纯蓝线**(标准答案, 用最朴素的线图画);
  * 超胞面板的编码由 ``--color-by`` 决定: ``weight``(谱权重) /
    ``offset``(到最近原胞带的能量偏差) / ``highlight`` / ``turbo_bg`` /
    ``folded``(**平面波论文用的折叠图像**: 主带 + 折叠副本);
  * ``--absolute-window`` 时 ``--e-min/--e-max`` 按绝对能量解释(旧流水线),
    否则按相对 E_F 的窗口解释(默认)。

PRB 版式(与 ``prb_style.py`` 一致):
  * 画布 7.0 in 宽 = PRB 全栏 \\linewidth ⇒ 图里写的字号就是印刷磅值;
  * 图内**不写总标题、不写长注释**(caption 承担);
  * 竖直色标放在最右侧(与四个面板同高; 低在底、高在顶), 刻度数字在色标
    右侧, 标题沿色条竖排; 图上**不画**画布底部的横向色标。

用法:
  python paper_fig_bands.py --ef -1.501119 \
      --prim-dat tas2_prim.dat --unfold tas2_full_sc.dat,tas2_full_scsqrt3.dat \
      --labels "0:0,1.078:1,1.700:2,2.945:3" \
      --titles "primitive cell (direct calculation),3×1×1 supercell,√3×√3 supercell" \
      --out fig1_TaS2_bands.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prb_style as S
from plot_band import read_dat, heatmap_panel, lines_panel, folded_panel

# 展开能带的色标: turbo。低端是**深蓝紫**, 而 A(k,E) 在带外几乎为 0 ⇒
# 底色就是深蓝(与旧 paper 的图同色系), 带被点亮成暖色。
CMAP = "turbo"
# "到原胞带的能量偏差"的色标: 偏差小 = 亮(magma_r 的高端), 偏差大 = 暗
CMAP_OFFSET = "magma_r"
# 折叠副本的色标: 单色(不用 turbo), 让它与主带(暖色 turbo)明显区分,
# 又不至于抢主带的戏。bone = 浅灰蓝, 在深底上像"影子"。
# 折叠副本的颜色:
#   turbo 模式 ⇒ 取 turbo 蓝段的代表色(与主带共用一张色标, 读者一眼知道它是
#                 色标上的某一档);
#   独立颜色 ⇒ 冷蓝, 与主带的暖色明显区分.
# 折叠图像的色标: jet(vaspkit/MATLAB 风格) + 深紫底(#30123b, 与 fig4 的
# turbo 低端同色, 全篇统一)
CMAP_FOLDED = "turbo"
BG_FOLDED = "#30123b"
CMAP_ERR = ["#d43b1b", "#1f6fb4"]

# 本图 4 个面板很窄(7 in 宽塞 4 栏, 右侧还要留一条竖直色标), 英文面板标题较长
# ("(a) primitive cell (direct calculation)" 在 9 pt 下宽 1.92 in) ⇒ 用
# house style 的 FS_TITLE 会与 (b) 的标题相碰。比 FS_TITLE 小 0.5 pt(仍 ≥ 8 pt)。
TITLE_FS = S.FS_TITLE - 0.5

# highlight 模式的自定义色标: **深紫底**(与 fig4 的 turbo 低端 #30123b 同色,
# 全篇统一) + 明显可辨的副本色 + 最亮的原胞带。
# 为什么不用 turbo 原样: turbo 的低端(深紫 0.19,0.07,0.23)与副本所在的
# 中低饱和蓝(0.28,0.40,0.87)只差饱和度 ⇒ 深底图上**背景与副本分不开**。
# 下面三个都**保持深紫底不动**, 只把副本那一段拉到明显的暖色/冷色上。
CMAP_HL = {
    "ember": LinearSegmentedColormap.from_list("hl_ember", [
        (0.00, "#30123b"), (0.22, "#5c2418"), (0.50, "#a8541f"),
        (0.80, "#e8a552"), (1.00, "#fff6dc")]),
    "cyan": LinearSegmentedColormap.from_list("hl_cyan", [
        (0.00, "#30123b"), (0.22, "#123a52"), (0.50, "#1f7f9e"),
        (0.80, "#63d3e0"), (1.00, "#fff6dc")]),
    "green": LinearSegmentedColormap.from_list("hl_green", [
        (0.00, "#30123b"), (0.22, "#1d3a2a"), (0.50, "#3f7d46"),
        (0.80, "#8fd06a"), (1.00, "#fff6dc")]),
}

# 图内固定文字(en = 原样, zh = 中文)。面板标题 (a)(b)(c) 由 --titles 传入,
# 放在这里的是**图脚本自己写**的那些字。
LBL = {
    "path_dist": {"en": "path distance", "zh": "沿路径的距离"},
    "err":       {"en": "error (meV)", "zh": "误差（meV）"},
    "rebuild":   {"en": "(d) rebuild error", "zh": "(d) 重建误差"},
    "low":       {"en": "Low", "zh": "低"},
    "high":      {"en": "High", "zh": "高"},
    # 竖直色标的标题(写在色条右侧, 旋转 90°)
    "cb_weight": {"en": "spectral weight",
                  "zh": "谱权重"},
    "cb_offset": {"en": "deviation from the nearest primitive-cell band (eV)",
                  "zh": "到最近原胞带的能量偏差（eV）"},
    "cb_match":  {"en": "deviation from the nearest primitive-cell band (eV)",
                  "zh": "到最近原胞带的能量偏差（eV）"},
    # folded 模式: 主带色标的标题 + 副本色标的说明
    # 色条画的是 A(k,E) = Σ w·exp(...)，不是裸权重；沿带芯 A≈w，晕里更低。
    "cb_main":   {"en": "spectral function A(k,E) of the main bands",
                  "zh": "主带的谱函数 A(k,E)"},
}


def kpath_marks(ax, labels, dark: bool):
    """k 路径竖线 + 高对称点标签。

    标签画在坐标区**外面**(白底)⇒ 文字一律黑色; 热图(深底)上竖线用白线。
    两端的标签改成左/右对齐, 否则会被裁掉。
    """
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    for name, d in labels:
        ax.axvline(d, color="w" if dark else "0.75", linewidth=0.6,
                   alpha=0.55, zorder=2)
        if d - x0 < 0.06 * span:
            ha = "left"
        elif x1 - d < 0.06 * span:
            ha = "right"
        else:
            ha = "center"
        # 高对称点标记**贴着下边框**(不要再留一大截空白)
        ax.text(d, -0.022, name, transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=S.FS_TICK, color="k")


def add_vbar(fig, rect, label, norm=None, lang="en", cmap=None, invert=False,
             low_text=None, high_text=None, show_label=True,
             ticks=None, tick_labels=None):
    """竖直色条: 低在底、高在顶, 贴在面板右侧(不画底部横向色条)。

    ``cmap``: 覆盖默认色图(给"偏差"编码用)。
    ``invert``: True 时把色标**反向**——偏差编码用 ``magma_r`` 时偏差小 = 亮,
    所以亮的(上端)应该标成 "0", 暗的(下端)标成最大值。
    ``low_text`` / ``high_text``: 覆盖两端的文字(偏差编码要写 "0" / "max")。
    ``ticks`` / ``tick_labels``: 显式数值刻度(折叠图像的谱函数用 0/0.5/1,
    此时不画两端文字); 省略时退化为只在色条两端标 ``low_text``/``high_text``。
    """
    cax = fig.add_axes(rect)
    if norm is None:
        norm = matplotlib.colors.Normalize(0, 1)
    sm = matplotlib.cm.ScalarMappable(norm=norm,
                                      cmap=plt.get_cmap(cmap or CMAP))
    sm.set_array(np.linspace(0, 1, 256))
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.outline.set_linewidth(S.LW_THIN)
    if ticks is not None:
        cb.set_ticks(ticks)
        if tick_labels is not None:
            cb.set_ticklabels(tick_labels)
        cb.ax.tick_params(labelsize=S.FS_TICK, length=2.5,
                          width=S.LW_THIN, pad=1.5)
    else:
        cb.set_ticks([])
        if invert:
            # 反向: 色条本身不翻转, 只把两端的标签换位(上端=亮端=偏差 0)
            lo, hi = (high_text or LBL["high"][lang]), \
                     (low_text or LBL["low"][lang])
        else:
            lo, hi = (low_text or LBL["low"][lang]), \
                     (high_text or LBL["high"][lang])
        cax.text(0.5, -0.018, lo, transform=cax.transAxes, ha="center",
                 va="top", fontsize=S.FS_ANNOT)
        cax.text(0.5, 1.018, hi, transform=cax.transAxes, ha="center",
                 va="bottom", fontsize=S.FS_ANNOT)
    if show_label:
        cb.set_label(label, fontsize=S.FS_ANNOT, labelpad=3)
    return cax


def offset_colors(en, ep):
    """每个展开态到**最近**原胞带的能量偏差 (eV), 同形于 en。

    为什么用它: 平面波严格权重下**大多数**展开态几乎完整属于唯一一个候选
    动量(约 95% 的态主导度 > 0.99) ⇒ 权重集中在上端, 任何色标都拉不开
    ⇒ 整条带一个颜色。真正有层次的是**能量**: 原胞的带对应偏差 ~0, 副本
    偏离 0.1~1 eV, 且不同副本的偏离各不相同 ⇒ 颜色能把"原胞的带"与
    "各个副本"分开。
    """
    en = np.asarray(en, dtype=float)
    ep = np.asarray(ep, dtype=float)
    out = np.full(en.shape, np.nan)
    for i in range(en.shape[1]):          # 沿路径逐点
        eu = en[:, i]
        ok = np.isfinite(eu)
        if not ok.any():
            continue
        epi = ep[:, i]
        epi = epi[np.isfinite(epi)]
        if epi.size == 0:
            continue
        out[ok, i] = np.abs(eu[ok][:, None] - epi[None, :]).min(axis=1)
    return out


def turbo_dim_blue(dim=0.55, v_lo=0.03, v_hi=0.38):
    """把 turbo **中段的蓝**压暗, 背景(v=0)与暖色段(v>=v_hi)原样保留。

    为什么: turbo 的蓝段(v≈0.05~0.38)是带的高斯晕, 亮度很高, 在深底图上
    比带芯还抢眼, 读者会以为那是"低权重的副本"。压暗它之后, 带芯(黄/红/白)
    才是视觉主体, 蓝晕退成陪衬。

    ⚠ 实测: 图里的蓝晕**全部来自强带**(把弱条目置零后蓝区像素 7303→7303
    不变)⇒ 压暗蓝段压的是"晕", 不是"带芯"; 带芯在 v>=0.38, 不受影响。

    ``dim``: 压暗系数(1 = 不压暗)。``v_lo``/``v_hi``: 被压暗的 turbo 区间。
    """
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    base = plt.get_cmap(CMAP)
    n = 256
    cols = base(np.linspace(0, 1, n))[:, :3].copy()
    for i in range(n):
        v = i / (n - 1)
        if v_lo <= v <= v_hi:
            cols[i] = cols[i] * dim
    return _LSC.from_list(f"{CMAP}_dim", cols, N=n)


def turbo_with_bg(bg_hex, n_blend=3):
    """把 turbo 的**最低端**换成指定底色, 其余色彩原样保留。

    为什么: turbo 的 0 端是深紫 #30123b, 而带的高斯肩部从 turbo 的蓝紫段
    就开始爬升 ⇒ 底色与带晕只差饱和度, 深底图上分不开。把 0 端换成
    一个**对比更足**的底色, 带晕就跳出来了, 而青/绿/黄/红的层次一点不变。

    ⚠ ``n_blend`` 必须**极小**(默认 3/256 ≈ 1.2%): 实测 symlog 归一化后
    71% 的像素挤在 norm<0.005(= turbo 索引 0~1), 带晕从 norm=0.005 起就
    连续分布到 0.3 ⇒ 过渡带开大一点就会把蓝色晕一起吃掉(实测 10% 时
    蓝带完全消失)。

    ``n_blend``: 从 0 端往上用几个色阶做过渡(越少底色越"纯")。
    """
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    base = plt.get_cmap(CMAP)
    bg = matplotlib.colors.to_rgb(bg_hex)
    n = 256
    cols = base(np.linspace(0, 1, n))[:, :3]
    k = max(int(n_blend), 1)
    for i in range(k + 1):
        if i >= n:
            break
        t = i / k
        cols[i] = (1 - t) * np.array(bg) + t * cols[i]
    cols[0] = bg
    return _LSC.from_list(f"{CMAP}_bg", cols, N=n)


def highlight_colors(en, ep, tol=0.05, floor=0.12):
    """把**与原胞带重合**的展开态画亮, 其余(副本)压到暗底色。

    为什么需要它: 平面波严格权重下, 每个态几乎完全属于唯一一个候选动量
    (单候选主导度 0.99) ⇒ 在**当前路径点**上, 只有原胞的那些带权重非零,
    其它候选的带权重恰为 0 ⇒ 用权重着色时它们**根本画不出来**。
    于是 (b)(c) 面板只剩原胞的带, 读者看不出"超胞里还有多少副本"。

    编码改成"这个展开态离最近的一条原胞带有多远"(eV):
      * 偏差 < tol  ⇒ 颜色值 1(亮) ⇒ 它**就是**原胞的带;
      * 偏差大     ⇒ 颜色值 floor(暗) ⇒ 它是别的候选动量上的副本。
    偏差用**对数压缩**后再取 sqrt, 否则 0.1 eV 的偏差就已经压到全暗。
    """
    en = np.asarray(en, dtype=float)
    ep = np.asarray(ep, dtype=float)
    dev = np.full(en.shape, np.inf)
    for i in range(en.shape[1]):
        eu = en[:, i]
        ok = np.isfinite(eu)
        if not ok.any():
            continue
        epi = ep[:, i]
        epi = epi[np.isfinite(epi)]
        if epi.size == 0:
            continue
        dev[ok, i] = np.abs(eu[ok][:, None] - epi[None, :]).min(axis=1)
    # 偏差 -> [floor, 1]: 0 -> 1(亮), 大 -> floor(暗)
    d = np.where(np.isfinite(dev), dev, 1e3)
    t = np.sqrt(np.clip(d / 0.5, 0.0, 1.0))       # 0.5 eV 处到 1
    out = 1.0 - (1.0 - floor) * t
    out[dev < tol] = 1.0                          # 重合的带压到最亮
    return out


def rebuild_error(en, ep):
    """每个路径点上, 原胞带(全部)到最近展开态的能量偏差的**中位数** (eV)。

    对每条**原胞**带找最接近的展开态, 再取这些偏差的中位数 ⇒
    "这一条路径上, 典型原胞带被重建得有多准"。
    两个口径要点:
      * 对**原胞**带取中位(不是展开带): 展开带含大量平移副本, 对它们取中位
        会把量拉成噪声;
      * 用**全部**原胞带(不裁能量窗): 窗口内某些路径点只有 1-2 条带, 中位数
        不稳 ⇒ 用满带集的中位最稳(实测 1T-TaS2 落在 15-30 meV)。
    平面波严格权重下这个量是 meV 量级 ⇒ 它是"展开重建得准不准"的定量证据。
    """
    en = np.asarray(en, dtype=float)
    ep = np.asarray(ep, dtype=float)
    out = np.full(ep.shape[1], np.nan)
    for i in range(ep.shape[1]):
        epi = ep[:, i]
        epi = epi[np.isfinite(epi)]
        eu = en[:, i]
        eu = eu[np.isfinite(eu)]
        if eu.size == 0 or epi.size == 0:
            continue
        d = np.abs(epi[:, None] - eu[None, :]).min(axis=1)
        out[i] = float(np.median(d))
    return out


def build(ef, prim_dat, unfold_dats, titles, labels, out, png=None,
          e_min=-4.2, e_max=1.0, sigma=0.05, height=3.15,
          color_scale="linear", overlay_prim=False, color_by="weight",
          hl_cmap="ember", bg_color="#0b0b16", bg_blend=3,
          dim_blue=1.0, replica_value=0.11, bg_color_folded=BG_FOLDED,
          folded_vmax=1.0, replica_sigma=0.030, refine=24,
          absolute_window=False, lang="en"):
    S.apply_prb_style(lang=lang)
    # 默认窗口是**相对 E_F**(下面的 y 轴就是 E-E_F) ⇒ 传给绘图函数时必须加上
    # e_f(不加的话画的是绝对能量窗 [-4.2, +1.0] ⇒ y 轴错成 [-2.70, +2.50])。
    # ``absolute_window=True`` 时 e_min/e_max 已经是绝对能量(旧流水线
    # make_paper_figures.sh 传的就是绝对值), 不能再加 e_f。
    if absolute_window:
        lo_abs, hi_abs = e_min, e_max
    else:
        lo_abs, hi_abs = ef + e_min, ef + e_max
    dp, ep, wp = read_dat(prim_dat)
    # titles[0] 属于原胞面板, 后面的依次属于各超胞面板
    figs = [(t.strip(), read_dat(p.strip()))
            for t, p in zip(titles[1:], unfold_dats)]

    n = len(figs) + 1
    fig, axes = plt.subplots(1, n + 1, figsize=(S.FULL_WIDTH, height),
                             squeeze=False)
    axes = axes[0]

    # 色标: linear(默认)或 log(权重集中在上端时用, 否则复制带全压在底部看不见)
    if color_scale == "log":
        norm = matplotlib.colors.LogNorm(vmin=1e-3, vmax=1.0)
    elif color_scale == "symlog":
        # 权重高度集中在 1 附近(约 95% 的态 >0.99)时: 线性色标把复制带全
        # 压在底部, 纯对数又把背景(A<1e-3)变成白色。symlog 两头都不失真。
        norm = matplotlib.colors.SymLogNorm(linthresh=1e-2, linscale=0.5,
                                           vmin=0.0, vmax=1.0)
    else:
        norm = None

    lines_panel(axes[0], dp, ep, ef, lo_abs, hi_abs)
    axes[0].set_title(f"(a) {titles[0]}", fontsize=TITLE_FS)
    kpath_marks(axes[0], labels, dark=False)
    # 原胞是画线图 ⇒ 边框**四周都有**(house style 默认只留左/下)
    for side in ("top", "right"):
        axes[0].spines[side].set_visible(True)

    cmap = CMAP
    for i, (ax, (title, (d, e, w))) in enumerate(zip(axes[1:], figs)):
        # 网格本身是数据 ⇒ 存 PDF 时栅格化(否则一个 pcolormesh 就是几 MB),
        # 坐标轴/文字/色标仍然是矢量。
        wcol = None
        pnorm = norm
        if color_by in ("folded", "folded_ind"):
            # **折叠图像**: 主带(原胞的带, turbo 亮色) + 折叠副本(其它候选
            # 动量上的带)。
            #   folded      ⇒ 副本用 turbo 的**蓝色段**(固定颜色值)
            #   folded_ind  ⇒ 副本用**独立颜色**(单色 colormap)
            # 数据用 full 模式(每条超胞带只画一次, 权重 = 匹配通道上的):
            # w≈1 ⇒ 主带, w≈0 ⇒ 副本。副本的展宽更窄, 画在主带之上。
            folded_panel(ax, d, e, w, ef, lo_abs, hi_abs, sigma,
                         cmap=CMAP_FOLDED, rasterized=True,
                         replica_value=replica_value, bg=bg_color_folded,
                         vmax=folded_vmax, replica_sigma=replica_sigma,
                         refine=refine)
            # (d) 面板的重建误差在下面统一用 figs 里的 e 算 —— 匹配候选是
            # **全部**展开态(含副本), 与图注 "the unfolded state that
            # matches it best" 一致; 这里的 w 不参与该计算。
            figs[i] = (title, (d, e, w))
        else:
            if color_by == "offset":
                wcol = offset_colors(e, ep)
                finite = wcol[np.isfinite(wcol)]
                vmax = float(np.quantile(finite, 0.98)) if finite.size else 1.0
                pnorm = matplotlib.colors.Normalize(0.0, max(vmax, 1e-3))
                cmap = CMAP_OFFSET
            elif color_by == "highlight":
                # 颜色 = "这个展开态离最近原胞带有多远"(重合=亮, 副本=暗)。
                # 这样 (b)(c) 里**原胞的带与副本都能看见**, 且一眼分得开。
                wcol = highlight_colors(e, ep)
                pnorm = matplotlib.colors.Normalize(0.0, 1.0)
                cmap = CMAP_HL[hl_cmap]
            elif color_by == "turbo_bg":
                # turbo 全部色彩原样保留, 只把最低端(背景)换成 --bg-color;
                # 可再把中段的蓝压暗(--dim-blue), 让带芯成为视觉主体。
                cmap = turbo_with_bg(bg_color, bg_blend)
                if dim_blue < 1.0:
                    cmap = turbo_dim_blue(dim_blue)
            heatmap_panel(ax, d, e, w, ef, lo_abs, hi_abs, sigma, cmap=cmap,
                          rasterized=True, norm=pnorm, wcol=wcol)
            if overlay_prim:
                # 把**原胞**的带叠在展开图上: 读者看到每条原胞的带都被一条亮带
                # 覆盖 ⇒ "原胞的带被重建出来了"; 多出来的是同一组带的平移副本。
                keep = np.concatenate([[True], np.diff(dp) > 0])
                # folded 模式下图里已经有大量副本线 ⇒ 原胞带线改**细虚线**,
                # 只作位置参考, 不与副本抢视觉。
                if color_by in ("folded", "folded_ind"):
                    style = dict(color="w", linewidth=0.8, alpha=0.9, zorder=4)
                else:
                    style = dict(color="w", linewidth=0.9, alpha=0.95, zorder=5,
                                 solid_capstyle="round")
                for b in range(ep.shape[0]):
                    eb = ep[b, keep] - ef
                    m = np.isfinite(eb)
                    if m.sum() >= 2:
                        ax.plot(dp[keep][m], eb[m], **style)
        # 面板标题与 k 路径标记对**所有**展开面板生效 —— 2026-12-05 修复:
        # 旧代码 folded 分支里 continue 跳过了这两行, (b)(c) 因此既没有
        # 面板标题也没有 Γ/M/K 高对称点标记(只有 (a)(d) 有)。
        ax.set_title(f"({S.letter(i + 1)}) {title}", fontsize=TITLE_FS)
        kpath_marks(ax, labels, dark=True)

    for i, ax in enumerate(axes):
        ax.set_ylabel(r"$E-E_F$  (eV)")
        ax.tick_params(labelsize=S.FS_TICK)
        # k 路径的横坐标**只要高对称点标记**: 不要数字刻度, 也不要 "k-path" 轴标题
        ax.set_xticks([])

    # ---- 第 4 个面板: 重建误差(定量) ----
    ax = axes[3]
    for i, (title, (d, e, w)) in enumerate(figs):
        err = rebuild_error(e, ep)
        ax.plot(d, err * 1e3, color=CMAP_ERR[i % len(CMAP_ERR)], lw=1.2,
                label=f"({S.letter(i + 1)})")
    # (d) 用线性轴: 误差量级是 15-30 meV, log 轴会把逐点起伏(能级交叉处
    #   最近邻匹配跳变)放大成刺眼锯齿; 线性轴下它是一条围绕 ~20 meV 的带,
    #   正好读出"重建到几十 meV"。
    ax.set_ylim(0.0, 35.0)
    ax.set_xlabel(LBL["path_dist"][lang])
    ax.set_ylabel(LBL["err"][lang])
    ax.set_title(LBL["rebuild"][lang], fontsize=TITLE_FS)
    ax.tick_params(labelsize=S.FS_TICK)
    ax.legend(fontsize=S.FS_LEG, loc="upper right")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

    # 中文版的 (d) 面板 y 轴标签比英文版宽("误差（meV）"), 英文版就已经压到
    # (c) 面板的热图上 ⇒ 中文版把列间距拉开一点, 让它落在空白里。
    # right 从 0.995 收到 0.915: 空出的右侧放竖直色标(与面板同高), 不占画布底部。
    LEFT, RIGHT, TOP, BOTTOM = 0.065, 0.915, 0.90, 0.16
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM,
                        wspace=0.58)

    # ---- 竖直色标: (b)(c) 的颜色必须有标尺, 否则读者无从解读 ----
    # 放在 (d) 面板右侧, 上下与四个面板对齐。
    if color_by == "turbo_bg":
        cb_label = LBL["cb_weight"][lang]
        cb_cmap = turbo_with_bg(bg_color, bg_blend)
        if dim_blue < 1.0:
            cb_cmap = turbo_dim_blue(dim_blue)
        cb_norm = norm if norm is not None else matplotlib.colors.Normalize(0, 1)
        cb_invert = False
        cb_lo, cb_hi = None, None
    elif color_by in ("folded", "folded_ind"):
        cb_label = LBL["cb_main"][lang]
        cb_cmap = CMAP_FOLDED
        cb_norm = matplotlib.colors.Normalize(0, folded_vmax)
        cb_invert = False
        cb_lo, cb_hi = None, None
    elif color_by == "highlight":
        cb_label = LBL["cb_match"][lang]
        cb_cmap = CMAP_HL[hl_cmap]
        cb_norm = matplotlib.colors.Normalize(0.0, 1.0)
        # highlight 模式: 颜色值 1 = 偏差 0 = 与原胞带重合(亮, turbo 高端)
        #                颜色值 0 = 偏差大 = 副本(暗, turbo 低端)
        # turbo 左端是低端(暗) ⇒ invert=True 把标签对调成: 左=0, 右=max。
        cb_invert = True
        cb_lo, cb_hi = "0", "max"
    elif color_by == "offset":
        cb_label = LBL["cb_offset"][lang]
        cb_cmap = CMAP_OFFSET
        finite = []
        for _, (d, e, w) in figs:
            oc = offset_colors(e, ep)
            finite.append(oc[np.isfinite(oc)])
        finite = np.concatenate(finite) if finite else np.array([1.0])
        cb_norm = matplotlib.colors.Normalize(
            0.0, max(float(np.quantile(finite, 0.98)), 1e-3))
        # magma_r 左端 = 浅色 = 偏差**小** ⇒ 不 invert, 直接标 左=0 右=max
        cb_invert = False
        cb_lo, cb_hi = "0", "max"
    else:
        cb_label = LBL["cb_weight"][lang]
        cb_cmap = CMAP
        cb_norm = norm if norm is not None else matplotlib.colors.Normalize(0, 1)
        cb_invert = False
        cb_lo, cb_hi = None, None
    # 折叠图像用数值刻度(0 / 0.5vmax / vmax); 其余定性编码走两端文字。
    cb_ticks = cb_ticklabels = None
    if color_by in ("folded", "folded_ind"):
        vmax_cb = float(cb_norm.vmax)
        cb_ticks = [0.0, 0.5 * vmax_cb, vmax_cb]
        cb_ticklabels = [f"{t:g}" for t in cb_ticks]
    add_vbar(fig, [0.933, BOTTOM, 0.0115, TOP - BOTTOM], cb_label,
             norm=cb_norm, lang=lang, cmap=cb_cmap, invert=cb_invert,
             low_text=cb_lo, high_text=cb_hi,
             show_label=True, ticks=cb_ticks, tick_labels=cb_ticklabels)

    S.save(fig, out, png_preview=png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--prim-dat", required=True)
    ap.add_argument("--unfold", required=True, help="逗号分隔的 .dat")
    ap.add_argument("--titles", required=True, help="逗号分隔的三个面板标题")
    ap.add_argument("--labels", default="", help="名:距离,逗号分隔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--color-scale", choices=("linear", "log", "symlog"),
                    default="linear",
                    help="色标: linear(默认)或 log。平面波路线的权重"
                         "集中在 1 附近(约 95%% 的态 >0.99), 线性色标会把"
                         "复制带全压在底部 => 用 log")
    ap.add_argument("--absolute-window", action="store_true",
                    help="e-min/e-max 已是**绝对**能量(默认当作相对 E_F 的窗口)")
    ap.add_argument("--e-min", type=float, default=-4.2)
    ap.add_argument("--e-max", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--height", type=float, default=3.15)
    ap.add_argument("--overlay-prim", action="store_true",
                    help="在超胞面板上叠原胞的带(白线)")
    ap.add_argument("--color-by", choices=("weight", "offset", "highlight",
                                           "turbo_bg", "folded"),
                    default="weight",
                    help="颜色编码: weight(谱权重, 平面波路线下集中在 1 附近) "
                         "/ offset(到最近原胞带的能量偏差, 有层次) "
                         "/ highlight(重合=亮、副本=暗, 原胞带与副本都可见) "
                         "/ folded(按 vaspkit/MATLAB 画法铺折叠图像)")
    ap.add_argument("--replica-value", type=float, default=0.11,
                    help="折叠副本的显示值(0=不画副本); 越小越不显眼")
    ap.add_argument("--bg-color-folded", default=BG_FOLDED,
                    help="折叠图像面板的底色")
    ap.add_argument("--folded-vmax", type=float, default=1.0,
                    help="折叠图像色标上限")
    ap.add_argument("--replica-sigma", type=float, default=0.030,
                    help="折叠副本的高斯宽度(eV); 比主带窄 => 更细更柔")
    ap.add_argument("--refine", type=int, default=24,
                    help="k 方向加密倍数(消除点状锯齿)")
    ap.add_argument("--bg-color", default="#0b0b16",
                    help="turbo_bg 模式下的背景色(turbo 其余色彩不变)")
    ap.add_argument("--dim-blue", type=float, default=1.0,
                    help="压暗 turbo 中段蓝晕的系数(1=不压暗, 0.5=压一半)")
    ap.add_argument("--bg-blend", type=int, default=3,
                    help="底色过渡带的色阶数(必须小, 否则会吃掉蓝色晕)")
    ap.add_argument("--hl-cmap", choices=tuple(CMAP_HL), default="ember",
                    help="highlight 模式的色标(背景保持深紫, 副本取对比色)")
    ap.add_argument("--lang", choices=("en", "zh"), default="en",
                    help="图内固定文字的语言(面板标题由 --titles 传入)")
    args = ap.parse_args()

    labels = []
    for item in args.labels.split(","):
        if item.strip():
            name, pos = item.split(":")
            labels.append((name.strip(), float(pos)))

    build(args.ef, args.prim_dat, [p.strip() for p in args.unfold.split(",")],
          args.titles.split(","), labels, args.out,
          png=args.png or None, e_min=args.e_min, e_max=args.e_max,
          absolute_window=args.absolute_window,
          sigma=args.sigma, height=args.height,
          color_scale=args.color_scale, overlay_prim=args.overlay_prim,
          color_by=args.color_by, hl_cmap=args.hl_cmap,
          bg_color=args.bg_color, bg_blend=args.bg_blend,
          dim_blue=args.dim_blue, replica_value=args.replica_value,
          bg_color_folded=args.bg_color_folded,
          folded_vmax=args.folded_vmax, replica_sigma=args.replica_sigma,
          refine=args.refine, lang=args.lang)


if __name__ == "__main__":
    main()
