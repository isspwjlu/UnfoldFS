"""论文图: 体相 1T-TaS2 **CDW 态**的反折叠谱(有隙)。

CDW 态把原胞的平移对称性破坏掉, 于是:
  * 它**不是**原胞的整数倍超胞(只是相容), 所以没有"原胞直算"可以对照;
  * 反折叠的原子对应不再精确(原子被挪开了)。

**只画一幅**: ``full`` 模式(``--full`` 给的 .dat)。超胞的每条带只出现一次,
颜色 = 该态在**路径点匹配候选**上的谱权重（对唯一归属的态它等于单候选
主导度；对共享态它小于主导度——正文引用的 0.41 是 max 主导度）。
CDW 态不是原胞平移的本征态, 权重摊在 13 个候选之间, 于是亮暗差别把
"涂抹"直接显示出来。

``--assign`` 参数只为与旧命令行兼容而保留, 本图不再画 assign 面板:
13 个副本是简并的, "每条态只归到一个原胞动量"的画法会碎成片段。

用法:
  python paper_fig_cdw.py --ef 5.389338 \
      --assign cdw39_unfolded_assign.dat --full cdw39_unfolded.dat \
      --labels "$\Gamma$:0,M:1.080,K:1.703,..." --out fig7_cdw39.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prb_style as S
from plot_band import read_dat, heatmap_panel

CMAP = "turbo"

# 本图只有一幅面板, 图内的文字**全是公式与单位**(E−E_F、w、高对称点标记),
# 没有可以翻译的英文句子 ⇒ --lang 只切字体栈(为将来加中文标注留口)。
# 高对称点(Γ/M/K/A/L/H)是符号, 不译。


def kpath_marks(ax, labels):
    """k 路径竖线 + 高对称点标签(标签在坐标区外, 一律黑色)。"""
    x0, x1 = ax.get_xlim()
    span = x1 - x0
    for name, d in labels:
        ax.axvline(d, color="w", linewidth=0.6, alpha=0.5, zorder=2)
        if d - x0 < 0.03 * span:
            ha = "left"
        elif x1 - d < 0.03 * span:
            ha = "right"
        else:
            ha = "center"
        # 高对称点标记**贴着下边框**(不要再留一大截空白)
        ax.text(d, -0.022, name, transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=S.FS_TICK, color="k")


def build(ef, assign_dat, full_dat, labels, out, png=None, e_min=-1.0,
          e_max=1.0, sigma=0.05, height=2.4, width=None, lang="en"):
    S.apply_prb_style(lang=lang)
    df, efull, wf = read_dat(full_dat)
    width = width or S.FULL_WIDTH

    fig = plt.figure(figsize=(width, height))
    # 只画一幅 ⇒ gridspec 必须是**一行**: 之前分了 2 行却只用第 0 行,
    # 空白的那一行白吃掉一半画布(导出的 PDF 只有内容那一半高)。
    gs = fig.add_gridspec(1, 1)

    # CDW 态的 13 个副本是**简并**的, 所以"每条态只归到一个原胞动量"的画法
    # (assign) 会碎成片段, 没有意义 ⇒ 只画 full 模式(每个态在所有候选动量上
    # 的权重)。只画一幅: 能量窗取能隙附近, 既有隙又有上下文的带。
    rows = [(df, efull, wf, None)]

    for row, (d, e, w, title) in enumerate(rows):
        ax = fig.add_subplot(gs[row, 0])
        # heatmap_panel 的 lo/hi 是**绝对能量**(画的是 E-E_F) ⇒ 相对窗口加回 E_F
        # ⚠ 颜色必须用**绝对**权重: heatmap_panel 缺省会按"画窗内接触带的
        # 最大权重"归一(实测 CDW 数据窗内 wmax=0.9085 ⇒ 色标 1 对应真实
        # w≈0.91, 正文引用的主导度 0.41 在图上读出 0.45)。平面波权重本身
        # 就在 0..1(完备性 Σ=1) ⇒ 直接传 wcol 绕开归一, 色标 0..1 是真的。
        im = heatmap_panel(ax, d, e, w, ef, ef + e_min, ef + e_max, sigma,
                           cmap=CMAP, rasterized=True,
                           wcol=np.clip(np.asarray(w, dtype=float), 0.0, 1.0))
        if title:
            ax.set_title(title, fontsize=S.FS_TITLE)
        ax.set_ylabel(r"$E-E_F$  (eV)")
        ax.tick_params(labelsize=S.FS_TICK)
        # k 路径的横坐标**只要高对称点标记**: 不要数字刻度, 也不要 "k-path" 轴标题
        ax.set_xticks([])
        kpath_marks(ax, labels)

    # 色标: 图注把颜色说成"谱权重", 读者没有色标就解不出这个量 ⇒ 必须给。
    cax = fig.add_axes([0.955, 0.20, 0.011, 0.55])
    grad = np.linspace(0.0, 1.0, 256).reshape(-1, 1)
    cax.imshow(grad, aspect="auto", cmap=CMAP, origin="lower",
               extent=(0.0, 1.0, 0.0, 1.0), interpolation="nearest")
    cax.set_xticks([])
    cax.set_yticks([0.0, 1.0])
    cax.set_yticklabels(["0", "1"])
    # 刻度标签放色条**右侧**(画布右缘有空白): 放在左侧会压住面板最右列的数据
    # (与 paper_fig_fs_field.py 同一个坑)。
    cax.yaxis.set_ticks_position("right")
    cax.tick_params(labelsize=7, length=2, pad=2)
    for sp in cax.spines.values():
        sp.set_visible(False)
    # "$w$" 写在色条**上方**(set_title): set_ylabel + rotation=270 会被 matplotlib
    # 锚在色条垂直中点、再被 labelpad 推进面板里 —— 渲染出来就是压数据的"幽灵 M"。
    cax.set_title(r"$w$", fontsize=8, pad=3)

    fig.subplots_adjust(left=0.105, right=0.940, top=0.96, bottom=0.075)
    S.save(fig, out, png_preview=png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ef", type=float, required=True, help="费米能级(绝对能量, eV)")
    ap.add_argument("--assign", required=True, help="assign 模式的 .dat")
    ap.add_argument("--full", required=True, help="full 模式的 .dat")
    ap.add_argument("--zoom", type=float, default=0.8,
                    help="(b) 面板在 E_F 附近的放大窗半宽 (eV)")
    ap.add_argument("--labels", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--e-min", type=float, default=-3.0, help="相对 E_F 的下限")
    ap.add_argument("--e-max", type=float, default=1.5, help="相对 E_F 的上限")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--height", type=float, default=2.4)
    ap.add_argument("--width", type=float, default=0.0,
                    help="画布宽度 (in); 0 = 全栏 7.0 in, 3.4 = 单栏")
    ap.add_argument("--lang", choices=("en", "zh"), default="en",
                    help="图内文字的语言(本图目前只有公式, 只有字体栈会变)")
    args = ap.parse_args()

    labels = []
    for item in args.labels.split(","):
        if item.strip():
            name, pos = item.split(":")
            labels.append((name.strip(), float(pos)))

    build(args.ef, args.assign, args.full, labels, args.out,
          png=args.png or None, e_min=args.e_min, e_max=args.e_max,
          sigma=args.sigma, height=args.height,
          width=(args.width or None), lang=args.lang)


if __name__ == "__main__":
    main()
