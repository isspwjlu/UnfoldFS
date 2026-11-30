"""论文图: 平面波反折叠的费米面 —— **背景场 + 亮线**版式(fact_sheet §6)。

版式(2026-11-25 用户定稿, 取代旧的"按谱权重着色"版式):
  * 背景 = **网格采样**的 A(k, E_F)(渲染前在分数坐标上做**周期三次插值**
    细化, 2026-11-29; 粗网格直接 pcolormesh 是块状像素), turbo 色标,
    **全部面板共享绝对色标 0..1**
    (连续脊顶的高度 = 权重; 格点落在脊顶之间时被高斯压低 ⇒ 0.5% 的
    direct/unfolded 权重差别在背景颜色上**看不出来**, 由正文数字给出);
  * 亮青色线 = 费米面(谱脊的脊顶, 不是等值线);
  * 每个面板都叠**直接计算的费米面**作参考: **粗淡蓝实线**(直算)在下,
    **细亮青虚线**(展开)在上 —— 虚线的缺口露出下面的参考线 ⇒ 两条线都在,
    且"它们逐点重合"(实测分离 0~0.0017 2π/Å)一眼可见。

两行: 上排 1T-TaS2, 下排 1H-NbSe2; 每行三个面板(直算 / 3×1×1 / √3×√3)。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prb_style as S
import plot_fs as P
import fs_field as F

from unfoldfs.geometry import read_poscar, reciprocal

CMAP = "turbo"

# 三个列的标题(en = 原样, zh = 中文)。体系名不进图内(图注负责把
# (a)-(c)/(d)-(f) 映射到体系), 以免与背景场的亮区撞字。
LBL = {
    "ttl_prim": {"en": "primitive cell (direct)",
                 "zh": "原胞（直接计算）"},
    "ttl_sc":   {"en": r"$3\times1\times1$",
                 "zh": r"$3\times1\times1$ 超胞"},
    "ttl_sqrt": {"en": r"$\sqrt{3}\times\sqrt{3}$",
                 "zh": r"$\sqrt{3}\times\sqrt{3}$ 超胞"},
}


class _A:
    no_sym = False
    blur = 1.0
    sigma_cells = 1.5
    mask = 0.25
    wmin = 0.02
    method = "peak"
    kz = None


def fs_of(npz, b, b2d, ops):
    segs, wts, _ = P.panel_data(npz, b, b2d, b[0][:2], b[1][:2], ops, _A())
    return np.array(segs), np.asarray(wts)


def panel_geom(primfile):
    prim = read_poscar(primfile)
    b = np.asarray(reciprocal(prim.lattice))
    b2d = b[:2, :2]
    hexv = P.bz_hexagon(b)
    ops, _ = P.get_ops(prim)
    hx0, hx1 = hexv[:, 0].min(), hexv[:, 0].max()
    hy0, hy1 = hexv[:, 1].min(), hexv[:, 1].max()
    mx, my = 0.06 * (hx1 - hx0), 0.06 * (hy1 - hy0)
    lims = ((hx0 - mx, hx1 + mx), (hy0 - my, hy1 + my))
    return b, b2d, hexv, ops, lims


def build(rows, out, png=None, height=5.4, lang="en"):
    """rows: [(体系名, POSCAR, [直算 npz, 3x1x1 npz, sqrt3 npz]), ...]"""
    S.apply_prb_style(lang=lang)
    # 共享**绝对**色标 0..1: 连续脊顶的高度就是权重; 但背景是网格采样的
    # A(k,E_F), 格点落在脊顶之间时被高斯压低(直算的脊也常只有 0.5~0.8)。
    # ⇒ 这层背景用于显示脊的位置, 0.5% 的权重差别由正文数字给出。
    norm = Normalize(0.0, 1.0)

    fig = plt.figure(figsize=(S.FULL_WIDTH, height))
    gs = fig.add_gridspec(len(rows), 3, wspace=0.26, hspace=0.34,
                          left=0.055, right=0.895, top=0.90, bottom=0.10)
    for r, (tag, primfile, files) in enumerate(rows):
        b, b2d, hexv, ops, lims = panel_geom(primfile)
        # 原胞直算的费米面 = 每个面板的参考线(粗淡蓝实线)
        prim_segs, _, _ = P.panel_data(files[0], b, b2d, b[0][:2],
                                       b[1][:2], ops, _A())
        prim_segs = np.array(prim_segs)
        for c, npz in enumerate(files):
            # 背景也按完整原胞点群(1e-4, 12 个操作)平均: npz 里的 A 若用
            # 默认 symprec=1e-5 生成(1H-NbSe2 只认出 4 个操作), 背景会呈
            # 二重, 与 12 个操作处理过的费米面线不同口径。
            # pad=0: 背景场取原生网格即可 —— 细化由 sample_field_cart 在
            # 笛卡尔规则网格上做(周期三次插值), 不再需要分数坐标的周期延拓。
            f, fx, fy, _ = F.ef_field(npz, pad=0, ops=ops)
            segs, wts = fs_of(npz, b, b2d, ops)
            ax = fig.add_subplot(gs[r, c])
            # 直算面板也画参考线(它自己) ⇒ 三个面板编码一致,
            # 读者才能在每个面板里都看出\"展开的线压在参考线上"
            # 直算面板(c=0): 参考线就是它自己 ⇒ 费米面画**实线**(它是答案);
            # 展开面板(c>0): 费米面画**虚线**, 缺口露出下面的粗淡蓝参考线
            # ⇒ "展开的费米面压在直算的费米面上、逐点重合"一眼可见。
            # 背景渲染: 原生网格的 pcolormesh 会显示成块状像素(96×96 ⇒
            # 每格 ~6 px); 先在分数坐标上做**周期三次插值**细化到笛卡尔
            # 规则网格(sample_field_cart, 插值过点不改脊位), 再 imshow。
            F.draw_field_panel(ax, f, fx, fy, b2d, segs, hexv, lims, norm,
                               cmap=CMAP, lw=1.6 if c == 0 else 1.2,
                               ref_segs=prim_segs, ref_lw=4.0,
                               fs_dashed=(c > 0),
                               cart=F.sample_field_cart(f, b2d, lims))
            ttl = {0: LBL["ttl_prim"][lang],
                   1: LBL["ttl_sc"][lang],
                   2: LBL["ttl_sqrt"][lang]}[c]
            ax.set_title(f"({S.letter(r * 3 + c)}) {ttl}", fontsize=S.FS_TITLE)
            ax.set_xlabel(r"$k_1$  (2$\pi$/Å)")
            if c == 0:
                ax.set_ylabel(r"$k_2$  (2$\pi$/Å)")
            ax.tick_params(labelsize=S.FS_TICK)
            print(f"  ({S.letter(r * 3 + c)}): {len(segs)} 段, 权重中位 "
                  f"{np.median(wts) if wts.size else 0:.4f}")

    # 共享竖直色标(自绘: fig.colorbar 在 bbox_inches="tight" 下会压扁色条)
    F.field_colorbar(fig, [0.925, 0.20, 0.011, 0.55], vmax=1.0)

    S.save(fig, out, png_preview=png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tas2-prim", required=True)
    ap.add_argument("--tas2-npz", required=True,
                    help="逗号分隔: 直算, 3x1x1, sqrt3")
    ap.add_argument("--nbse2-prim", required=True)
    ap.add_argument("--nbse2-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--height", type=float, default=5.4)
    ap.add_argument("--lang", choices=("en", "zh"), default="en",
                    help="图内固定文字的语言")
    args = ap.parse_args()
    build([(r"1T-TaS$_2$", args.tas2_prim,
            [x.strip() for x in args.tas2_npz.split(",")]),
           (r"1H-NbSe$_2$", args.nbse2_prim,
            [x.strip() for x in args.nbse2_npz.split(",")])],
          args.out, png=args.png or None, height=args.height,
          lang=args.lang)


if __name__ == "__main__":
    main()
