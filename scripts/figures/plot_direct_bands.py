"""画**超胞直算**的能带(不反折叠)—— 用来核对计算与画图本身对不对。

读 EIGENVAL(自旋分辨的能带), 把每个 k 映回**参考胞**的分数坐标, 沿 KPATH.in
的高对称点折线算出 k 路径距离 ⇒ 横轴与展开能带图完全一致 ⇒ 两张图可直接对照:
反折叠只是把同一组带重新归属到原胞的 k 上, 色散形状不变。

**基约定(实测自 band_I4pri 算例, 别改)**:
* TRANSMAT.in 的 M 满足 ``A_super = M · A_prim``(行向量约定) ⇒ 超胞的分数坐标
  映回参考胞是 ``k_ref = k_super · M⁻ᵀ``;
* **KPATH.in 的高对称点已经在参考胞基下**(不是超胞基!)—— 实测: 参考胞的
  X=(0, ½, 0) 经 M 映到超胞基是 (½, −1, ½), 正是 EIGENVAL 里 k 路径的
  步长方向 (1, −2, 1)。⚠ 若把 KPATH.in 当成超胞基, 刻度会全部挤到左边;
* EIGENVAL 的 k 列表 = **MP 网格 + 能带路径**混在一起(本例 30 + 181)⇒
  画图前必须把网格点剔掉, 否则前 30 个点会把整条路径拉歪;
* ⚠ **VASP 把 k 存成 mod 1 的代表元**(本例 X 存成 (−½, 0, −½) 而不是
  (½, −1, ½))。而 ``M⁻¹`` 里有 1/2、1/4 ⇒ **mod 1 之后的信息不可恢复**
  (k_s 加一个整矢量 ⇒ k_ref 平移半个格矢, 不是同一个点)。所以必须
  **先把路径按"离上一点最近的代表元"解卷绕**, 再做基变换。

以上全部由 ``unfoldfs.band.fit_path_rows`` 处理(CLI 的 band 阶段用同一套)。

用法:
    python plot_direct_bands.py --eigenval EIGENVAL --kpath KPATH.in \\
        --transmat TRANSMAT.in --prim PRIMCELL.vasp --ef 7.9249 \\
        --out direct_bands.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from unfoldfs.band import fit_path_rows, polyline_corners, read_kpath  # noqa: E402
from unfoldfs.vaspio import read_eigenval  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

UP_COLOR = "#1f3fbf"
DOWN_COLOR = "#1e7a1e"


def read_transmat(path):
    """TRANSMAT.in -> 整数矩阵 M(A_super = M · A_prim, 行向量约定)。"""
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            q = line.split()
            if len(q) >= 3 and all(x.lstrip("-").isdigit() for x in q[:3]):
                rows.append([int(x) for x in q[:3]])
    if not rows:
        raise SystemExit("TRANSMAT 里没读到整数矩阵")
    return np.asarray(rows, dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigenval", required=True)
    ap.add_argument("--kpath", required=True)
    ap.add_argument("--transmat", required=True)
    ap.add_argument("--prim", required=True, help="参考胞 POSCAR")
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e-min", type=float, default=-1.0)
    ap.add_argument("--e-max", type=float, default=3.0)
    args = ap.parse_args()

    from unfoldfs.geometry import read_poscar, reciprocal
    prim = read_poscar(args.prim)
    b_prim = np.asarray(reciprocal(prim.lattice))
    m = read_transmat(args.transmat)

    path = read_kpath(args.kpath)
    corners = polyline_corners(path)
    band = read_eigenval(args.eigenval)
    en = np.asarray(band.energies)
    nspin = int(getattr(band, "nspin", 1) or 1)
    n_per_spin = en.shape[1] // nspin if nspin > 1 else en.shape[1]

    # 只保留能带路径那一段(剔掉混在 EIGENVAL 里的 MP 网格点), 并把每个 k
    # 还原成参考胞分数坐标 + 沿路径的距离。
    rows, _k_prim, dist, corner_rows = fit_path_rows(
        np.asarray(band.kpoints, dtype=float), m, corners, b_prim)
    en = en[rows]

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    colors = [UP_COLOR, DOWN_COLOR] if nspin == 2 else [DOWN_COLOR]
    for s in range(nspin):
        sl = slice(s * n_per_spin, (s + 1) * n_per_spin) if nspin > 1 else slice(None)
        for ib in range(en.shape[1])[sl]:
            e = en[:, ib]
            ok = np.isfinite(e)
            if not ok.any():
                continue
            ax.plot(dist[ok], e[ok] - args.ef, color=colors[s], lw=0.8)
    ax.axhline(0.0, color="0.45", lw=1.0, ls="--")
    ax.set_xlabel("Wave vector")
    ax.set_ylabel("Energy (eV)")
    ax.set_ylim(args.e_min, args.e_max)
    ax.set_xlim(dist[0], dist[-1])

    # 高对称点刻度: 角点在折线上的累积长度(与 vaspkit 的 KLABELS 同口径)
    labels = []
    for i, seg in enumerate(path.segments):
        if i == 0:
            labels.append((seg.start_label, float(dist[0])))
        end_label = seg.end_label
        start_label = path.segments[i + 1].start_label if i + 1 < len(path.segments) \
            else None
        name = end_label if (start_label is None or end_label == start_label) \
            else "%s|%s" % (end_label, start_label)
        labels.append((name, float(dist[corner_rows[i + 1]])))
    ax.set_xticks([d for _, d in labels])
    ax.set_xticklabels([n if n != "GAMMA" else r"$\Gamma$" for n, _ in labels])
    ax.set_title("direct supercell bands (no unfolding)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print("wrote", args.out, "| 路径上的 k 点", len(rows), "(总 k 点",
          len(band.kpoints), ")| 自旋", nspin, "| 每自旋带数", n_per_spin)
    print("高对称点距离:", [round(d, 4) for _, d in labels])


if __name__ == "__main__":
    main()
