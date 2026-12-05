"""磁性展开 vs 原胞直算: **点对点**谱函数比较(自旋分辨)。

展开的 A_s(k, E) 应当与原胞直算的 A_s(k, E) 逐点相同:
原胞直算的每个态权重为 1, 展开把同一个态的权重分给候选动量, 在它自己的
候选上应当合计为 1。

逐自旋、逐网格点比较 A(k, E_F) 与整条 A(k, E) 曲线。

用法:
    python scripts/analysis/compare_spin_direct.py \
        --unf F:/tmp/mag_ni/fs_sc/A(k,E).npz \
        --ref F:/tmp/mag_ni/prim_ref.npz
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return float("nan")
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unf", required=True, help="展开写的 A(k,E).npz")
    ap.add_argument("--ref", required=True, help="原胞直算参考 npz")
    args = ap.parse_args()

    u = np.load(args.unf, allow_pickle=True)
    r = np.load(args.ref, allow_pickle=True)
    eg = np.asarray(u["e_grid"], dtype=float)
    ef = float(u["ef"])
    i_ef = int(np.argmin(np.abs(eg - ef)))

    au = np.asarray(u["A"], dtype=float)
    ar = np.asarray(r["A"], dtype=float)
    print("=== 磁性展开 vs 原胞直算(点对点) ===")
    print("网格点 %d, 能量格点 %d, E_F = %.6f eV" % (au.shape[0], au.shape[1], ef))

    # k 坐标必须一致
    ku = np.asarray(u["k_frac"], dtype=float)
    kr = np.asarray(r["k_frac"], dtype=float)
    if ku.shape != kr.shape:
        raise SystemExit("两边的 k 网格形状不同: %s vs %s" % (ku.shape, kr.shape))
    dmax = np.abs(np.mod(ku - kr + 0.5, 1.0) - 0.5).max()
    print("k 网格最大偏差: %.2e  %s" % (dmax, "OK" if dmax < 1e-8 else "!! 不一致"))

    # 1) 总谱
    x, y = au[:, i_ef], ar[:, i_ef]
    rel = np.abs(x - y) / np.maximum(np.abs(y), 1e-12)
    print("\n[总谱 A(k,E_F)]")
    print("  Pearson r = %.6f | 相对 L2 = %.4f | 中位相对差 = %.3e | "
          "最大相对差 = %.3e"
          % (corr(x, y), float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)),
             float(np.median(rel)), float(rel.max())))

    # 2) 逐自旋
    for s, key in ((0, "A_spin0"), (1, "A_spin1")):
        if key not in u.files or key not in r.files:
            continue
        xs = np.asarray(u[key], dtype=float)[:, i_ef]
        ys = np.asarray(r[key], dtype=float)[:, i_ef]
        rels = np.abs(xs - ys) / np.maximum(np.abs(ys), 1e-12)
        print("\n[自旋 %d  A_s(k,E_F)]" % s)
        print("  Pearson r = %.6f | 相对 L2 = %.4f | 中位相对差 = %.3e | "
              "最大相对差 = %.3e"
              % (corr(xs, ys),
                 float(np.linalg.norm(xs - ys) / max(np.linalg.norm(ys), 1e-30)),
                 float(np.median(rels)), float(rels.max())))
        print("  E_F 处总权重: 展开 %.3f | 直算 %.3f"
              % (float(xs.sum()), float(ys.sum())))


if __name__ == "__main__":
    main()
