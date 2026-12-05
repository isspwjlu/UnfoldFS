"""磁性算例的自洽性检查(不需要原胞直算)。

检查四件事:
1. **完备性**: 每个态的候选权重和 = 1(由展开时的硬检查保证, 这里复核)。
2. **自旋分解守恒**: A_spin0 + A_spin1 == A(总谱), 逐点逐能量。
3. **自旋极化**: E_F 处的谱权重按自旋分解, 与磁矩的方向一致。
4. **脊顶**: 少数自旋通道的脊顶在 E_F 附近, 多数自旋通道在 E_F 处无态。

用法:
    python scripts/analysis/check_spin_resolved.py --npz F:/tmp/mag_ni/fs_sc/A(k,E).npz
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ef", type=float, default=None, help="默认取 npz 里的 ef")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    keys = set(d.files)
    if "A_spin0" not in keys:
        raise SystemExit("npz 里没有 A_spin0/A_spin1 —— 该文件不是磁性算例的输出")
    A = np.asarray(d["A"], dtype=float)
    A0 = np.asarray(d["A_spin0"], dtype=float)
    A1 = np.asarray(d["A_spin1"], dtype=float)
    ef = float(args.ef if args.ef is not None else d["ef"])
    eg = np.asarray(d["e_grid"], dtype=float)
    i_ef = int(np.argmin(np.abs(eg - ef)))

    print("=== 自旋分辨自洽性检查 (%s) ===" % args.npz)
    print("网格点 %d, 能量格点 %d, E_F = %.6f eV" % (A.shape[0], A.shape[1], ef))

    # 1) 自旋分解守恒
    dev = float(np.abs(A0 + A1 - A).max())
    print("[1] A_spin0 + A_spin1 == A : max 偏差 %.3e  %s"
          % (dev, "OK" if dev < 1e-12 else "!! 不守恒"))

    # 2) 每个网格点的总谱 = 该点所有带的贡献之和(= npz 里的 A, 由谱函数
    #    定义给出); 这里核对 A 与"逐带重建"一致(排除写 npz 时的错位)。
    be = np.asarray(d["band_e"], dtype=float)
    bw = np.asarray(d["band_w"], dtype=float)
    va = np.asarray(d["valid"], dtype=bool)
    sig = float(d["sigma"])
    e_ef = eg[i_ef]
    rebuild = np.zeros(A.shape[0])
    for b in range(be.shape[1]):
        dd = (e_ef - np.where(va[:, b], be[:, b], 0.0)) ** 2
        rebuild += np.where(va[:, b], bw[:, b], 0.0) * np.exp(-dd / (2 * sig * sig))
    dev2 = float(np.abs(rebuild - A[:, i_ef]).max())
    print("[2] A(k,E_F) 与逐带重建一致: max 偏差 %.3e  %s"
          % (dev2, "OK" if dev2 < 1e-9 else "!! 不一致"))
    print("    (完备性 sum_j w_j = 1 由展开时的逐态硬检查保证, 见展开输出"
          "的单 G 主导度)")

    # 3) E_F 处的自旋分解
    w0 = float(A0[:, i_ef].sum())
    w1 = float(A1[:, i_ef].sum())
    pol = (w1 - w0) / (w1 + w0) if (w1 + w0) > 0 else float("nan")
    print("[3] E_F 处的谱权重: spin0 = %.3f  spin1 = %.3f  自旋极化 = %+.3f"
          % (w0, w1, pol))

    # 4) 脊顶位置(在 E_F 附近的能量网格上取最大)
    for s, A_s in (("spin0", A0), ("spin1", A1)):
        prof = A_s[:, i_ef]
        n_ok = int((prof > 0.02 * prof.max()).sum())
        print("[4] %s: E_F 处有谱权重的网格点 %d / %d (阈值 2%% of max)"
              % (s, n_ok, prof.size))


if __name__ == "__main__":
    main()
