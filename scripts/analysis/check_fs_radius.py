"""核对**提取出来的**费米面半径 vs **能带**给出的真值。

背景: 三维体系的费米面小到只有几个网格点时, 脊顶场 + 模糊核会把它抹成一个
大圈 ⇒ 画出来"看着不像", 但数字上看不出来。本脚本用两条独立口径量同一个量:

* **真值**: 直接读原胞直算的 EIGENVAL(自旋分辨的带能量), 取该通道的
  "到 E_F 的最近距离" ``min_b |E_b(k) − E_F|``(在 FS 上恰好为 0);
* **提取值**: 从 A(k,E) 的脊顶场 E*(k) 取 ``|E*(k) − E_F|``(与出图同一套管线)。

两个场在 FS 上都是 0 ⇒ 沿 Γ 出发的射线找它们第一次"触零"的位置 ⇒ FS 半径。
两个数应当在网格分辨率之内一致; 差得远 ⇒ 网格太粗或提取有问题。

⚠ 用**距离**而不是带符号的过零点: 带符号的量在"最近带换人"处会跳变 ⇒
过零检测会给出假信号。

用法:
    python check_fs_radius.py --eigenval prim/EIGENVAL --npz fs/A(k,E).npz \\
        --ef 9.302671 [--spin 1] [--ndirs 16]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from unfoldfs.vaspio import read_eigenval  # noqa: E402


def _ray_dirs(n_dirs: int) -> np.ndarray:
    """从 Γ 出发的面内方向(分数坐标 (x, y) 平面内的单位矢量)"""
    ang = np.linspace(0.0, 2.0 * np.pi, n_dirs, endpoint=False)
    return np.column_stack([np.cos(ang), np.sin(ang)])


def _fs_radius(dist_fn, n_dirs: int, n_steps: int = 400, tol: float = 0.06):
    """沿射线找"到 E_F 的距离"触零的位置 ⇒ 每个方向的 FS 半径(分数坐标长度)"""
    out = []
    for d in _ray_dirs(n_dirs):
        ts = np.linspace(0.0, 0.75, n_steps)
        dist = np.array([dist_fn(t * d[0], t * d[1]) for t in ts], dtype=float)
        hit = np.nonzero(np.isfinite(dist) & (dist < tol))[0]
        if hit.size == 0:
            continue
        c = int(hit[0])
        if c == 0:
            out.append(ts[0])
            continue
        d0, d1 = dist[c - 1], dist[c]
        if not np.isfinite(d0) or d1 <= 0:
            out.append(ts[c])
            continue
        out.append(ts[c - 1] + (ts[c] - ts[c - 1]) * (d0 - tol) / (d0 - d1))
    return np.asarray(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigenval", required=True)
    ap.add_argument("--npz", required=True, help="A(k,E).npz")
    ap.add_argument("--ef", type=float, required=True)
    ap.add_argument("--spin", type=int, default=None,
                    help="0/1 = 自旋通道; 不给 = 总谱")
    ap.add_argument("--ndirs", type=int, default=16)
    ap.add_argument("--kz", type=float, default=0.0)
    args = ap.parse_args()

    # ---------------- 真值: 从 EIGENVAL 的带能量 ----------------
    band = read_eigenval(args.eigenval)
    kf = np.asarray(band.kpoints)
    en = np.asarray(band.energies)
    lab = np.asarray(band.band_spin)
    z0 = args.kz

    def dist_at(x, y):
        """(x, y) 处该自旋通道到 E_F 的最近距离(eV)"""
        target = np.array([x, y, z0]) % 1.0
        d = np.abs(((kf - target + 0.5) % 1.0) - 0.5).sum(axis=1)
        i = int(np.argmin(d))
        e = en[i]
        if args.spin is not None:
            e = e[lab[i] == args.spin]
        return float(np.min(np.abs(e - args.ef))) if e.size else np.nan

    # ---------------- 提取值: 从脊顶场 ----------------
    from unfoldfs.fs import crest_field
    d = np.load(args.npz, allow_pickle=True)
    kfrac = np.asarray(d["k_frac"])
    n1 = len(np.unique(np.round(kfrac[:, 0], 12)))
    n2 = len(np.unique(np.round(kfrac[:, 1], 12)))
    n3 = len(np.unique(np.round(kfrac[:, 2], 12)))
    n_e = np.asarray(d["e_grid"]).shape[0]
    key = "A" if args.spin is None else "A_spin%d" % args.spin
    a = np.asarray(d[key]).reshape(n1, n2, n3, n_e)
    k3 = int(np.argmin(np.abs(np.unique(np.round(kfrac[:, 2], 12)) - z0)))
    crest = crest_field(a[:, :, k3, :], np.asarray(d["e_grid"]),
                        float(d["ef"]), float(d["sigma"]))

    def crest_dist_at(x, y):
        u = (x % 1.0) * n1
        v = (y % 1.0) * n2
        i = int(np.clip(round(u), 0, n1 - 1))
        j = int(np.clip(round(v), 0, n2 - 1))
        c = crest[i, j]
        return float(abs(c - args.ef)) if np.isfinite(c) else np.nan

    r_true = _fs_radius(dist_at, args.ndirs)
    r_crest = _fs_radius(crest_dist_at, args.ndirs)
    print("=== 费米面半径: 能带真值 vs 脊顶场提取(分数坐标长度) ===")
    print("  网格 %d×%d×%d, 通道 %s, kz = %.3f"
          % (n1, n2, n3, "总谱" if args.spin is None else "spin%d" % args.spin,
             z0))
    if r_true.size:
        print("  能带真值  : n=%2d  中位 %.4f  范围 [%.4f, %.4f]"
              % (r_true.size, np.median(r_true), r_true.min(), r_true.max()))
    if r_crest.size:
        print("  脊顶提取  : n=%2d  中位 %.4f  范围 [%.4f, %.4f]"
              % (r_crest.size, np.median(r_crest), r_crest.min(), r_crest.max()))
    if r_true.size and r_crest.size:
        rel = abs(np.median(r_crest) - np.median(r_true)) / max(
            np.median(r_true), 1e-9)
        print("  中位相对差 : %.1f%%" % (100 * rel))
        print("  ⇒ %s" % ("一致(网格够细)" if rel < 0.2 else
                          "**不一致** —— 网格太粗或提取有问题"))


if __name__ == "__main__":
    main()
