"""把旧版 `unfoldfs unfold` 生成的 A(k,E).npz 按**完整点群**重新对称化。

**背景**: 2026-11 之前的 npz 由 `--symprec 1e-5`(当时的默认)生成。真空层 slab
的坐标噪声在这个容差下会让 spglib 把点群判小(实测 1H-NbSe2 单层: 1e-5 只认出
4 个操作, 1e-4 认出全部 12 个)⇒ npz 里存的 `A` 只按那 4 个操作做了轨道平均,
背景谱在费米面图上呈二重。出图脚本(`paper_fig_fs_field.py`)当时用"出图时再按
1e-4 点群补平均"绕过; 本脚本把修复落到**数据本身**, 这样任何直接消费 npz /
FS.cube 的下游拿到的都是完整点群对称的场。

**做法与"用 --symprec 1e-4 重跑 unfold"的等价性**: 对称化只作用于 `A`;
npz 里的逐带数据 `band_e`/`band_w`/`valid` 是 unfold 的直接输出, 未被对称化,
所以"从逐带数据重建 A → 按完整点群轨道平均"与重跑 unfold 的 A 输出在数学上
等价(同一份逐带数据、同一个平均操作)。WAVECAR 不需要。

原文件先备份为 ``<name>.npz.presym``; 写回时更新 provenance:
``resymmetrized=True``、``resymmetrize_symprec=<symprec>``、
``original_symprec=<原值或 'unknown'>``。

用法:
    python resymmetrize_npz.py <A(k,E).npz> <PRIMCELL.vasp> [--symprec 1e-4]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from unfoldfs.expand import point_group_orbits
from unfoldfs.fs import dispersion
from unfoldfs.geometry import (primitive_symmetry_ops, read_poscar,
                               reciprocal)


def grid_frac_from_npz(d) -> np.ndarray:
    """npz 逐点的分数坐标 (n,3)(与 ``write_spectral_npz`` 的点序一致)。"""
    kf = np.asarray(d["k_frac"], dtype=float)
    return np.mod(kf, 1.0)


def _axis_n(vals: np.ndarray) -> int:
    """均匀分数网格一轴的点数(由相邻唯一值的中位间距反推)。

    直接数唯一值会被浮点噪声骗(实测 96 值数出 640 个); 先按 1e-6 聚类,
    再用中位间距 1/n 反推 n。
    """
    v = np.sort(np.mod(np.asarray(vals, dtype=float), 1.0))
    v[np.abs(v - 0.0) < 1e-6] = 0.0           # wrap 处 0.99999… 归并到 0
    v = np.unique(v)
    d = np.diff(v)
    d = d[d > 1e-9]
    if d.size == 0:
        return 1
    return int(round(1.0 / float(np.median(d))))


def resymmetrize(path: str, prim_path: str, symprec: float) -> None:
    d = dict(np.load(path, allow_pickle=True))
    a = np.asarray(d["A"], dtype=float)          # (n_points, n_E)
    n_points, n_e = a.shape
    # npz 不存 n1/n2 —— 从 k_frac 每轴的均匀间距反推(2D kz=0 网格)
    kf = np.mod(np.asarray(d["k_frac"], dtype=float), 1.0)
    n1, n2 = _axis_n(kf[:, 0]), _axis_n(kf[:, 1])
    n3 = _axis_n(kf[:, 2]) if kf.shape[1] > 2 else 1
    if n1 * n2 * n3 != n_points:
        raise ValueError(
            f"n1*n2*n3 = {n1}*{n2}*{n3} != A 的点数 {n_points}")
    frac = (np.rint(kf[:, :2] * np.array([n1, n2])).astype(int)
            % np.array([n1, n2])) / np.array([n1, n2])
    if n3 > 1:
        frac3 = (np.rint(kf[:, 2] * n3).astype(int) % n3) / n3
    else:
        frac3 = np.zeros(n_points)
    grid = np.column_stack([frac[:, 0], frac[:, 1], frac3])

    prim = read_poscar(prim_path)
    ops = primitive_symmetry_ops(prim, symprec)
    b_prim = np.asarray(reciprocal(prim.lattice), dtype=float)
    # 磁性体系: 总谱用**余群**(m' = ±m), 自旋分辨的谱用**保持磁化方向**
    # 的子群(m' = +m) —— 全点群会把自旋↑映到自旋↓。
    nspin = 1
    for key in d:
        if key == "nspin":
            nspin = int(np.asarray(d[key]).reshape(-1)[0])
    co_ops = strict_ops = None
    if nspin > 1:
        from unfoldfs.geometry import ops_preserving_magnetization
        co_ops = ops_preserving_magnetization(ops, b_prim, (0.0, 0.0, 1.0),
                                               allow_sign_flip=True)
        strict_ops = ops_preserving_magnetization(ops, b_prim, (0.0, 0.0, 1.0))
        print(f"  磁性体系(nspin={nspin}): 总谱用余群 {len(co_ops.rotations)} 个"
              f"操作, 自旋分辨的谱用保持磁化方向的 {len(strict_ops.rotations)} 个")
    orbits = point_group_orbits(grid, co_ops if co_ops is not None else ops)
    spin_orbits = (point_group_orbits(grid, strict_ops)
                   if strict_ops is not None else None)
    n_op = int(np.asarray(ops.rotations).shape[0])
    print(f"{os.path.basename(path)}: {n_op} 个操作(symprec={symprec:g}), "
          f"{len(orbits)} 条轨道 / {n_points} 个点")

    # 对称化前的 12 操作 δ(R)(在**存储的 A** 上; 未对称化逐带重建场的 δ 不受
    # 本脚本影响 —— 那是协变性诊断的对象, 必须保持原样)
    fx = np.arange(n1) / n1
    fy = np.arange(n2) / n2
    a_ef_old = a[:, int(np.argmin(np.abs(np.asarray(d["e_grid"], float)
                                         - float(d["ef"]))))]
    if n3 > 1:
        # 3D 网格: 切片上的 δ(R) 没有意义 ⇒ 在整个网格上量
        from unfoldfs.cli import dispersion_3d
        d_old, _ = dispersion_3d(kf, a_ef_old, co_ops if co_ops is not None
                                 else ops)
    else:
        d_old, _ = dispersion(a_ef_old.reshape(n1, n2), ops, None,
                               fx=fx, fy=fy)

    # 轨道平均(NaN 安全): 逐轨道、逐能量列求和再广播回成员
    def _average(field, orbits_):
        finite = np.isfinite(field)
        label = np.empty(n_points, dtype=int)
        for oi, members in enumerate(orbits_):
            label[members] = oi
        sums = np.zeros((len(orbits_), field.shape[1]))
        cnt = np.zeros((len(orbits_), field.shape[1]))
        np.add.at(sums, label, np.where(finite, field, 0.0))
        np.add.at(cnt, label, finite)
        res = (sums / np.maximum(cnt, 1))[label]
        res[~finite] = np.nan
        return res

    out = _average(a, orbits)
    spin_out = {}
    if spin_orbits is not None:
        for key in list(d.keys()):
            if key.startswith("A_spin"):
                spin_out[key] = _average(np.asarray(d[key], dtype=float),
                                         spin_orbits)
    # 整条轨道全 NaN 的成员保持 NaN(与 symmetrize_field 同口径): cnt==0 的
    # 轨道给 0 —— A 本身没有 NaN 时这一支不触发。

    a_ef_new = out[:, int(np.argmin(np.abs(np.asarray(d["e_grid"], float)
                                           - float(d["ef"]))))]
    if n3 > 1:
        from unfoldfs.cli import dispersion_3d
        d_new, _ = dispersion_3d(kf, a_ef_new, co_ops if co_ops is not None
                                 else ops)
    else:
        d_new, _ = dispersion(a_ef_new.reshape(n1, n2), ops, None,
                              fx=fx, fy=fy)
    print(f"  存储 A 在 {len(orbits) and len(co_ops.rotations) if co_ops is not None else n_op} 个操作下的 δ(R): {d_old:.4e} -> {d_new:.4e}")
    if d_new > 1e-9:
        print("  ⚠ 对称化后 δ(R) 未到机器零 —— 操作没有把网格映到自身, "
              "检查网格类型(Gamma/MP)与 ops", file=sys.stderr)

    # 备份 + 写回
    bak = path + ".presym"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  备份: {bak}")
    d["A"] = out.astype(a.dtype)
    for key, val in spin_out.items():
        d[key] = val.astype(np.asarray(d[key], dtype=float).dtype)
    d["resymmetrized"] = np.array(True)
    d["resymmetrize_symprec"] = np.float64(symprec)
    orig = d.get("symprec", None)
    d["original_symprec"] = (np.float64(orig) if orig is not None
                             else np.array("unknown"))
    np.savez_compressed(path, **d)
    print(f"  已写回: {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", help="A(k,E).npz 路径")
    p.add_argument("prim", help="原胞 POSCAR/PRIMCELL.vasp")
    p.add_argument("--symprec", type=float, default=1e-4,
                   help="重对称化用的容差(默认 1e-4; 1H-NbSe2 单层在 1e-5 下"
                        "只认出 4/12 个操作)")
    a = p.parse_args()
    resymmetrize(a.npz, a.prim, a.symprec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
