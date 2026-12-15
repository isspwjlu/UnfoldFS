"""命令行接口: ``unfoldfs gen`` / ``unfoldfs unfold`` / ``unfoldfs band`` / ``unfoldfs info``。

四个子命令把整条流水线接起来:

    gen     对称原胞网格 -> KPOINTS + grid_map.npz + INCAR.suggested
    unfold  读 VASP 输出 -> 反折叠 -> 对称扩展 -> 写费米面文件
    band    沿 k 路径做展开能带 -> 写 vaspkit 的 ENERGY/MOMENTUM/WEIGHT/KLABELS
    info    查看网格与对称信息

约定(与 geometry.py / grid.py 一致):
  * k 用笛卡尔坐标, 单位 2π/Å; E 用 eV;
  * E_F 的选取按 ``--ef auto|vbm|doscar|<数值>`` 的语义(见 fsout);
  * ``--resolution`` 的单位是 2π/Å, 按 |b_i| 定义(见 contract-v2 §5)。

KPOINTS 的首行: VASP 按首行的**第一个字符**选择解析分支 —— 'G'/'K' 会走
"自动生成网格"分支(此时显式 k 点列表被忽略, VASP 自己生成 k 点, 个数与
顺序都变), 'S'/'C'/'R' 分别是不可约点/笛卡尔/倒格矢分支。故首行写成
**纯注释**('u' 开头, 不落在任何分支上), 并把 G/M 标签挪进注释里 ——
零成本, 但保证 VASP 走"显式 k 点列表"分支。该首行格式由
``grid.write_kpoints(..., explicit=True)`` 给出(唯一的事实来源)。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
import shutil
import sys
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .band import (assemble_band, assemble_band_spin, dedup_k_points,
                   fit_path_rows,
                   path_distances, path_labels, path_to_super_k, plot_band,
                   polyline_corners, read_klabels, read_kpath,
                   weight_scale_is_skewed,
                   symmetrize_band_weights,
                   write_band_dat, write_grd, write_klabels,
                   write_kpoints_explicit)
from .expand import (build_spectral_function, expand_to_full_grid,
                     symmetrize_spectral_function)
from .fs import (crest_curves, crest_field, dispersion, fermi_velocity,
                 load_spectral_npz,
                 spectral_at_ef_from_bands, spectral_curves,
                 symmetrize_field, velocity_to_si, verify_fermi_surface)
from .fsout import (band_edges, has_fermi_crossing, make_e_grid,
                    select_fermi_energy, write_bxsf,
                    write_cube, write_fermisurfer_bands,
                    write_spectral_npz)
from .geometry import (SymmetryOps, common_symmetry_ops_detailed,
                       ops_preserving_magnetization, ops_preserving_plane,
                       primitive_symmetry_ops, read_poscar, read_transmat,
                       reciprocal, reciprocal_inplane, resolve_transform)
from .grid import (GridSpec, build_grid_map, choose_grid_points,
                   filter_ops_by_grid_detailed, load_grid_map,
                   primitive_grid_points, save_grid_map, write_kpoints)
from .unfold import unfold_supercell_plane_waves
from .vaspio import BandData, read_doscar_fermi, read_eigenval
from .wfc import read_wavecar_header

__all__ = ["main", "cmd_gen", "cmd_unfold", "cmd_band", "cmd_info"]

# 谱函数 npz 的能量窗: 以 E_F 为中心 ±_NPZ_HALF_WIDTH eV, 含 E_F 本身
_NPZ_HALF_WIDTH = 0.5
_NPZ_N_POINTS = 401

# 带隙判据(E_F 语义里的"金属 vs 半导体"), 与 fsout 的默认值一致
_GAP_TOL = 0.05

# E_F 落在带隙里时的**判定阈值**: E_F 离最近的一个态(任意 k, 任意带)超过
# _EMPTY_FS_SIGMA 个 sigma 时, 谱函数在 E_F 处已经衰减到
# exp(-d²/2σ²) <= exp(-_EMPTY_FS_SIGMA²/2) ≈ 13% 的峰值 -> 费米面是空的。
_EMPTY_FS_SIGMA = 2.0

# gen 的默认分辨率(2π/Å); 显式给了 --grid 时不用它
_DEFAULT_RESOLUTION = 0.02

# 常见元素的价电子数(PAW_PBE 势的典型 ZVAL)—— 只用于**估计** NBANDS。
# 势函数未指定时无法知道真实 ZVAL, 故这里给一个表 + 未知元素的保守缺省值,
# 并允许 --nbands 覆盖。
_VALENCE_ELECTRONS = {
    "H": 1, "He": 2, "Li": 3, "Be": 2, "B": 3, "C": 4, "N": 5, "O": 6,
    "F": 7, "Ne": 8, "Na": 7, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6,
    "Cl": 7, "Ar": 8, "K": 9, "Ca": 10, "Ti": 12, "V": 13, "Cr": 14,
    "Mn": 15, "Fe": 16, "Co": 17, "Ni": 18, "Cu": 11, "Zn": 12, "Ga": 13,
    "Ge": 14, "As": 15, "Se": 6, "Br": 7, "Kr": 8, "Rb": 9, "Sr": 10,
    "Y": 11, "Zr": 12, "Nb": 13, "Mo": 14, "Tc": 13, "Ru": 14, "Rh": 15,
    "Pd": 16, "Ag": 11, "Cd": 12, "In": 13, "Sn": 14, "Sb": 15, "Te": 6,
    "I": 7, "Xe": 8, "Cs": 9, "Ba": 10, "La": 12, "W": 14, "Re": 14,
    "Os": 14, "Ir": 15, "Pt": 18, "Au": 11, "Hg": 12, "Tl": 13, "Pb": 14,
    "Bi": 15,
}
_DEFAULT_VALENCE = 8

# gen 顺手复制到输出目录的结构文件(unfold 默认从 --dir 里找它们)
_STRUCTURE_FILES = ("POSCAR", "PRIMCELL.vasp", "TRANSMAT.in")


# ------------------------------------------------------------------ 小工具

def _valence_estimate(species: Sequence[str]) -> tuple:
    """按价电子数估计原胞所需的带数 -> (nelect, n_bands_prim, 未知元素列表)。"""
    unknown = []
    nelect = 0
    for sp in species:
        z = _VALENCE_ELECTRONS.get(sp)
        if z is None:
            unknown.append(sp)
            z = _DEFAULT_VALENCE
        nelect += z
    n_bands_prim = int(np.ceil(nelect / 2.0))
    return nelect, n_bands_prim, sorted(set(unknown))


def _nbands_with_margin(n_occ_est: int) -> int:
    """建议的 NBANDS = 估计占据带数 + 空带余量。

    余量取 ``max(10, ceil(0.1 * n_occ))``: 少一条带就会把占据态截断(费米面
    静默缺态), 而 NBANDS 恰好等于占据带数时一点余量都不留。
    """
    n_occ = max(int(n_occ_est), 1)
    return n_occ + max(10, int(np.ceil(0.1 * n_occ)))


def _naive_supercell_count(p: Sequence[int],
                            m_eff: np.ndarray) -> tuple:
    """朴素超胞网格的点数 ∏(P_i / M_ii)(算不出来时返回 (None, 原因))。

    这是"不利用对称性时, 超胞 BZ 里 P_i/M_i 个点"的那一套 —— KPOINTS 里
    写的其实就是它(权重把对称等价点合并进同一个 k)。

    返回 (点数 | None, 说明文字): 三种"算不出来"的原因分开给, 否则用户
    只会看到一句笼统的"变换矩阵不是对角的"。
    """
    m = np.asarray(m_eff, dtype=float)
    if not np.allclose(m, np.diag(np.diag(m))):
        return None, ("变换矩阵不是对角的(有非零的非对角元) —— "
                      "∏(P_i/M_i) 这个公式只适用于对角 M")
    diag = np.diag(m)
    if np.any(np.abs(diag - np.rint(diag)) > 1e-8):
        return None, "变换矩阵的对角元不是整数 —— ∏(P_i/M_i) 无意义"
    diag = np.rint(diag).astype(int)
    if np.any(diag <= 0):
        return None, "变换矩阵含非正的对角元 —— 不是合法的超胞放大"
    bad = [i for i in range(3) if int(p[i]) % int(diag[i]) != 0]
    if bad:
        axes = ", ".join(f"P_{i+1}={p[i]} (M_{i+1}={diag[i]})" for i in bad)
        return None, (f"网格点数不是超胞对应维度的整数倍({axes}) —— "
                      "∏(P_i/M_i) 不是整数")
    return int(np.prod([int(p[i]) // int(diag[i]) for i in range(3)])), ""


def _is_numeric_ef(mode) -> bool:
    """--ef 给的是不是一个具体数值(用户明给了 E_F)。"""
    if isinstance(mode, (int, float, np.floating, np.integer)):
        return True
    try:
        float(mode)
    except (TypeError, ValueError):
        return False
    return True


def _nearest_state_distance(band, e_f: float) -> float:
    """E_F 到最近的一个态(任意 k, 任意带)的距离(eV)。"""
    e = np.asarray(band.energies, dtype=float)
    if e.size == 0:
        return float("inf")
    return float(np.min(np.abs(e - float(e_f))))


@dataclass(frozen=True)
class _IncarContext:
    """INCAR 建议文本需要的"体系与计算规模"信息(gen 与 band 共用)。

    抽出来是为了让**能带路径**那条流水线复用同一套 INCAR 生成逻辑
    (ISYM=0 / LWAVE=.TRUE. / ISMEAR=1 / SIGMA=0.2 / NBANDS 余量 …) ——
    复制一份的话, 两边的硬要求迟早会走偏。
    """
    n_k: int          # 实际计算的 k 点数
    det: int          # 超胞放大倍数 det(M)
    desc: str         # 一句话说明(网格规格 / 能带路径)
    n_occ_est: int    # 估计的占据带数


def _incar_suggested(ctx: _IncarContext, n_bands: int, encut: float, kpar: int,
                     unknown_species: Sequence[str]) -> str:
    """给出建议的 INCAR 文本。

    其中 ``ISYM = 0`` 与 ``LWAVE = .TRUE.`` 是**硬要求**:
      * ISYM=0: 否则 VASP 把显式 k 点表按对称性归约到不可约部分, k 点的个数
        与顺序都会变, 反折叠的映射随之失效;
      * LWAVE=.TRUE.: 平面波路线要读 WAVECAR 的平面波系数, VASP 默认不写出它。
    """
    head = [
        "# unfoldfs 建议的 INCAR",
        f"# {ctx.desc}, 实际计算 {ctx.n_k} 个超胞 k 点",
        f"# 超胞变换: det(M) = {ctx.det}",
        "#",
        "# ISYM = 0 必须保留: 否则 VASP 会把显式 k 点表按对称性归约, "
        "k 点的个数与顺序都会变,",
        "#   反折叠的 (k 点 -> 候选 G) 映射随之失效。",
        "# LWAVE = .TRUE. 必须保留: 展开要读 WAVECAR 的平面波系数, "
        "VASP 默认不写出 WAVECAR。",
        "# ISMEAR = 1 + SIGMA = 0.2 是 VASP 默认值: 每个 k 点只需几次 DAV "
        "迭代(实测单核机器上: 9 原子超胞 ~6 s/k 点, 27 原子超胞 ~2 min/k 点)。",
        "#   展宽只影响带边占据数(带隙体系的带边占据数必然是 0.98 这类小数), "
        "并不能让费米能更准。",
        "#   **不要**改成四面体法(ISMEAR <= -4): 四面体法要求 VASP 从 KPOINTS "
        "的**首行**自己解析 MP 网格",
        "#   (首行须为 'M P G X Y Z SHIFT'), 与本工具的**显式 k 点列表**互斥; "
        "本工具的 KPOINTS 首行是纯注释",
        "#   => VASP 报 'Error reading KPOINTS file, at line: N+1'。"
        "四面体法只与 KSPACING(VASP 自建网格)兼容。",
        "#   想用更小的展宽就改成 ISMEAR = 0 + 更小的 SIGMA(仍是展宽法, "
        "不改 k 点语义)。",
        f"# NBANDS = {n_bands} = 估计占据带数 {ctx.n_occ_est} + 空带余量 "
        f"{n_bands - ctx.n_occ_est}(至少 10 条)。",
        "#   NBANDS 由价电子数**估计**得出(表内 ZVAL, Mo=14/S=6 等), "
        "**请按实际 POTCAR 的 ZVAL 核对**,",
        "#   或直接用 unfoldfs gen --nbands <N> 覆盖。",
    ]
    if unknown_species:
        head.append(f"# NBANDS 用价电子数**估计**得出(元素 "
                    f"{', '.join(unknown_species)} 不在价电子数表里, "
                    "按缺省值计); 请按实际势函数核对。")
    body = [
        "ISTART = 0",
        "ICHARG = 2",
        "ISYM = 0",
        "ISMEAR = 1",
        "SIGMA = 0.2",
        "EDIFF = 1E-6",
        "LWAVE = .TRUE.",
        "LCHARG = .FALSE.",
        "IBRION = -1",
        "NSW = 0",
        "PREC = Normal",
        f"ENCUT = {encut:g}",
        f"KPAR = {kpar:d}",
        f"NBANDS = {n_bands:d}",
    ]
    return "\n".join(head + body) + "\n"


# ------------------------------------------------------------------ gen

def _resolve_grid_spec(prim, tr, resolution: Optional[float],
                       explicit: Optional[Sequence[int]],
                       grid_type: str) -> GridSpec:
    """网格规格: 显式 --grid 优先, 否则按 --resolution 推。

    ``--grid`` 与 ``--resolution`` 互斥(同时给会让人猜到底是哪个生效)。
    """
    if explicit is not None:
        if resolution is not None:
            raise ValueError(
                "--grid 与 --resolution 互斥: 只能给其中一个 "
                "(--grid 显式指定网格, --resolution 按分辨率推)。")
        p = tuple(int(x) for x in explicit)
        if any(x < 1 for x in p):
            raise ValueError(
                f"--grid 的每一维都必须是 >= 1 的整数, 给出 {p}")
        return GridSpec(p, grid_type, (0.0, 0.0, 0.0))
    res = _DEFAULT_RESOLUTION if resolution is None else float(resolution)
    return choose_grid_points(prim.lattice, tr.m_eff, res, grid_type)


def cmd_gen(args: argparse.Namespace) -> int:
    allow_mismatch = bool(getattr(args, "allow_lattice_mismatch", False))
    """对称约化网格 -> KPOINTS / grid_map.npz / INCAR.suggested。"""
    prim = read_poscar(args.primcell)
    sc = read_poscar(args.supercell)
    tr = resolve_transform(sc, prim, read_transmat(args.transmat),
                          allow_mismatch=allow_mismatch)
    b_prim = reciprocal(prim.lattice)
    b_super = reciprocal(sc.lattice)

    spec = _resolve_grid_spec(prim, tr, args.resolution, args.grid,
                               args.grid_type)
    grid = primitive_grid_points(spec)
    # 公共对称集 + 被剔除的操作与原因(spec §7: info 里要列出剔除项)
    all_ops, dropped = common_symmetry_ops_detailed(
        prim, tr.m_eff, _symprec(args))
    ops, dropped_grid = filter_ops_by_grid_detailed(all_ops, grid)
    gm = build_grid_map(spec, grid, ops, tr, b_prim, b_super,
                        dropped=tuple(dropped) + tuple(dropped_grid))

    # 自洽性: 满网格点数必须等于 n_k · det(M)(expand 的硬性前提)
    det = int(round(tr.det))
    if gm.spec.n_points != gm.n_k * det:
        raise ValueError(
            f"网格 {gm.spec.p} 与超胞变换不自洽: 满网格点数 "
            f"{gm.spec.n_points} != n_k·det(M) = {gm.n_k}×{det}。"
            "请换一个 --grid(每个维度都应是超胞对应维度的整数倍)。")

    os.makedirs(args.outdir, exist_ok=True)
    kpoints_path = os.path.join(args.outdir, "KPOINTS")
    gridmap_path = os.path.join(args.outdir, "grid_map.npz")
    incar_path = os.path.join(args.outdir, "INCAR.suggested")
    write_kpoints(kpoints_path, gm, explicit=True)
    save_grid_map(gridmap_path, gm)

    nelect, n_bands_prim, unknown = _valence_estimate(prim.species)
    n_occ_est = det * max(n_bands_prim, 1)
    if args.nbands is not None:
        n_bands = int(args.nbands)
    else:
        n_bands = _nbands_with_margin(n_occ_est)
    with open(incar_path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(_incar_suggested(
            _IncarContext(n_k=gm.n_k, det=gm.transform.det,
                          desc=f"网格: {spec.p[0]} x {spec.p[1]} x {spec.p[2]} "
                               f"({spec.grid_type})",
                          n_occ_est=n_occ_est),
            n_bands, args.encut, args.kpar, unknown))

    # 结构文件顺手复制过去: unfold 默认从 --dir 里找它们
    sources = {"POSCAR": args.supercell, "PRIMCELL.vasp": args.primcell,
               "TRANSMAT.in": args.transmat}
    copied = []
    for name in _STRUCTURE_FILES:
        src = sources[name]
        dst = os.path.join(args.outdir, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
            copied.append(dst)

    print(f"网格规格      : {spec.p[0]} x {spec.p[1]} x {spec.p[2]} "
          f"({spec.grid_type}), 满网格 {spec.n_points} 点")
    print(f"对称不可约点  : {gm.n_ir}")
    print(f"实际计算 k 点 : {gm.n_k} (超胞分数坐标), 权重和 = "
          f"{int(gm.k_weight.sum())} == 满网格点数")
    print(f"超胞变换      : det(M) = {tr.det}")
    print(f"估计电子数    : {nelect} (价电子数估计), 估计占据带数 = {n_occ_est}, "
          f"NBANDS = {n_bands}")
    print(f"已写出        : {kpoints_path}")
    print(f"已写出        : {gridmap_path}")
    print(f"已写出        : {incar_path}")
    for path in copied:
        print(f"已复制        : {path}")
    return 0


# ------------------------------------------------------------------ unfold

def _check_ef_in_gap(band, vbm: float, cbm: float, e_f: float,
                     sigma: float, numeric_mode: bool):
    """E_F 是否落在带隙里(落在带隙里 ⇒ 该能量上**没有任何态**)。

    返回 (status, message):
      "ok"     —— E_F 不在带隙里(或带隙为 0), 无需提示;
      "near"   —— E_F 在带隙里但离最近的态很近(谱函数在 E_F 处仍有峰),
                  画的是价带顶附近的等值面;
      "warn"   —— E_F 在带隙里且谱函数在 E_F 处已可忽略 —— 但用户明给了
                  这个 E_F(数值模式), 只提示不阻断; 或带边不可用(VBM/CBM
                  非有限)时提示"无法检查";
      "refuse" —— 同上, 但 E_F 是 CLI 自己(或 VASP)选的 => 拒绝执行。

    "离最近的态"的判据: 谱函数 A(k,E) 是高斯, 相对权重 ≈ exp(-d²/2σ²);
    d > 2σ 时只剩 13%, 画出来的"费米面"基本是空的。
    """
    if not (np.isfinite(vbm) and np.isfinite(cbm)):
        # ⚠ 不能返回 "ok"(那会把"没有带边"冒充成"已检查且通过"):
        #   带边来自 EIGENVAL 的占据数; 缺失时(例如无占据数列的磁性
        #   EIGENVAL)根本无法判断 E_F 是否落在带隙里。
        return "warn", (
            "带边不可用(VBM/CBM 未定义) —— 无法检查 E_F 是否落在带隙里"
            "(EIGENVAL 缺少占据数/带边信息?); 请核对 E_F 的选取口径。")
    gap = cbm - vbm
    if gap <= _GAP_TOL or not (vbm < e_f < cbm):
        return "ok", ""
    d = _nearest_state_distance(band, e_f)
    near = d <= _EMPTY_FS_SIGMA * sigma
    if near:
        return "near", (
            f"E_F = {e_f:.6f} eV 落在带隙内 (VBM={vbm:.6f}, CBM={cbm:.6f}, "
            f"gap={gap:.6f} eV), 但离最近的态只有 {d:.6f} eV "
            f"(<= {_EMPTY_FS_SIGMA:g}×sigma) —— 画的是价带顶附近的等值面。")
    msg = (
        f"选出的 E_F = {e_f:.6f} eV 落在带隙内 (VBM={vbm:.6f}, "
        f"CBM={cbm:.6f}, gap={gap:.6f} eV), 离最近的态 {d:.6f} eV "
        f"(> {_EMPTY_FS_SIGMA:g}×sigma) —— 该能量上没有任何态, "
        f"产出的费米面是空的。")
    if numeric_mode:
        return "warn", msg
    return "refuse", msg


def _read_eigenval_needed(run_dir: str, mode) -> BandData:
    """按需读 EIGENVAL, 并给出**可操作**的报错。

    * E_F 的**选取**只有 ``auto``/``vbm`` 需要 EIGENVAL 的**占据数**
      (VBM/CBM + 金属判据); 数值/``doscar`` 模式不需要它;
    * 但**反折叠本身**需要 EIGENVAL 的**带能量** —— WAVECAR 的头里虽有
      特征值, 展开的能量轴统一以 EIGENVAL 为准。

    ⇒ EIGENVAL 缺失时必须说清"缺的是哪一部分", 而不是甩一个裸的
    ``[Errno 2] No such file or directory: ...EIGENVAL``。
    """
    path = os.path.join(run_dir, "EIGENVAL")
    if os.path.exists(path):
        return read_eigenval(path)
    if str(mode).strip().lower() in ("auto", "vbm"):
        raise ValueError(
            f"--ef {mode} 需要 EIGENVAL 的占据数(求 VBM/CBM 与判金属), "
            f"但 {path} 不存在。")
    raise ValueError(
        f"反折叠需要 EIGENVAL 的**带能量**, "
        f"但 {path} 不存在。\n"
        f"      注意: E_F 的选取本身不需要 EIGENVAL(--ef {mode} 已经给了明确的 "
        f"E_F), 但带能量只有 EIGENVAL 里有。")


def _check_grid_map_consistency(gm, tr, prim, sc) -> None:
    """grid_map.npz 必须与当前的 POSCAR/PRIMCELL.vasp/TRANSMAT.in **自洽**。

    不自洽时(用户把别的目录的 grid_map 混进来、或拷错了 POSCAR)在展开的
    **最贵的一步之后**才会炸成一个看不懂的 IndexError
    (``coeffs[:, cp.ion, :]`` 的离子下标越界)。⇒ 在最贵的一步**之前**挡住,
    并说清是哪一项对不上。
    """
    gm_m = np.asarray(gm.transform.m_eff)
    tr_m = np.asarray(tr.m_eff)
    if not np.array_equal(gm_m, tr_m):
        raise ValueError(
            "grid_map 与 POSCAR/TRANSMAT 不自洽: 变换矩阵不同 —— "
            f"grid_map 记的是 {gm_m.tolist()}, 而当前结构给出 {tr_m.tolist()}。"
            "请确认 --dir 里的 grid_map.npz 与 POSCAR/PRIMCELL.vasp/"
            "TRANSMAT.in 出自同一次 `unfoldfs gen`。")
    for name, stored, now in (("b_prim", gm.b_prim, reciprocal(prim.lattice)),
                              ("b_super", gm.b_super, reciprocal(sc.lattice))):
        if not np.allclose(np.asarray(stored, dtype=float),
                           np.asarray(now, dtype=float), atol=1e-6):
            raise ValueError(
                f"grid_map 与 POSCAR/PRIMCELL.vasp 不自洽: {name} 不同 —— "
                f"grid_map 记的是 {np.asarray(stored).tolist()}, "
                f"而当前结构给出 {np.asarray(now).tolist()}。"
                "请确认 --dir 里的 grid_map.npz 与结构文件出自同一次 "
                "`unfoldfs gen`。")


def _min_dominance(args) -> float:
    """单 G 主导度下限: 命令行给了就用给的, 否则用模块默认值。"""
    from .unfold import MIN_DOMINANCE
    v = getattr(args, "min_dominance", None)
    return MIN_DOMINANCE if v is None else float(v)


def _print_convention_line(unfolded, det: int) -> None:
    """打印权重定义那一行。

    平面波路线**没有相位约定**(权重是模方, 与态的整体相位无关)⇒ 打印一行
    说清权重定义与单 G 主导度。
    """
    print("权重定义      : 平面波严格谱权重 Σ_g |C(g + k' - K)|² "
          "(Popescu--Zunger 附录 Eq. A8; 完备性 Σ_k' w = 1) —— "
          "**无相位约定**(权重是模方, 与态的整体相位无关); "
          f"单 G 主导度 {unfolded.dominance:.4f}")


def _write_spectral_npz(path: str, expanded, b_prim: np.ndarray, e_f: float, *,
                        vbm: float, cbm: float, e_grid: np.ndarray, sigma: float,
                        symmetrize=None, ops=None, provenance=None,
                        spin_expanded=None, spin_ops=None) -> None:
    """写 ``A(k,E).npz``; 给定 ``symmetrize`` 时把文件里的 A 换成**对称化后**的。

    ``fsout.write_spectral_npz`` 自己从 ``expanded`` 重算 A(k,E) —— 而对称化是
    **投影**(不可逆: 逐带数据在对称相关点上根本不是同一组带, 见
    docs/algorithms.md §15.7)⇒ 无法由对称化后的 band_e/band_w 重算 ⇒ 这里在
    写完之后把 A 换掉, 其余键原样保留。

    ⇒ npz 里的 ``A`` 是**对称化后**的谱函数, 而 ``band_e``/``band_w`` 是
    **原始**展开数据(见 docs/formats.md)。

    ``ops``: 对称化用的对称操作(缺省 = 原胞完整点群, 见
    ``expand.symmetrize_spectral_function``)。

    ``spin_expanded``: {自旋号: ExpandedData} —— 磁性体系的自旋分辨谱函数
    (每个自旋**单独**合并得到)。

    ``spin_ops``: 自旋分辨谱用的对称操作(缺省 = 不对称化)。磁性体系必须给
    **保持磁化方向**的子群: 全点群里有把磁化方向翻转的操作, 它们把自旋↑的
    态映到自旋↓ ⇒ 平均等于把两个自旋混在一起(实测: 脊顶场碎裂, 提不出
    费米面)。
    """
    spin_spectra = {}
    if spin_expanded:
        for s, exp_s in spin_expanded.items():
            a_s = build_spectral_function(exp_s, e_grid, sigma)
            # ⚠ 自旋分辨的谱函数只能用**保持磁化方向**的子群对称化
            if spin_ops is not None and symmetrize is not None:
                a_s = symmetrize_spectral_function(a_s, symmetrize,
                                                    ops=spin_ops)
            spin_spectra[int(s)] = a_s
    write_spectral_npz(path, expanded, b_prim, e_f, vbm=vbm, cbm=cbm,
                       e_grid=e_grid, sigma=sigma,
                       provenance=provenance,
                       spectral_by_spin=spin_spectra or None)
    if symmetrize is None:
        return
    a = symmetrize_spectral_function(
        build_spectral_function(expanded, e_grid, sigma), symmetrize, ops=ops)
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["A"] = a
    np.savez_compressed(path, **arrays)


def _mag_dir(arg) -> tuple:
    """磁化方向(笛卡尔单位矢量)。

    ``arg`` = ``"x"`` / ``"y"`` / ``"z"`` 或 "ax,ay,az"(逗号分隔); 缺省 = z。
    ⚠ ISPIN=2 的**共线**磁化(VASP 的 LNONCOLLINEAR=F)沿 z ✓; 面内磁体
    必须显式给方向 —— fcc 里 z 与 x 的子群只重叠 1/4 ⇒ 给错方向会把自旋
    混在一起而不报错。
    """
    if not arg:
        return (0.0, 0.0, 1.0)
    txt = str(arg).strip().lower()
    named = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0),
             "z": (0.0, 0.0, 1.0)}
    if txt in named:
        return named[txt]
    parts = [float(x) for x in txt.replace(";", ",").split(",")]
    if len(parts) != 3:
        raise ValueError("磁化方向应为 x/y/z 或三个分量, 得到 %r" % (arg,))
    norm = float(np.linalg.norm(parts))
    if norm < 1e-12:
        raise ValueError("磁化方向不能为零向量")
    return tuple(x / norm for x in parts)


def _magnetic_strategy(args) -> str:
    """``--magnetic-symmetrization`` 的取值: ``coset``(默认) | ``full``。"""
    return getattr(args, "magnetic_symmetrization", "coset")


def _warn_magnetic_full(n_ops=None) -> None:
    """``--magnetic-symmetrization full`` 的明确警告。"""
    ops_txt = "" if n_ops is None else f"({n_ops} 个操作)"
    print("警告          : --magnetic-symmetrization full 用**原胞完整点群**"
          f"{ops_txt}对称化磁性总谱 —— 把磁矩映到别处的操作也参与平均, 会"
          "强加体系没有的对称性(铁磁 fcc Ni 实测 δ(R): 余群 = 0 / 完整点群"
          " = 9.9e-2); 仅用于复现旧结果(commit 5333415)", file=sys.stderr)


def _magnetic_total_ops(full_ops, b_prim, m_hat, strategy: str):
    """磁性**总谱**的对称化操作集。

    * ``coset``(默认): 余群 ``m' = ±m``(``allow_sign_flip=True``);
    * ``full``: 原胞完整点群(旧行为, 会强加体系没有的对称性)。
    """
    if strategy == "full":
        return full_ops
    return ops_preserving_magnetization(full_ops, b_prim, m_hat,
                                        allow_sign_flip=True)


def _npz_nspin(npz_path: str) -> int:
    """npz 里的自旋数(1 = 非磁性; 磁性算例写 nspin=2)。"""
    with np.load(npz_path, allow_pickle=True) as data:
        if "nspin" not in data.files:
            return 1
        return int(np.asarray(data["nspin"]).reshape(-1)[0])


def cmd_unfold(args: argparse.Namespace) -> int:
    allow_mismatch = bool(getattr(args, "allow_lattice_mismatch", False))
    """读 VASP 输出 -> 反折叠(平面波路线) -> 对称扩展 -> 写费米面文件。"""
    run_dir = args.dir
    supercell = args.supercell or os.path.join(run_dir, "POSCAR")
    primcell = args.primcell or os.path.join(run_dir, "PRIMCELL.vasp")
    transmat = args.transmat or os.path.join(run_dir, "TRANSMAT.in")
    gridmap_path = args.grid_map or os.path.join(run_dir, "grid_map.npz")

    gm = load_grid_map(gridmap_path)
    band = _read_eigenval_needed(run_dir, args.ef)

    # k 点数守卫: 比**真实**的 k 点数(EIGENVAL 里实际的 k 点块数), 不能拿
    # 截断后的自身比 —— 那样永远相等, 守卫形同虚设。
    n_calc = band.kpoints.shape[0]
    if n_calc != gm.n_k:
        raise ValueError(
            f"VASP 算出的 k 点数 {n_calc} != grid_map 记录 {gm.n_k}。"
            f"请确认 KPOINTS 用的是 gen 写出的文件, 且 INCAR 里 ISYM=0。")

    # NBANDS 事后检查: 最高带被占据 => NBANDS 偏小, 占据态被截断
    occ = np.asarray(band.occupations, dtype=float)
    if occ.ndim == 2 and occ.shape[1] > 0:
        top = float(np.max(occ[:, -1]))
        if top > 1e-6:
            print(f"警告: 最高带(第 {occ.shape[1]} 带)的占据数最大为 "
                  f"{top:.6f} > 0 —— NBANDS 可能偏小, 占据态被截断, "
                  f"费米面会缺态。请在 INCAR 里加大 NBANDS(建议 "
                  f"unfoldfs gen --nbands 覆盖)。", file=sys.stderr)

    wavecar = args.wavecar
    if not os.path.exists(wavecar):
        raise ValueError(f"WAVECAR 不存在: {wavecar}")

    dos_path = os.path.join(run_dir, "DOSCAR")
    need_dos = str(args.ef).strip().lower() in ("auto", "doscar", "dos")
    if os.path.exists(dos_path):
        dos_ef = read_doscar_fermi(dos_path)
    elif need_dos:
        raise ValueError(
            f"--ef {args.ef} 需要 DOSCAR 里的费米能, 但 {dos_path} 不存在。")
    else:
        dos_ef = float("nan")

    prim = read_poscar(primcell)
    sc = read_poscar(supercell)
    tr = resolve_transform(sc, prim, read_transmat(transmat),
                          allow_mismatch=allow_mismatch)
    _check_grid_map_consistency(gm, tr, prim, sc)
    b_prim = reciprocal(prim.lattice)
    b_super = reciprocal(sc.lattice)

    # E_F 的选取与自检放在反折叠**之前**: 落在带隙深处时要在昂贵的计算之前
    # 就中止(而不是让用户等完再被告知结果没有意义)。
    # VBM/CBM 只在 EIGENVAL 里有占据态时才有意义; --ef <数值> 不该被它挡住
    #
    # 费米穿越 = 金属判据(与 fsout.has_fermi_crossing 同一个判据): 有带的
    # 占据数在 k 上跨过 0.5。对金属而言 band_edges 给的 VBM/CBM 只是**表观值**
    # (有限 k 网格的采样假象), 不能拿它当带隙。
    fermi_crossing = has_fermi_crossing(band)
    try:
        vbm, cbm = band_edges(band)
        vbm_txt = f"{vbm:.6f} / {cbm:.6f} eV"
        if fermi_crossing:
            vbm_txt += " (金属: 表观值, 有限 k 网格的采样假象)"
    except ValueError as exc:
        vbm, cbm = float("nan"), float("nan")
        vbm_txt = f"不可用 ({exc})"
    e_f = select_fermi_energy(dos_ef, band, mode=args.ef, offset=args.delta,
                               gap_tol=_GAP_TOL)

    # ★ 自检: 选出的 E_F 落在带隙里 => 该能量上没有任何态 => 费米面是空的。
    # 这是"默认路径静默产出空费米面"的最后一道防线(不依赖 is_metal 的判定)。
    #
    # ⚠ **金属必须跳过这个检查**: 金属的表观带隙是采样假象(1T-TaS2 实测:
    # 6x6x1 网格上表观 gap = 0.209156 eV, DOSCAR 的 E_F = -1.377658 正落在
    # 里面), 而那个能量上其实**有**态(带 25/26/27 穿过费米能) ⇒ 拿它拒绝
    # 执行会把一次成功的金属计算扔掉。
    numeric_ef = _is_numeric_ef(args.ef)
    if fermi_crossing:
        print("提示: 检测到费米穿越(金属) —— 有带的占据数在 k 上跨过 0.5; "
              "金属的表观带隙是有限 k 网格的采样假象, 跳过带隙检查。",
              file=sys.stderr)
    else:
        status, message = _check_ef_in_gap(band, vbm, cbm, e_f, args.sigma,
                                            numeric_ef)
        if status == "refuse":
            raise ValueError(
                message + "\n      半导体请用 --ef vbm (VBM+delta); "
                "金属请检查 ISMEAR/展宽设置。已中止, 未写出任何费米面文件。")
        if status in ("near", "warn"):
            print(f"提示: {message}", file=sys.stderr)

    # 展开必须传 gm.k_super(去重后的超胞 k), 不是 IR 点列表。
    # 平面波路线: 严格谱权重, 无相位约定, 无代表原子平均, 不需要原子对应。
    unfolded = unfold_supercell_plane_waves(
        band, wavecar, tr, tr.m_eff, prim.lattice,
        prim.positions @ prim.lattice, b_prim, b_super, gm.k_super,
        strict_dominance=args.strict_dominance,
        min_dominance=_min_dominance(args))
    expanded = expand_to_full_grid(unfolded, gm)
    # 磁性: 逐自旋**单独**铺网格(合并前就按自旋筛带 ⇒ 每个自旋有独立的
    # 带轴, 合并后的槽位不会混合自旋), 谱函数 A_s(k,E) 随之得到。
    spin_expanded = {}
    if int(getattr(band, "nspin", 1)) > 1:
        for _s in (0, 1):
            try:
                spin_expanded[_s] = expand_to_full_grid(unfolded, gm, spin=_s)
            except ValueError as exc:
                print(f"提示          : 自旋 {_s} 的展开不可用({exc})", file=sys.stderr)
    if spin_expanded:
        print(f"自旋分辨      : 已生成 {len(spin_expanded)} 套自旋分辨的谱函数"
              f"(A_spin0 / A_spin1); fs 命令用 --spin up/down 提取对应的费米面")

    # ★ 点群轨道对称化(默认开): 把展开谱 A(k,E) 投影到"对称不变子空间" ——
    # 展开得到的谱权重在点群下**不协变**(docs/algorithms.md §15), 不对称化
    # 的话费米面的等值面相对晶体对称性是畸变的。
    #
    # ★ 用**原胞的完整点群**(修复轮 6): 原胞的谱函数按构造就在这个点群下
    # 不变 ⇒ 投影有物理依据; 而"超胞还保留的那部分操作"只对保持对称的超胞
    # 够用 —— 破坏对称性的超胞(如 3×1×1)只剩 4/12 个操作, 六重对称恢复不了。
    symmetrize = not getattr(args, "no_symmetrize", False)
    full_ops = primitive_symmetry_ops(prim, _symprec(args))
    spin_ops = None
    total_ops = full_ops
    total_label = "**原胞完整点群**"
    if symmetrize and int(getattr(band, "nspin", 1)) > 1:
        # 磁性体系:
        # * **总谱**(A_spin0 + A_spin1)用**余群**(m' = ±m)对称化: 翻转磁矩
        #   的操作把 ↑ 映到 ↓, 但总和不变 ⇒ 可以在余群里平均。**不能**用
        #   完整点群 —— 把 m 映到别的方向的操作会把态映到另一个态(实测
        #   铁磁 fcc Ni: 总谱 δ(R) 对余群 16 个操作 = 0, 对完整点群 48 个
        #   操作 = 9.9e-2)。--magnetic-symmetrization full 可复现旧行为。
        # * **自旋分辨**的谱用"保持磁化方向"的严格子群(m' = +m): 翻转
        #   磁矩的操作把 ↑ 映到 ↓ ⇒ 不能参与自旋分辨谱的平均。
        # ⚠ 磁矩是**赝矢量**: 严格子群的判据用 det(R)·R·m。
        m_hat = _mag_dir(getattr(args, "mag_dir", None))
        strategy = _magnetic_strategy(args)
        if strategy == "full":
            _warn_magnetic_full(len(full_ops.rotations))
        else:
            total_label = "**余群 m'=±m**"
        total_ops = _magnetic_total_ops(full_ops, b_prim, m_hat, strategy)
        spin_ops = ops_preserving_magnetization(full_ops, b_prim, m_hat)
        print("磁性体系      : 总谱按%s(%d 个操作)对称化; "
              "自旋分辨的谱按**保持磁化方向**的严格子群(m' = +m, %d 个操作)"
              "(磁化方向 %s; ISPIN=2 的共线磁化默认沿 z; 策略 %s)"
              % (total_label, len(total_ops.rotations),
                 len(spin_ops.rotations), m_hat, strategy))
    _warn_if_symmetry_undercounted(prim, _symprec(args))
    n_common = int(gm.ops.rotations.shape[0])

    _print_convention_line(unfolded, tr.det)
    print("点群对称化    : " + ("已启用(按%s("
                               f"{total_ops.rotations.shape[0]} 个操作)轨道平均 "
                               "A(k,E); --no-symmetrize 可关闭)" % total_label
                               if symmetrize
                               else "已关闭(--no-symmetrize) —— 谱权重是"
                                    "逐 (K,G) 的原始权重, 费米面带对称性破缺"))
    print(f"公共对称操作  : {n_common} 个(原胞与超胞共有的; 超胞破坏掉的"
          f" {full_ops.rotations.shape[0] - n_common} 个由完整点群补回)")
    print(f"VBM / CBM     : {vbm_txt}")
    print(f"E_F           : {e_f:.6f} eV  (--ef {args.ef}, "
          f"--delta {args.delta:g})")

    os.makedirs(args.outdir, exist_ok=True)
    values = build_spectral_function(expanded, np.array([e_f]),
                                     args.sigma)[:, 0]
    if symmetrize:
        values = symmetrize_spectral_function(values, gm, ops=total_ops)
    comments = _fs_comments(e_f, args, vbm, cbm)

    cube_path = os.path.join(args.outdir, "FS.cube")
    bxsf_path = os.path.join(args.outdir, "FS.bxsf")
    npz_path = os.path.join(args.outdir, "A(k,E).npz")
    write_cube(cube_path, expanded, b_prim, values, comments=comments)
    print(f"已写出        : {cube_path}")
    band_paths = write_fermisurfer_bands(args.outdir, expanded, b_prim, e_f)
    print(f"已写出        : {os.path.join(args.outdir, 'band.1')} ... "
          f"band.{len(band_paths)}")
    print("逐带文件      : FS.bxsf / band.N **未**对称化 —— 逐带数据在对称相关"
          "点上根本不是同一组带(实测 3×1×1 的 1T-TaS2: 19 条轨道里只有 1 条"
          "的有效带数一致), 按带序号平均会把不同的带混在一起;"
          "谱函数派生的输出(FS.cube / A(k,E).npz)是完全对称的)")
    e_grid = make_e_grid(e_f, _NPZ_HALF_WIDTH, _NPZ_N_POINTS)
    provenance = {
        "route": "plane_wave",
        "run_dir": os.path.abspath(run_dir),
        "k_grid": f"{gm.spec.p[0]}x{gm.spec.p[1]}x{gm.spec.p[2]}",
        "k_grid_type": gm.spec.grid_type,
        "n_k": int(gm.n_k),
        "symmetrized": bool(symmetrize),
        "symprec": float(_symprec(args)),
    }
    # ENCUT 直接取自 WAVECAR 头记录(只读两个头记录, 不碰 10GB+ 的数据区)
    hdr = read_wavecar_header(wavecar)
    provenance["encut_ev"] = float(hdr.encut)
    provenance["wavecar_nbands"] = int(hdr.nbands)
    _write_spectral_npz(npz_path, expanded, b_prim, e_f, vbm=vbm, cbm=cbm,
                        e_grid=e_grid, sigma=args.sigma,
                        symmetrize=gm if symmetrize else None,
                        ops=total_ops if symmetrize else None,
                        provenance=provenance,
                        spin_expanded=spin_expanded or None,
                        spin_ops=spin_ops)
    print(f"已写出        : {npz_path}")
    # BXSF 只支持 Gamma 网格(见 docs/formats.md §3): MP 网格下跳过它,
    # 但把原因说清楚 —— 其余输出(FS.cube / band.N / npz)对 MP 网格都成立
    try:
        write_bxsf(bxsf_path, expanded, b_prim, e_f, comments=comments)
    except ValueError as exc:
        print(f"已跳过        : {bxsf_path} ({exc})")
    else:
        print(f"已写出        : {bxsf_path}")
    return 0


def _fs_comments(e_f: float, args: argparse.Namespace, vbm: float,
                 cbm: float) -> List[str]:
    """写进各费米面文件头部的两行说明(含 E_F)。"""
    line1 = "unfoldfs: unfolded Fermi surface (spectral function A(k, E_F))"
    vbm_txt = "n/a" if not np.isfinite(vbm) else f"{vbm:.6f}"
    cbm_txt = "n/a" if not np.isfinite(cbm) else f"{cbm:.6f}"
    line2 = (f"E_F = {e_f:.6f} eV (--ef {args.ef}, --delta {args.delta:g}, "
             f"--sigma {args.sigma:g}); VBM = {vbm_txt} CBM = {cbm_txt} eV; "
             "k = 2pi/Angstrom; E = eV; cell vectors in Bohr (cube = a.u.); "
             "reciprocal box = BZ")
    return [line1, line2]


# ------------------------------------------------------------------ band

def _check_klabels_consistent(path: str, labels: Sequence[tuple]) -> None:
    """阶段 1 写下的 KLABELS.in 必须与当前 KPATH.in 算出的标签一致。

    不一致说明用户改了 KPATH.in 却没重跑阶段 1 ⇒ 阶段 2 复原出来的 KLABELS
    与实际算的 k 点对不上。**必须报错**: 标签与距离对不上时, MATLAB 脚本
    画出来的 x 轴刻度是错的, 而且看不出来。
    """
    stored = read_klabels(path)
    if len(stored) != len(labels):
        raise ValueError(
            f"{os.path.basename(path)} 里有 {len(stored)} 个标签, 而当前的 "
            f"KPATH.in 算出 {len(labels)} 个 —— 两者不自洽。"
            "请用同一个 KPATH.in 重跑阶段 1(`unfoldfs band --kpath ...`)。")
    for (lab_a, dist_a), (lab_b, dist_b) in zip(stored, labels):
        # KLABELS 里的距离只保留 3 位小数(与 vaspkit 一致) ⇒ 按**写出来的值**比
        if lab_a != lab_b or round(float(dist_a), 3) != round(float(dist_b), 3):
            raise ValueError(
                f"{os.path.basename(path)} 与当前的 KPATH.in 不自洽: "
                f"({lab_a}, {dist_a}) != ({lab_b}, {dist_b}) —— "
                "请用同一个 KPATH.in 重跑阶段 1(`unfoldfs band --kpath ...`)。")


def cmd_band_prepare(args: argparse.Namespace) -> int:
    allow_mismatch = bool(getattr(args, "allow_lattice_mismatch", False))
    """阶段 1: KPATH.in -> 超胞 k -> KPOINTS + INCAR.suggested + KLABELS.in。"""
    prim = read_poscar(args.primcell)
    sc = read_poscar(args.supercell)
    tr = resolve_transform(sc, prim, read_transmat(args.transmat),
                          allow_mismatch=allow_mismatch)
    b_prim = reciprocal(prim.lattice)

    path = read_kpath(args.kpath)
    dist = path_distances(path, b_prim)
    labels = path_labels(path, dist)
    # K = k'·Mᵀ (mod 1): 路径点用的是**原胞**分数坐标, VASP 算的是**超胞** k
    k_super = path_to_super_k(path.k_prim, tr.m_eff)
    # ★ 写进 KPOINTS 的 k 点必须**去重**(修复轮 7 / B1): 路径的相邻段共享
    # 端点, 且不同的原胞 k 可能折到同一个超胞 k ⇒ VASP 6.6.0 读到含重复 k 点
    # 的显式列表会崩(服务器实测: 每次都在第一个 k 点算完后死掉)。表头计数
    # 必须等于实际写出的行数。
    k_unique, _index_map = dedup_k_points(k_super)

    outdir = args.outdir or "run"
    os.makedirs(outdir, exist_ok=True)
    kpoints_path = os.path.join(outdir, "KPOINTS")
    # 传**原始**列表: 去重由写文件的那一步统一做(单一出处)
    write_kpoints_explicit(kpoints_path, k_super)

    nelect, n_bands_prim, unknown = _valence_estimate(prim.species)
    n_occ_est = tr.det * max(n_bands_prim, 1)
    n_bands = int(args.nbands) if args.nbands is not None \
        else _nbands_with_margin(n_occ_est)
    incar_path = os.path.join(outdir, "INCAR.suggested")
    with open(incar_path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(_incar_suggested(
            _IncarContext(n_k=int(k_unique.shape[0]), det=tr.det,
                          desc=f"能带路径: {path.n_k} 个路径点 -> "
                               f"{k_unique.shape[0]} 个待算的超胞 k"
                               "(原胞分数坐标 -> 超胞分数坐标, 重复端点只算一次)",
                          n_occ_est=n_occ_est),
            n_bands, args.encut, args.kpar, unknown))

    klabels_path = os.path.join(outdir, "KLABELS.in")
    write_klabels(klabels_path, labels)

    # 结构文件与路径文件顺手复制过去(阶段 2 从 --dir 里找它们)
    sources = {"POSCAR": args.supercell, "PRIMCELL.vasp": args.primcell,
               "TRANSMAT.in": args.transmat, "KPATH.in": args.kpath}
    copied = []
    for name, src in sources.items():
        dst = os.path.join(outdir, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
            copied.append(dst)

    print(f"路径段数      : {len(path.segments)}(每段 {path.n_points_per_segment} "
          f"个采样点, 含两端)")
    print(f"路径点总数    : {path.n_k}")
    print(f"KPOINTS k 点  : {k_unique.shape[0]}(去重后 —— 重复端点与折到同一"
          "超胞 k 的点只算一次)")
    print(f"高对称点      : {', '.join(lab for lab, _ in labels)}")
    print(f"路径总长度    : {float(dist[-1]):.6f} (2π/Å)")
    print(f"超胞变换      : det(M) = {tr.det}")
    print(f"估计占据带数  : {n_occ_est}, NBANDS = {n_bands}")
    print(f"已写出        : {kpoints_path}")
    print(f"已写出        : {incar_path}")
    print(f"已写出        : {klabels_path}")
    for path_out in copied:
        print(f"已复制        : {path_out}")
    return 0


def cmd_band_unfold(args: argparse.Namespace) -> int:
    allow_mismatch = bool(getattr(args, "allow_lattice_mismatch", False))
    """阶段 2: VASP 输出 -> 展开能带 -> 写 vaspkit 的四个文件(+ PNG)。"""
    run_dir = args.dir
    supercell = args.supercell or os.path.join(run_dir, "POSCAR")
    primcell = args.primcell or os.path.join(run_dir, "PRIMCELL.vasp")
    transmat = args.transmat or os.path.join(run_dir, "TRANSMAT.in")
    kpath_path = os.path.join(run_dir, "KPATH.in")
    if not os.path.exists(kpath_path):
        raise ValueError(
            f"阶段 2 需要 {kpath_path}(路径信息在阶段 1 写的 KPATH.in 里) —— "
            "请先跑阶段 1: `unfoldfs band --supercell ... --primcell ... "
            "--transmat ... --kpath KPATH.in --outdir <dir>`")

    wavecar = getattr(args, "wavecar", None)
    if wavecar is None:
        raise ValueError(
            "阶段 2 需要 --wavecar WAVECAR: 展开权重来自 WAVECAR 的平面波系数"
            "(INCAR 必须带 LWAVE = .TRUE.)")
    if not os.path.exists(wavecar):
        raise ValueError(f"WAVECAR 不存在: {wavecar}")
    band_data = _read_eigenval_needed(run_dir, args.ef)
    dos_path = os.path.join(run_dir, "DOSCAR")
    need_dos = str(args.ef).strip().lower() in ("auto", "doscar", "dos")
    if os.path.exists(dos_path):
        dos_ef = read_doscar_fermi(dos_path)
    elif need_dos:
        raise ValueError(
            f"--ef {args.ef} 需要 DOSCAR 里的费米能, 但 {dos_path} 不存在。")
    else:
        dos_ef = float("nan")

    prim = read_poscar(primcell)
    sc = read_poscar(supercell)
    tr = resolve_transform(sc, prim, read_transmat(transmat),
                          allow_mismatch=allow_mismatch)
    b_prim = reciprocal(prim.lattice)
    b_super = reciprocal(sc.lattice)

    e_f = select_fermi_energy(dos_ef, band_data, mode=args.ef,
                               offset=args.delta, gap_tol=_GAP_TOL)
    # E_F 落在带隙里对能带图是**正常**的(半导体), 只提示, 不阻断
    try:
        vbm, cbm = band_edges(band_data)
    except ValueError:
        vbm = cbm = float("nan")
    status, message = _check_ef_in_gap(band_data, vbm, cbm, e_f, args.sigma,
                                        _is_numeric_ef(args.ef))
    if status in ("near", "warn"):
        print(f"提示: {message}", file=sys.stderr)

    path = read_kpath(kpath_path)
    dist = path_distances(path, b_prim)
    labels = path_labels(path, dist)
    klabels_in = os.path.join(run_dir, "KLABELS.in")
    if os.path.exists(klabels_in):
        _check_klabels_consistent(klabels_in, labels)
    k_super = path_to_super_k(path.k_prim, tr.m_eff)
    # ⚠ 参考胞与超胞**不自洽**时(vaspkit 口径), 由 KPATH.in 反推的超胞 k 与
    #   **实际计算的** k 差百分之几 ⇒ 点数也对不上 ⇒ 匹配必失败。
    #   ⇒ 改用 EIGENVAL 里的实际 k 列表当路径点: 它们本来就在路径上, 顺序
    #   就是计算顺序, k 轴距离由 path_distances 沿这条有序序列累加给出 ✓
    #   (与 vaspkit 的 K-Path 列同义)。**不去重** —— WAVECAR 里每个 k 都有
    #   一组系数, 去重会让点数与 WAVECAR 对不上。
    use_actual_k = False
    index_map = None
    if allow_mismatch and len(band_data.kpoints) != len(
            np.unique(np.round(k_super, 8), axis=0)):
        # ⚠ VASP 存的 k 是 mod 1 的代表元 ⇒ 直接 mod 会丢掉"分支"信息:
        #   La3Ni2O7 的路径 Γ-X-M-Γ-Y 里 M 与 Γ 在**超胞基**下是同一个 k
        #   (M = Γ + (1,0,0)), mod 1 之后两段都变成 Γ ⇒ 参考胞 k 错一半
        #   格矢 ⇒ 谱函数整段贴错位置。必须先**解卷绕**再映基。
        # ⚠ EIGENVAL 的 k 列表还混着 MP 网格点 ⇒ 只取落在折线上的最长
        #   连续段(网格点不在折线上)。
        rows, k_prim_used, dist_used, corner_rows = fit_path_rows(
            np.asarray(band_data.kpoints, dtype=float), tr.m_eff,
            polyline_corners(path), b_prim)
        path = replace(path, k_prim=k_prim_used)
        dist = dist_used
        labels = [(path.segments[0].start_label, dist[0])]
        for i in range(1, len(path.segments)):
            end_label = path.segments[i - 1].end_label
            start_label = path.segments[i].start_label
            label = (end_label if end_label == start_label
                     else "%s|%s" % (end_label, start_label))
            labels.append((label, float(dist[corner_rows[i]])))
        labels.append((path.segments[-1].end_label, float(dist[-1])))
        use_actual_k = True
        print("路径点        : 改用**实际计算的 k 列表**里的能带路径段"
              "(%d 个, 占全部 %d 个 k; 参考胞与超胞不自洽, 由 KPATH.in 反推的"
              " k 对不上)" % (len(rows), len(band_data.kpoints)),
              file=sys.stderr)
    # ★ 计算的 k 点与**路径点**不是一回事(修复轮 7 / B1): 路径的相邻段共享
    # 端点, 且不同的原胞 k 可能折到同一个超胞 k ⇒ VASP 算的是**去重后**的
    # k 列表(与阶段 1 写进 KPOINTS 的完全一致), 路径点则保持原样(KLABELS /
    # unfolded_band.dat 仍是原始路径点数)。index_map 把路径点映射回已计算的 k。
    if use_actual_k:
        # 展开仍按**全部**计算的 k 做(WAVECAR 的 k 与它一一对应)⇒ k_unique
        # 是完整列表; index_map 把路径点映射回其中的行。
        k_unique = np.asarray(band_data.kpoints, dtype=float)
        index_map = rows
    else:
        k_unique, index_map = dedup_k_points(k_super)

    # 平面波路线: 严格谱权重, 无相位约定, 无代表原子平均
    # ⚠ 参考胞与超胞**不自洽**时(vaspkit 口径), 由路径反推的超胞 k 与实际
    #   计算的 k 会差百分之几 ⇒ 放宽匹配容差(否则报"找不到 k 点")。
    #   2e-2 是按实测偏差定的(LNO7: 最大匹配偏差 ~1.5e-2); 不能再宽到
    #   2e-1 —— 那相当于 20 个路径点间距, 会把缺失的源点静默配到远处的邻居。
    k_tol = 2e-2 if allow_mismatch else 1e-5
    unfolded = unfold_supercell_plane_waves(
        band_data, wavecar, tr, tr.m_eff, prim.lattice,
        prim.positions @ prim.lattice, b_prim, b_super, k_unique,
        strict_dominance=args.strict_dominance,
        min_dominance=_min_dominance(args), k_tol=k_tol)
    if allow_mismatch:
        print("晶格不自构    : 参考胞与超胞晶格不一致 ⇒ k 点匹配容差放宽到 "
              "%.0e(vaspkit 口径: 只映 k 点, 不校核晶格)" % k_tol, file=sys.stderr)
    unfold_mode = getattr(args, "unfold_mode", "assign")
    energy, weight = assemble_band(unfolded, path.k_prim, index_map=index_map,
                                   mode=unfold_mode)
    # ★ 点群轨道对称化(默认开): 路径上**对称相关**的两点会给出不同的展开谱
    # 权重(docs/algorithms.md §15)⇒ 同一段路径的两半颜色不同。带能量不动。
    #
    # ★ 用**原胞的完整点群**(修复轮 6): 破坏对称性的超胞(如 3×1×1)只保留
    # 4/12 个公共操作, 用公共子群做平均会漏掉路径上其余的对称相关点。
    symmetrize = not getattr(args, "no_symmetrize", False)
    magnetic = int(getattr(band_data, "nspin", 1)) > 1
    # 磁性体系额外输出**自旋分辨**的 ENERGY_UP/DW.grd + WEIGHT_UP/DW.grd。
    # ⚠ 不能在总谱的带轴上按前/后一半切分: `_pack_unfolded` 在候选内按能量
    #   重排, 自旋简并的 AFM 会把两个自旋的带混在一起 ⇒ 用 band_spin 标签。
    spin_spectra = None
    if magnetic:
        spin_spectra = assemble_band_spin(
            unfolded, path.k_prim, index_map=index_map, mode=unfold_mode)
    if symmetrize:
        _warn_if_symmetry_undercounted(prim, _symprec(args))
        full_ops = primitive_symmetry_ops(prim, _symprec(args))
        if magnetic:
            # 总谱(A_spin0+A_spin1)用**余群**(m'=±m): 翻转磁矩的操作把 ↑
            # 映到 ↓, 总和不变; 把 m 映到别的方向的操作不在任何磁性对称
            # 群里(完整点群会强加体系没有的对称性, 见 cmd_unfold)。
            # --magnetic-symmetrization full 复现 5333415 的旧行为。
            # 自旋分辨的谱仍用严格子群(m' = +m), 翻转磁矩的操作会混 ↑↓。
            m_hat = _mag_dir(getattr(args, "mag_dir", None))
            strategy = _magnetic_strategy(args)
            if strategy == "full":
                _warn_magnetic_full(len(full_ops.rotations))
                total_ops = full_ops
                total_tag = "完整点群"
            else:
                total_ops = _magnetic_total_ops(full_ops, b_prim, m_hat,
                                                strategy)
                total_tag = "余群 m'=±m"
            spin_ops = ops_preserving_magnetization(full_ops, b_prim, m_hat)
            print("磁性对称化    : 总谱用%s %d 个操作, 自旋分辨用严格子群 "
                  "%d 个 (mag-dir = %s)" % (
                      total_tag, len(total_ops.rotations),
                      len(spin_ops.rotations),
                      list(np.round(m_hat, 3))),
                  file=sys.stderr)
        else:
            total_ops = spin_ops = full_ops
        weight = symmetrize_band_weights(energy, weight, path.k_prim, total_ops)
        if spin_spectra is not None:
            for s in list(spin_spectra):
                e_s, w_s = spin_spectra[s]
                spin_spectra[s] = (
                    e_s, symmetrize_band_weights(e_s, w_s, path.k_prim,
                                                 spin_ops))

    outdir = args.outdir or "bandfs"
    os.makedirs(outdir, exist_ok=True)
    energy_path = os.path.join(outdir, "ENERGY.grd")
    momentum_path = os.path.join(outdir, "MOMENTUM.grd")
    weight_path = os.path.join(outdir, "WEIGHT.grd")
    klabels_path = os.path.join(outdir, "KLABELS")
    dat_path = os.path.join(outdir, "unfolded_band.dat")
    write_grd(energy_path, energy)
    write_grd(momentum_path, np.tile(dist, (energy.shape[0], 1)))
    write_grd(weight_path, weight)
    write_klabels(klabels_path, labels)
    write_band_dat(dat_path, dist, energy, weight)
    spin_paths = []
    if spin_spectra:
        for s, (e_s, w_s) in spin_spectra.items():
            tag = "UP" if s == 0 else "DW"
            e_path = os.path.join(outdir, "ENERGY_%s.grd" % tag)
            w_path = os.path.join(outdir, "WEIGHT_%s.grd" % tag)
            write_grd(e_path, e_s)
            write_grd(w_path, w_s)
            spin_paths += [e_path, w_path]

    _print_convention_line(unfolded, tr.det)
    print("点群对称化    : " + ("已启用(按点群轨道平均路径上对称相关点的权重; "
                               "--no-symmetrize 可关闭)" if symmetrize
                               else "已关闭(--no-symmetrize)"))
    print(f"E_F           : {e_f:.6f} eV  (--ef {args.ef}, --delta {args.delta:g})")
    print(f"路径点        : {path.n_k}(高对称点 "
          f"{', '.join(lab for lab, _ in labels)})")
    print(f"展开带数      : {energy.shape[0]}")
    print(f"已写出        : {energy_path}")
    print(f"已写出        : {momentum_path}")
    print(f"已写出        : {weight_path}")
    print(f"已写出        : {klabels_path}")
    print(f"已写出        : {dat_path}")
    for p in spin_paths:
        print(f"已写出        : {p}")

    if args.no_plot:
        print("已跳过        : PNG(--no-plot)")
        return 0
    png_path = os.path.join(outdir, "unfolded_band.png")
    weight_scale = getattr(args, "weight_scale", "linear")
    if weight_scale == "linear" and weight_scale_is_skewed(weight):
        print("提示          : 权重跨了 1.5 个量级以上(max/中位 >= 30) —— "
              "线性色标(w/w_max)会把绝大多数带压成深蓝, 看不到权重。"
              "建议加 --weight-scale log")
    try:
        plot_band(dist, energy, weight, labels, e_f=e_f, out_path=png_path,
                  e_min=args.e_min, e_max=args.e_max, mirror=args.mirror,
                  weight_scale=weight_scale,
                  style=getattr(args, "plot_style", "line"),
                  sigma=getattr(args, "sigma", 0.06),
                  e_ref=getattr(args, "e_ref", "abs"))
    except ValueError as exc:
        raise ValueError(
            f"{exc}\n      (四个 vaspkit 文件已经写好了, 只是画不出 PNG)") from exc
    print(f"已写出        : {png_path}")
    return 0


def cmd_band(args: argparse.Namespace) -> int:
    allow_mismatch = bool(getattr(args, "allow_lattice_mismatch", False))
    """``unfoldfs band``: 阶段 1 准备 VASP 输入, 阶段 2 出展开能带。"""
    if args.kpath and args.dir:
        raise ValueError(
            "--kpath(阶段 1)与 --dir(阶段 2)只能给一个: "
            "阶段 1 生成 KPOINTS 供 VASP 算, 阶段 2 才读 VASP 的输出")
    if args.kpath:
        for name, value in (("--supercell", args.supercell),
                            ("--primcell", args.primcell),
                            ("--transmat", args.transmat)):
            if not value:
                raise ValueError(f"阶段 1 需要 {name}")
        return cmd_band_prepare(args)
    if args.dir:
        return cmd_band_unfold(args)
    raise ValueError(
        "`unfoldfs band` 需要 --kpath(阶段 1: 准备 VASP 输入)"
        "或 --dir(阶段 2: 从 VASP 输出得到展开能带)")


# ------------------------------------------------------------------ info

def _symmetry_summary(gm) -> str:
    """'保留 N / 剔除 M(原因: …)' 一行摘要(spec §7 要求 info 列出剔除项)。"""
    n_keep = int(gm.ops.rotations.shape[0])
    dropped = list(getattr(gm, "dropped", ()) or ())
    if not dropped:
        return f"保留 {n_keep} / 剔除 0"
    reasons: dict = {}
    for _r, _t, why in dropped:
        reasons[why] = reasons.get(why, 0) + 1
    detail = "; ".join(f"{why} × {n}" for why, n in reasons.items())
    return f"保留 {n_keep} / 剔除 {len(dropped)} (原因: {detail})"


def dispersion_3d(k_frac: np.ndarray, a_ef: np.ndarray, ops) -> Tuple[float, float]:
    """**3D 网格**上的协变性 δ(R)(A(k,E_F) 的相对离散度)。

    切片上的 δ(R) 对三维体系**没有意义**: 只有保持该切片的操作才适用,
    而对称化用的是整个三维网格 ⇒ 必须在整个网格上量。

    ``k_frac`` (n,3) 分数坐标; ``a_ef`` (n,) A(k,E_F); ``ops`` 对称操作。
    返回 (max, mean)。
    """
    from unfoldfs.geometry import rotation_inverse
    kf = np.mod(np.asarray(k_frac, dtype=float), 1.0)
    a_ef = np.asarray(a_ef, dtype=float)
    n = [int(round(1.0 / float(np.median(np.diff(np.unique(
        np.round(kf[:, ax], 9))))))) for ax in range(3)]
    n1, n2, n3 = n
    idx = np.arange(kf.shape[0])
    frac = np.column_stack([(idx // (n2 * n3)) / n1,
                             ((idx // n3) % n2) / n2,
                             (idx % n3) / n3])
    devs = []
    for r in np.asarray(ops.rotations):
        f2 = np.mod(frac @ rotation_inverse(r), 1.0)
        i2 = np.rint(f2[:, 0] * n1).astype(int) % n1
        j2 = np.rint(f2[:, 1] * n2).astype(int) % n2
        k2 = np.rint(f2[:, 2] * n3).astype(int) % n3
        img = a_ef[(i2 * n2 + j2) * n3 + k2]
        devs.append(float(np.abs(a_ef - img).max()))
    mx = float(np.max(a_ef))
    if not mx > 0 or not devs:
        return 0.0, 0.0
    return float(max(devs) / mx), float(np.mean(devs) / mx)


def cmd_fs(args: argparse.Namespace) -> int:
    """从 ``A(k,E).npz`` 提取费米面(脊顶)并做诊断。

    这是"最后一步"的可执行版本: 提取真费米面(脊顶)、报点群协变性的离散度
    δ(R)、在给出原胞直算结果时做验证协议(重合率 + 距离统计), 并可读出
    费米速度与轨道成分。

    ⚠ δ(R) 必须用**未对称化**的谱来算: npz 里的 A 已经过轨道平均, 用它算
    恒得 0。这里从逐带数据重建原始谱, 同时报出对称化后的值作对照。
    """
    slice_ = load_spectral_npz(args.npz, kz=args.kz)
    # --ef: 覆盖 npz 里记录的 E_F(绝缘体时 SCF 把 E_F 放在带隙中央; 挪到
    # VBM/CBM 附近才能看价带顶/导带底的等能面)。A(k,E) 的能量网格仍是
    # npz 里的(围绕原 E_F 的窗口), 只要新 E_F 落在该窗口内即可。
    if getattr(args, "ef", None) is not None:
        new_ef = float(args.ef)
        if not (slice_.e_grid.min() <= new_ef <= slice_.e_grid.max()):
            raise ValueError(
                "--ef %.4f 超出 A(k,E) 的能量网格 [%.3f, %.3f] —— 请用"
                " `unfoldfs unfold --ef %.4f` 重新展开(能量窗以它为中心)"
                % (new_ef, slice_.e_grid.min(), slice_.e_grid.max(), new_ef))
        print(f"费米能        : 用 --ef {new_ef:.6f} eV 覆盖 npz 记录的 "
              f"{slice_.e_f:.6f} eV")
        slice_ = replace(slice_, e_f=new_ef)
    nspin_npz = _npz_nspin(args.npz)
    if nspin_npz > 1 and _magnetic_strategy(args) == "full":
        _warn_magnetic_full()
    prim = read_poscar(args.prim)
    b_prim = reciprocal(prim.lattice)
    # 面内倒格矢基: 直接切前两行对 fcc 会得到**奇异**的 2×2 块 ⇒ 面内
    # 分数坐标到笛卡尔的映射退化(六方晶格恰好非奇异, 之前没暴露)。
    # b2d: **面内**倒格矢基 —— 只用于模糊核(要非奇异)与网格间距
    b2d = reciprocal_inplane(prim.lattice)
    # 网格的分数坐标是**原胞基**的 (x, y) ⇒ 网格↔笛卡尔的映射用原胞的
    # 前两个方向(六方与 fcc 都对); 面内基只用于核。
    _warn_if_symmetry_undercounted(prim, _symprec(args))

    # --- 自旋分辨: 用该自旋自己的谱函数替换总谱 ---
    # ⚠ 费米能是**共用的**(DOSCAR 的总态密度); 自旋分辨只改"谁的态参与",
    #   不改 E_F。某个自旋在某些 k 处没有态时, 该 k 处就没有该自旋的费米面
    #   (权重闸门会把它挡掉) —— 这正是自旋分辨要展示的东西。
    spin_sel = getattr(args, "spin", "total")
    if spin_sel != "total":
        s_idx = 0 if spin_sel == "up" else 1
        if s_idx not in slice_.a_by_spin:
            raise ValueError(
                "npz 里没有自旋 %d 的谱函数(A_spin%d) —— 该文件可能不是磁性算例"
                % (s_idx, s_idx))
        slice_ = replace(slice_, a=slice_.a_by_spin[s_idx])
        print(f"自旋分辨      : 只用自旋 {spin_sel} 的态构造 A(k,E_F); "
              f"费米能仍是总态密度的 E_F = {slice_.e_f:.6f} eV")

    # 当前切片的 kz(分数坐标): 后面所有对称化/诊断都要与"保持该平面"的
    # 操作取交集(kz≠0 时别的 kz 层不能混进来被平均)。
    z_frac = float(np.asarray(slice_.k_frac)[0, 2])

    # --- 协变性诊断: 原始谱 vs 对称化后的谱 ---
    if not args.no_covariance:
        ops = primitive_symmetry_ops(prim, symprec=args.symprec)
        # ⚠ 诊断必须用与对称化**同一个群**: 总谱默认用余群(m'=±m; full 策略
        #   时完整点群), 自旋分辨的谱用严格子群(m'=+m)。
        mag_note = ""
        if nspin_npz > 1:
            m_hat = _mag_dir(getattr(args, "mag_dir", None))
            if spin_sel != "total":
                ops = ops_preserving_magnetization(ops, b_prim, m_hat)
                mag_note = ", 磁性体系: 自旋分辨用严格子群 m'=+m"
            elif _magnetic_strategy(args) == "full":
                mag_note = ", 磁性体系: 总谱用完整点群(full 策略)"
            else:
                ops = _magnetic_total_ops(
                    ops, b_prim, m_hat, _magnetic_strategy(args))
                mag_note = ", 磁性体系: 总谱用余群 m'=±m"
        print(f"点群: {len(ops.rotations)} 个操作 "
              f"(spglib symprec={args.symprec:g} Å{mag_note})")
        if nspin_npz > 1:
            # 磁性三维体系: 切片上的 δ(R) 没有意义 ⇒ 在**整个 3D 网格**上量
            with np.load(args.npz, allow_pickle=True) as _d:
                _kf = np.asarray(_d["k_frac"], dtype=float)
                _eg = np.asarray(_d["e_grid"], dtype=float)
                _a = np.asarray(_d["A"], dtype=float)
                _be = np.asarray(_d["band_e"], dtype=float)
                _bw = np.asarray(_d["band_w"], dtype=float)
                _bv = np.asarray(_d["valid"], dtype=bool)
            _ief = int(np.argmin(np.abs(_eg - slice_.e_f)))
            d_sym_max, d_sym_mean = dispersion_3d(_kf, _a[:, _ief], ops)
            # raw 谱必须从**未对称化**的逐带数据重建(npz 里的 A 已对称化,
            # 直接拿它量 raw 恒得 0 的假象)。spectral_at_ef_from_bands 是 2D
            # 的 ⇒ 把 (n_points, n_band) reshape 成 (n_band, n_points, 1)
            # 复用同一份展宽公式, 再拉平回 3D 网格点序。
            _nb = _be.shape[1]
            _raw = spectral_at_ef_from_bands(
                _be.T.reshape(_nb, -1, 1), _bw.T.reshape(_nb, -1, 1),
                _bv.T.reshape(_nb, -1, 1), _eg, slice_.e_f,
                slice_.sigma).ravel()
            d_raw_max, d_raw_mean = dispersion_3d(_kf, _raw, ops)
            print("磁性三维 δ(R): 对称化用 npz 的 A; "
                  "未对称化用 band_e/band_w 重建的 A")
        else:
            raw = spectral_at_ef_from_bands(
                slice_.band_e, slice_.band_w, slice_.valid, slice_.e_grid,
                slice_.e_f, slice_.sigma)
            d_raw_max, d_raw_mean = dispersion(raw, ops, b_prim,
                                               fx=slice_.fx, fy=slice_.fy,
                                               kz=z_frac)
            d_sym_max, d_sym_mean = dispersion(slice_.a_ef, ops, b_prim,
                                               fx=slice_.fx, fy=slice_.fy,
                                               kz=z_frac)
        print(f"协变性 δ(R): 未对称化 max "
              f"{d_raw_max:.3e} | mean {d_raw_mean:.3e}")
        print(f"                  对称化后 max {d_sym_max:.3e} | "
              f"mean {d_sym_mean:.3e}")
        if d_raw_max > 1e-6:
            print("  ⚠ 展开谱在点群下**不协变**"
                  "（对称相关的点给出不同的谱权重）"
                  "；请用已对称化的谱变开取费米面。",
                  file=sys.stderr)

    # --- 提取费米面 ---
    crest = crest_field(slice_.a, slice_.e_grid, slice_.e_f, slice_.sigma,
                        max_shift=args.max_shift,
                        min_weight_frac=args.min_weight_frac,
                        b2d=b2d, blur_cells=args.blur,
                        b3d=np.asarray(b_prim)[:3])
    crest_ops = None
    if args.symmetrize:
        # 脊顶场本身也要轨道平均: 嵌套体系(如体相 1T-TaS2)在嵌套向量处
        # 两条带在 E_F 附近交换 → 主峰跳到另一条 → E* 偏离 E_F → 等值线在那里
        # 不存在 → **费米面的臂在"腰"处整段消失**。
        # ⚠ 与 --no-covariance **无关**: 那个只是跳过诊断输出, 不该改变费米面。
        crest_ops = primitive_symmetry_ops(prim, symprec=args.symprec)
        if nspin_npz > 1:
            # ⚠ 磁性体系: 磁化有序的态不是完整点群下的不变态 ⇒ 只在
            #   "余群"(总谱, m' = ±m)或"保持磁化方向的子群"(自旋分辨,
            #   m' = +m)里对称化。总谱默认用余群; --magnetic-symmetrization
            #   full 复现 5333415 的完整点群行为。
            m_hat = _mag_dir(getattr(args, "mag_dir", None))
            if spin_sel == "total":
                strategy = _magnetic_strategy(args)
                mag_ops = _magnetic_total_ops(crest_ops, b_prim, m_hat,
                                              strategy)
                tag = ("完整点群" if strategy == "full"
                       else "余群 m'=±m")
            else:
                # 自旋分辨: 保持磁化方向的严格子群
                mag_ops = ops_preserving_magnetization(crest_ops, b_prim, m_hat)
                tag = "保持磁化方向(m'=+m)的严格子群"
        else:
            mag_ops = crest_ops
        # ⚠ **所有体系**都要再与"保持该切片平面"的操作取交集: kz≠0 时
        #   别的 kz 层的点混进来等于把不同平面平均。六方 2D 体系 kz=0 时
        #   ops_preserving_plane 保留完整点群 ⇒ 输出逐位不变。
        plane_ops = ops_preserving_plane(crest_ops, 2, z_frac)
        plane_set = {tuple(int(x) for x in np.asarray(r).ravel())
                     for r in np.asarray(plane_ops.rotations)}
        keep = [i for i, r in enumerate(np.asarray(mag_ops.rotations))
                if tuple(int(x) for x in np.asarray(r).ravel())
                in plane_set]
        crest_ops = SymmetryOps(np.asarray(mag_ops.rotations)[keep],
                                np.asarray(mag_ops.translations)[keep])
        if nspin_npz > 1:
            print("磁性体系      : 脊顶场按**%s ∩ 保持该切片平面**的操作"
                  "对称化(%d/%d 个)"
                  % (tag, len(keep), len(mag_ops.rotations)))
    if args.symmetrize:
        # 脊顶场本身也要轨道平均: 嵌套体系(如体相 1T-TaS2)在嵌套向量处
        # 两条带在 E_F 附近交换 → 主峰跳到另一条 → E* 偏离 E_F → 等值线在那里
        # 不存在 → **费米面的臂在\"腰"处整段消失**。
        # ⚠ 与 --no-covariance **无关**: 后者只是跳过诊断输出, 不该改变费米面。
        crest = symmetrize_field(crest, slice_.fx, slice_.fy, crest_ops,
                                 kz=z_frac)
    if args.mode == "spectral":
        print("⚠ --mode spectral 取的是 A(k,E_F) 的等值线, "
              "那是高斯脊的**两壁**, "
              "**不是费米面**; 仅用于复现"
              "社区惯用画法。", file=sys.stderr)
        curves = spectral_curves(slice_.a_ef, slice_.fx, slice_.fy, b2d,
                                 b_prim[0][:2], b_prim[1][:2],
                                 b3d=np.asarray(b_prim),
                                 b_map=np.asarray(b_prim)[:2])
    else:
        curves = crest_curves(crest - slice_.e_f, slice_.fx, slice_.fy, b2d,
                              b_prim[0][:2], b_prim[1][:2],
                              b3d=np.asarray(b_prim),
                              b_map=np.asarray(b_prim)[:2])
        finite = np.isfinite(crest)
        n_ok = int(finite.sum())
        print(f"脊顶场: {n_ok} / {crest.size} 个 k 通过"
              f"三道闸门")
        # ⚠ 绝缘体(有带隙)时**所有** k 都过不了闸门 ⇒ crest[finite] 是空数组,
        #   np.max 会抛 "zero-size array to reduction operation maximum"。
        #   这里先判断有没有有限点, 让后面的 "没有取到任何费米面曲线" 诊断接管。
        if finite.any():
            print(f"主峰能量 E*: 闸门内 {n_ok} 点, |E*-E_F| 最大 "
                  f"{np.max(np.abs(crest[finite] - slice_.e_f)):.4f} eV "
                  f"(闸门上限 {args.max_shift:g} eV)")
        else:
            print("主峰能量 E*: 没有 k 通过闸门(带隙 / E_F 选在了无态的能量)"
                  " ⇒ 没有费米面")
    if not curves:

        print("错误: 没有取到任何费米面"
              "曲线 —— 检查 E_F、展宽与网格。",
              file=sys.stderr)
        # 说清**为什么**: 脊顶场 E*−E_F 必须**变号**才有零等值线。整片都在
        # E_F 的同一侧 ⇒ 主峰选错了带(网格太粗或 E_F 选错)⇒ 调闸门没用。
        finite = np.isfinite(crest)
        if finite.any():
            diff = crest[finite] - slice_.e_f
            print("  诊断: 脊顶场 E*−E_F ∈ [%+.3f, %+.3f] eV (%d 点) ⇒ %s"
                  % (float(diff.min()), float(diff.max()), int(finite.sum()),
                     "**不变号** ⇒ 主峰始终在 E_F 同一侧 ⇒ 这不是费米面"
                     "(网格太粗 / E_F 选错)"
                     if (diff.min() > 0 or diff.max() < 0) else
                     "变号了但等值线被 NaN 打断 ⇒ 闸门太严"),
                  file=sys.stderr)
        return 1
    # 论文里的"过 E_F 的带相对 E_F 的偏移"：在**提取出的曲线**上逐顶点找
    # 能量最接近 E_F 的有效带（脊顶上它 ~ 网格残差, 等值面(两壁)上它 ~ 0.07 eV）。
    # 曲线顶点是 **3D 笛卡尔**(折回第一 BZ 后) ⇒ 分数坐标换算用完整的
    # 3×3 倒格矢逆(用 2×2 会维度不匹配; 对六方两者等价)
    b_inv = np.linalg.inv(np.asarray(b_prim))
    fx_arr = np.asarray(slice_.fx, dtype=float)
    fy_arr = np.asarray(slice_.fy, dtype=float)
    dfx = float(fx_arr[1] - fx_arr[0]) if slice_.n1 > 1 else 1.0
    dfy = float(fy_arr[1] - fy_arr[0]) if slice_.n2 > 1 else 1.0
    band_e_all = np.asarray(slice_.band_e, dtype=float)
    valid_all = np.asarray(slice_.valid, dtype=bool)
    offs: List[np.ndarray] = []
    for c in curves:
        kf = (np.asarray(c, dtype=float) @ b_inv) % 1.0
        kf = kf[:, :2] if kf.ndim == 2 and kf.shape[1] >= 2 else kf
        ii = np.rint((kf[:, 0] - fx_arr[0]) / dfx).astype(int) % slice_.n1
        jj = np.rint((kf[:, 1] - fy_arr[0]) / dfy).astype(int) % slice_.n2
        be = band_e_all[:, ii, jj]
        va = valid_all[:, ii, jj]
        e_eff = np.where(va & np.isfinite(be), be, np.inf)
        kk = np.argmin(np.abs(e_eff - slice_.e_f), axis=0)
        eb = e_eff[kk, np.arange(kf.shape[0])]
        offs.append(eb[np.isfinite(eb)])
    if offs:
        off_band = np.abs(np.concatenate(offs) - slice_.e_f)
        label = "脊顶" if args.mode == "crest" else "等值面(两壁)"
        print(f"{label}处过 E_F 的带 |E_b-E_F|: 中位 "
              f"{np.median(off_band):.4f} eV | 90 分位 "
              f"{np.percentile(off_band, 90):.4f} eV")
    total = sum(len(c) for c in curves)
    print(f"费米面曲线: {len(curves)} 段, 共 {total} "
          f"个顶点")

    # --- 验证协议 ---
    if args.verify:
        other = load_spectral_npz(args.verify, kz=args.kz)
        # 参考侧必须与主路径**同一套**口径: 同一个 3D 模糊核(b3d)、
        # 同一个脊顶对称化(crest_ops, 仅在 args.symmetrize 时)与同一个
        # 3D Wigner-Seitz 折叠(b3d + b_map) —— 否则"展开 vs 原胞"的
        # 重合率/中位距离不可比(对称化会移动 E*; 斜晶格下 2D 核/2D 折叠
        # 给出的是错误的 BZ)。
        other_crest = crest_field(other.a, other.e_grid, other.e_f, other.sigma,
                                  max_shift=args.max_shift,
                                  min_weight_frac=args.min_weight_frac,
                                  b2d=b2d, blur_cells=args.blur,
                                  b3d=np.asarray(b_prim)[:3])
        if args.symmetrize:
            other_crest = symmetrize_field(other_crest, other.fx, other.fy,
                                           crest_ops)
        other_curves = (
            spectral_curves(other.a_ef, other.fx, other.fy, b2d,
                            b_prim[0][:2], b_prim[1][:2],
                            b3d=np.asarray(b_prim),
                            b_map=np.asarray(b_prim)[:2])
            if args.mode == "spectral" else
            crest_curves(other_crest - other.e_f, other.fx, other.fy,
                         b2d, b_prim[0][:2], b_prim[1][:2],
                         b3d=np.asarray(b_prim),
                         b_map=np.asarray(b_prim)[:2]))
        # 一个网格间距: 取两个方向的较大者(六方网格两向相同; 各向异性网格
        # 不能用 b1 的步长代表另一个方向)。
        mesh = max(float(np.linalg.norm(b2d[0])) / slice_.n1,
                   float(np.linalg.norm(b2d[1])) / slice_.n2)
        # 直算的 δ(R) 是**网格离散的地板**——对称相关的点不一定是网格点，所以重现的 A 并不完全对称；
        # 把它报出来, 才能区分"结构性的不对称"与"投影引入的不对称"。
        if not args.no_covariance:
            ops = primitive_symmetry_ops(prim, symprec=args.symprec)
            d_ref_raw = spectral_at_ef_from_bands(
                other.band_e, other.band_w, other.valid, other.e_grid,
                other.e_f, other.sigma)
            d_ref_max, _ = dispersion(d_ref_raw, ops, b_prim,
                                      fx=other.fx, fy=other.fy)
            d_cur_raw = spectral_at_ef_from_bands(
                slice_.band_e, slice_.band_w, slice_.valid, slice_.e_grid,
                slice_.e_f, slice_.sigma)
            d_cur_max, _ = dispersion(d_cur_raw, ops, b_prim,
                                      fx=slice_.fx, fy=slice_.fy)
            print(f"  δ(R) 地板(原胞直算) {d_ref_max:.3e} | "
                  f"展开 {d_cur_max:.3e} | 超出部分 "
                  f"{d_cur_max - d_ref_max:.3e}")
        for name, cur_a, cur_b in (("展开 vs 原胞", curves, other_curves),
                                    ("原胞 vs 原胞", other_curves, other_curves)):
            a = np.concatenate(cur_a) if cur_a else np.zeros((0, 2))
            b = np.concatenate(cur_b) if cur_b else np.zeros((0, 2))
            if len(a) < 2 or len(b) < 2:
                continue
            rep = verify_fermi_surface(a, b, mesh)
            print(f"验证[{name}]: 重合 {rep['coincidence'] * 100:.2f}% | "
                  f"中位 {rep['median']:.3e} 格 | 最大 "
                  f"{rep['max']:.3e} 格")

    # --- 费米速度 + 轨道成分 ---
    extra = {}
    if args.velocity:
        vel = fermi_velocity(crest, slice_.fx, slice_.fy, b2d, e_f=slice_.e_f,
                             n_rays=args.rays)
        if len(vel["v_f"]):
            v_si = velocity_to_si(vel["grad_frac"], b2d)
            good = np.isfinite(v_si)
            print(f"费米速度: {int(good.sum())} / {len(v_si)} "
                  f"条射线有交点 | |v_F| 中位 "
                  f"{np.nanmedian(np.abs(v_si[good])):.3e} m/s")
            extra["v_f"] = v_si
            extra["fermi_vectors"] = vel["vectors"]
        else:
            print("费米速度: 没有找到过 E_F 的交点")
    out_path = args.out
    if out_path is None and spin_sel != "total":
        # 自旋分辨的两次运行默认写到不同文件, 否则后者会覆盖前者
        out_path = f"FS_spin_{spin_sel}.npz"
    if out_path:
        all_c = np.concatenate(curves) if curves else np.zeros((0, 3))
        # 3D 顶点(折回第一 BZ 后)与 xy 投影。六方等"kz 切片就是面内平面"的
        # 体系里两者相同; fcc 这类切片是斜的 ⇒ 投影会畸变, 3D 顶点才是对的。
        np.savez_compressed(
            out_path,
            curves=all_c[:, :2] if all_c.size else all_c,
            curves3d=all_c,
            n_curves=np.array(len(curves)),
            e_f=np.array(slice_.e_f),
            mode=np.array(args.mode),
            spin=np.array(spin_sel),
            **extra)
        print(f"已写出 {out_path}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """打印网格规模、对称性与约化率。"""
    gridmap_path = args.grid_map or os.path.join(args.dir, "grid_map.npz")
    gm = load_grid_map(gridmap_path)
    p = gm.spec.p
    ratio = gm.n_k / float(gm.spec.n_points)
    naive, naive_reason = _naive_supercell_count(p, gm.transform.m_eff)
    naive_txt = (f"{naive} 点 (∏(P_i/M_i))" if naive is not None
                 else f"n/a ({naive_reason})")
    print(f"网格规格      : {p[0]} x {p[1]} x {p[2]} ({gm.spec.grid_type})")
    print(f"满网格点数    : {gm.spec.n_points}")
    print(f"对称不可约点  : {gm.n_ir}")
    print(f"对称操作      : {_symmetry_summary(gm)}")
    print(f"实际计算 k 点 : {gm.n_k} (超胞分数坐标)")
    print(f"朴素超胞网格  : {naive_txt}")
    print(f"相对原胞满网格: {gm.n_k}/{gm.spec.n_points} = {ratio:.4f}")
    print(f"超胞变换      : det(M) = {gm.transform.det}")
    print(f"KPOINTS 权重和: {int(gm.k_weight.sum())} (应等于满网格点数 "
          f"{gm.spec.n_points})")
    return 0


# ------------------------------------------------------------------ 参数解析

def _add_gen_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--supercell", required=True, help="超胞 POSCAR 路径")
    p.add_argument("--primcell", required=True, help="原胞 PRIMCELL.vasp 路径")
    p.add_argument("--transmat", required=True, help="TRANSMAT.in 路径")
    p.add_argument("--allow-lattice-mismatch", action="store_true",
                   help="允许 TRANSMAT 与超胞晶格不自洽(vaspkit 口径: 只映 k 点, 不校核晶格)")
    p.add_argument("--resolution", type=float, default=None,
                   help="k 网格分辨率, 单位 2π/Å, 按 |b_i| 定义 "
                        f"(不给则用 {_DEFAULT_RESOLUTION}; 与 --grid 互斥)")
    p.add_argument("--grid", type=int, nargs=3, default=None,
                   metavar=("P1", "P2", "P3"),
                   help="显式指定原胞网格点数(如 --grid 6 6 1), 绕过分辨率"
                        "规则; 与 --resolution 互斥")
    p.add_argument("--grid-type", choices=("gamma", "mp"), default="gamma",
                   help="网格类型: gamma(Gamma 居中) 或 mp(Monkhorst-Pack)")
    p.add_argument("--outdir", default=".", help="输出目录")
    p.add_argument("--nbands", type=int, default=None,
                   help="建议 INCAR 里的 NBANDS(不给则按价电子数估计 + 余量)")
    p.add_argument("--encut", type=float, default=320.0,
                   help="建议 INCAR 里的 ENCUT (eV)")
    p.add_argument("--kpar", type=int, default=1,
                   help="建议 INCAR 里的 KPAR")


def _add_unfold_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dir", required=True,
                   help="VASP 计算目录(含 EIGENVAL/grid_map.npz; "
                        "DOSCAR 仅 --ef auto|doscar 需要)")
    p.add_argument("--supercell", default=None,
                   help="超胞 POSCAR(默认 <dir>/POSCAR)")
    p.add_argument("--primcell", default=None,
                   help="原胞 PRIMCELL.vasp(默认 <dir>/PRIMCELL.vasp)")
    p.add_argument("--allow-lattice-mismatch", action="store_true",
                   help="允许 TRANSMAT 与超胞晶格不自洽(按 vaspkit 的口径: "
                        "只映 k 点, 不校核晶格)。参考胞是**另一个结构**时需要")
    p.add_argument("--transmat", default=None,
                   help="TRANSMAT.in(默认 <dir>/TRANSMAT.in)")
    p.add_argument("--grid-map", default=None,
                   help="grid_map.npz(默认 <dir>/grid_map.npz)")
    p.add_argument("--ef", default="auto",
                   help="费米能: auto | vbm | doscar | 数值(eV)")
    p.add_argument("--delta", type=float, default=0.05,
                   help="半导体时 VBM + delta 的偏移 (eV)")
    p.add_argument("--sigma", type=float, default=0.06,
                   help="谱函数展宽 (eV)")
    p.add_argument("--strict-dominance", action="store_true",
                   help="要求每个态的单 G 主导度 >= 0.5(严格模式)")
    p.add_argument("--min-dominance", type=float, default=None,
                   help="单 G 主导度的下限(默认 0.5)。对**破坏平移对称**的态"
                        "(CDW、缺陷超胞)要放宽 —— 那里的主导度低是态的性质, "
                        "不是展开的数值失败")
    p.add_argument("--wavecar", required=True,
                   help="WAVECAR 路径(平面波路线的唯一权重来源): 从平面波系数"
                        "算严格谱权重 w(k')=|⟨k'|Ψ_K⟩|²(Popescu--Zunger 构造)。"
                        "INCAR 需要 LWAVE = .TRUE.")
    p.add_argument("--symprec", type=float, default=1e-4,
                   help="对称性判定的容差(Angstrom; spglib 的 symprec)。"
                        "默认 1e-4: 1e-5 对 1H-NbSe₂ 只认出 4/12 个操作; "
                        "结构坐标有 1e-5 级噪声时 1e-5 会漏掉大部分操作"
                        "(实测 1H-NbSe2: 1e-5 -> 4 个操作, 1e-4 -> 12 个) "
                        "=> 弛豫过的结构通常要放宽")
    p.add_argument("--mag-dir", default=None,
                   help="磁性体系的磁化方向(x/y/z 或 ax,ay,az); 缺省 z"
                        "(ISPIN=2 的共线磁化沿 z)。面内磁体必须显式给: "
                        "fcc 里 z 与 x 的子群只重叠 1/4 ⇒ 给错方向会把两个"
                        "自旋混在一起而不报错")
    p.add_argument("--magnetic-symmetrization",
                   choices=("coset", "full"), default="coset",
                   help="磁性体系**总谱**的对称化操作集: coset(默认) = 余群 "
                        "m'=±m(翻转磁矩的操作把 ↑ 映到 ↓, 总谱不变 ⇒ 可以"
                        "平均); full = 原胞完整点群(会把磁矩映到别处的操作"
                        "也平均进去, 对 fcc Ni 等不成立; 仅用于复现旧结果, "
                        "会打印警告)")
    p.add_argument("--no-symmetrize", action="store_true",
                   help="**不做**点群轨道对称化: A(k,E) 保持逐 (K,G) 的原始"
                        "谱权重(此时费米面带对称性破缺, 见 docs/algorithms.md "
                        "§15)。默认是对称化后的(投影到对称不变子空间)")
    p.add_argument("--outdir", default="fs", help="费米面文件输出目录")


def _add_band_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--supercell", default=None,
                   help="超胞 POSCAR 路径(阶段 1 必给)")
    p.add_argument("--primcell", default=None,
                   help="原胞 PRIMCELL.vasp 路径(阶段 1 必给)")
    p.add_argument("--allow-lattice-mismatch", action="store_true",
                   help="允许 TRANSMAT 与超胞晶格不自洽(按 vaspkit 的口径: "
                        "只映 k 点, 不校核晶格)。参考胞是**另一个结构**时需要")
    p.add_argument("--transmat", default=None,
                   help="TRANSMAT.in 路径(阶段 1 必给)")
    p.add_argument("--kpath", default=None,
                   help="vaspkit 格式的 KPATH.in(阶段 1: 读路径, 写 KPOINTS)")
    p.add_argument("--dir", default=None,
                   help="VASP 计算目录(阶段 2: 读 EIGENVAL/WAVECAR/KPATH.in)")
    p.add_argument("--outdir", default=None,
                   help="输出目录(阶段 1 默认 run, 阶段 2 默认 bandfs)")
    p.add_argument("--nbands", type=int, default=None,
                   help="建议 INCAR 里的 NBANDS(不给则按价电子数估计 + 余量)")
    p.add_argument("--encut", type=float, default=320.0,
                   help="建议 INCAR 里的 ENCUT (eV)")
    p.add_argument("--kpar", type=int, default=1,
                   help="建议 INCAR 里的 KPAR")
    p.add_argument("--ef", default="auto",
                   help="费米能: auto | vbm | doscar | 数值(eV)"
                        "(只用于画图上的水平虚线; .grd 里存的是绝对能量)")
    p.add_argument("--delta", type=float, default=0.05,
                   help="半导体时 VBM + delta 的偏移 (eV)")
    p.add_argument("--sigma", type=float, default=0.06,
                   help="谱函数展宽 (eV); 用于判断 E_F 是否落在带隙里, "
                        "也是 --plot-style heatmap 的展宽")
    p.add_argument("--e-min", type=float, default=None,
                   help="图的能量下限 (eV, 绝对值)")
    p.add_argument("--e-max", type=float, default=None,
                   help="图的能量上限 (eV, 绝对值)")
    p.add_argument("--mirror", action="store_true",
                   help="把镜像路径(距离取负、顺序反过来)也画上"
                        "(对应 MATLAB 脚本里的 IsPlotMirror)")
    p.add_argument("--strict-dominance", action="store_true",
                   help="要求每个态的单 G 主导度 >= 0.5(严格模式)")
    p.add_argument("--min-dominance", type=float, default=None,
                   help="单 G 主导度的下限(默认 0.5)。对**破坏平移对称**的态"
                        "(CDW、缺陷超胞)要放宽 —— 那里的主导度低是态的性质, "
                        "不是展开的数值失败")
    p.add_argument("--wavecar", default=None,
                   help="WAVECAR 路径(平面波路线的唯一权重来源): 从平面波系数"
                        "算严格谱权重 w(k')=Σ_g |C(g+k'-K)|²(Popescu--Zunger "
                        "构造)。INCAR 需要 LWAVE = .TRUE."
                        "(阶段 2 必给; 阶段 1 不需要)")
    p.add_argument("--e-ref", choices=("abs", "ef"), default="abs",
                   help="PNG 的 y 轴参考: abs = 绝对能量(默认); "
                        "ef = E - E_F(E_F 落在 0, 与论文里的画法一致)")
    p.add_argument("--unfold-mode", choices=("assign", "full"),
                   default="assign",
                   help="能带图的展开方式: assign = 每个路径点只画**归属到该 k'** 的带"
                        "(干净, 但没有折叠副本); full = 画**全部**超胞带, 颜色 = 该带在"
                        "k' 通道的权重(经典展开能带图: 有低权重色散的弥散背景)")
    p.add_argument("--symprec", type=float, default=1e-4,
                   help="对称性判定的容差(Angstrom; spglib 的 symprec)。"
                        "默认 1e-4: 1e-5 对 1H-NbSe₂ 只认出 4/12 个操作; "
                        "结构坐标有 1e-5 级噪声时 1e-5 会漏掉大部分操作"
                        "(实测 1H-NbSe2: 1e-5 -> 4 个操作, 1e-4 -> 12 个) "
                        "=> 弛豫过的结构通常要放宽")
    p.add_argument("--mag-dir", default=None,
                   help="磁性体系的磁化方向(x/y/z 或 ax,ay,az); 缺省 z"
                        "(ISPIN=2 的共线磁化沿 z)。面内磁体必须显式给: "
                        "fcc 里 z 与 x 的子群只重叠 1/4 ⇒ 给错方向会把两个"
                        "自旋混在一起而不报错")
    p.add_argument("--magnetic-symmetrization",
                   choices=("coset", "full"), default="coset",
                   help="磁性体系**总谱**的对称化操作集: coset(默认) = 余群 "
                        "m'=±m(翻转磁矩的操作把 ↑ 映到 ↓, 总谱不变 ⇒ 可以"
                        "平均); full = 原胞完整点群(会把磁矩映到别处的操作"
                        "也平均进去, 对 fcc Ni 等不成立; 仅用于复现旧结果, "
                        "会打印警告)")
    p.add_argument("--no-symmetrize", action="store_true",
                   help="**不做**点群轨道对称化: 路径上对称相关点的展开谱权重"
                        "保持原始值(见 docs/algorithms.md §16.7)。默认是对称化"
                        "后的")
    p.add_argument("--plot-style", choices=("line", "heatmap"), default="line",
                   help="PNG 的画法: line = 加权能带线图(默认); "
                        "heatmap = A(k,E) 谱函数热图(x=k-path, y=能量, 颜色=权重, "
                        "底部色条, 与论文里常见的展开能带热图同款)")
    p.add_argument("--weight-scale", choices=("linear", "sqrt", "log"),
                   default="linear",
                   help="PNG 的颜色标度: linear = w/w_max; sqrt = sqrt(w/w_max)"
                        "(强带亮、弱副本暗但可见, 推荐); log = log10(w) 映射"
                        "(会把弱副本抬成高权重)")
    p.add_argument("--no-plot", action="store_true",
                   help="不画 PNG(不需要 matplotlib)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unfoldfs",
        description="超胞能带反折叠 -> 原胞均匀网格上的费米面")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("gen", help="生成对称约化网格与 KPOINTS")
    _add_gen_args(p_gen)
    p_gen.set_defaults(func=cmd_gen)

    p_unfold = sub.add_parser("unfold", help="反折叠 VASP 输出并写费米面文件")
    _add_unfold_args(p_unfold)
    p_unfold.set_defaults(func=cmd_unfold)

    p_band = sub.add_parser(
        "band", help="沿 k 路径做展开能带(输出 vaspkit 的四个文件)",
        description=(
            "沿 k 路径做展开能带(unfolded band structure)。\n"
            "分两个阶段, 与 gen -> VASP -> unfold 同一套路:\n"
            "  阶段 1: --supercell/--primcell/--transmat/--kpath -> "
            "KPOINTS + INCAR.suggested + KLABELS.in\n"
            "  阶段 2: --dir -> 展开 -> ENERGY.grd/MOMENTUM.grd/WEIGHT.grd/"
            "KLABELS + unfolded_band.dat/.png\n"
            "输出四个 vaspkit 格式的文件, 用户组现有的 MATLAB 脚本"
            "(unfold_band_plot_mirror.m)可以直接画。\n"
            "⚠ WEIGHT.grd 里的权重是**平面波严格谱权重**(Popescu--Zunger 构造:"
            "路径点上归属到该 k' 通道的 Σ_g |C(g+k'-K)|²),\n"
            "   与 vaspkit 282 的原胞带 |c(k)|² 不是同一个量。\n"
            "⚠ 展开谱权重在晶体点群下**不完全协变**(带能量不受影响) => "
            "默认对路径上对称相关的点做轨道平均(--no-symmetrize 可关)。"))
    _add_band_args(p_band)
    p_band.set_defaults(func=cmd_band)

    p_info = sub.add_parser("info", help="查看网格与对称信息")
    p_info.add_argument("--dir", required=True, help="含 grid_map.npz 的目录")
    p_info.add_argument("--grid-map", default=None,
                        help="grid_map.npz(默认 <dir>/grid_map.npz)")
    p_info.set_defaults(func=cmd_info)

    p_fs = sub.add_parser(
        "fs", help="提取费米面(脊顶)并做协变性/验证诊断",
        description=(
            "从 unfold 写出的 A(k,E).npz 提取**真费米面**(高斯脊的脊顶, 即"
            "恰过 E_F 的那条带), 并报点群协变性的离散度 δ(R)、在给出原胞"
            "直算结果时做验证协议(重合率 + 点到线段距离)、可选算费米速度。\n"
            "--mode spectral 取的是 A(k,E_F) 的等值线 —— 那是脊的**两壁**, "
            "**不是费米面**, 只用于复现社区惯用画法。\n"
            "⚠ 三道闸门(真局域极大 / |E*-E_F| < 0.25 eV / "
            "A(k,E_F) > 0.02·max)缺一不可, 否则会画出 A(k,E_F)=0 的幽灵小圈。"))
    p_fs.add_argument("--npz", required=True, help="A(k,E).npz(unfold 写出)")
    p_fs.add_argument("--prim", required=True, help="原胞 POSCAR(取点群与倒格矢)")
    p_fs.add_argument("--kz", type=float, default=None,
                      help="取哪一层 kz(分数坐标; 默认中间层)")
    p_fs.add_argument("--spin", choices=("total", "up", "down"),
                      default="total",
                      help="自旋分辨: total = 总谱(默认); up/down = 只用该自旋"
                           "的态构造 A(k,E) 再提取脊顶(磁性算例才有)")
    p_fs.add_argument("--ef", type=float, default=None,
                      help="覆盖 npz 里记录的费米能 (eV)。SCF 把 E_F 放在带隙"
                           "中央时(绝缘体), 可以用它把 E_F 挪到 VBM 稍下方/CBM "
                           "稍上方, 看价带顶的空穴面或导带底的电子面; "
                           "缺省用 npz 里的 E_F")
    p_fs.add_argument("--mode", choices=("crest", "spectral"), default="crest",
                      help="crest = 脊顶(真费米面, 默认); "
                           "spectral = A(k,E_F) 等值线(两壁, 非费米面)")
    p_fs.add_argument("--symprec", type=float, default=1e-4,
                      help="spglib 对称性容差 (Å)")
    p_fs.add_argument("--mag-dir", default=None,
                      help="磁性体系的磁化方向(x/y/z 或 ax,ay,az); 缺省 z"
                           "(ISPIN=2 的共线磁化沿 z)。面内磁体必须显式给")
    p_fs.add_argument("--magnetic-symmetrization",
                      choices=("coset", "full"), default="coset",
                      help="磁性体系**总谱**的对称化操作集: coset(默认) = 余群 "
                           "m'=±m; full = 原胞完整点群(仅用于复现旧结果, "
                           "会打印警告)")
    p_fs.add_argument("--max-shift", type=float, default=0.25,
                      help="闸门②: |E*(k)-E_F| 上限 (eV)")
    p_fs.add_argument("--min-weight-frac", type=float, default=0.02,
                      help="闸门③: A(k,E_F)/max A 下限")
    p_fs.add_argument("--no-covariance", action="store_true",
                      help="跳过协变性诊断")
    p_fs.add_argument("--symmetrize", action="store_true", default=True,
                      help="对脊顶场做点群轨道平均(默认开; 嵌套体系必须开, "
                           "否则费米面的臂会在'腰'处整段消失)")
    p_fs.add_argument("--no-symmetrize", dest="symmetrize",
                      action="store_false",
                      help="不做脊顶场的轨道平均(仅用于对比)")
    p_fs.add_argument("--verify", default=None,
                      help="原胞直算的 A(k,E).npz; 给出则做验证协议")
    p_fs.add_argument("--velocity", action="store_true",
                      help="算费米速度(沿 Γ 射线, 用脊顶场)")
    p_fs.add_argument("--blur", type=float, default=1.0,
                      help="脊顶场的笛卡尔模糊宽度(网格格数); 0 = 不模糊。"
                           "⚠ 必须 >0, 否则主峰换带处的跳变会拉出横穿 BZ "
                           "的直线(假象)")
    p_fs.add_argument("--rays", type=int, default=180, help="射线数")
    p_fs.add_argument("--out", default=None, help="把曲线顶点写到 npz")
    p_fs.set_defaults(func=cmd_fs)
    return parser


def _symprec(args) -> float:
    """对称性容差(spglib 的 symprec, 单位 Angstrom)。"""
    return float(getattr(args, "symprec", 1e-4))


def _warn_if_symmetry_undercounted(prim, symprec: float) -> None:
    """探测"点群在给定 symprec 下识别不全"并告警(不改变用户的 symprec)。

    真空层 slab 的坐标数值噪声常在 1e-5~1e-4 Å 量级, 默认 ``--symprec 1e-5``
    会让 spglib 把点群**判小** —— 降级的群自身是自洽的, 所以这里**不报错**、
    对称化照常进行, 只是恢复的那个群比晶体实际的点群小(实测 1H-NbSe2 单层:
    1e-5 只认出 4 个操作, 1e-4 认出全部 12 个; 后果是 npz 里的 A 背景呈二重)。

    做法: 用逐级放大的容差再探两次, 一旦识别出**更多**操作就向 stderr 告警,
    提示用更大的 symprec 重跑。spglib 拿不到"应有操作数", 只能这样从外部
    对照 —— 这是本告警能依赖的唯一可靠信号。
    """
    n_ref = len(primitive_symmetry_ops(prim, symprec).rotations)
    for probe in (1e-4, 1e-3):
        if probe <= symprec:
            continue
        try:
            n = len(primitive_symmetry_ops(prim, probe).rotations)
        except Exception:
            continue
        if n > n_ref:
            print(
                f"⚠ 对称性告警: symprec={symprec:g} 只识别出 {n_ref} 个点群操作, "
                f"而 symprec={probe:g} 识别出 {n} 个 —— 真空层 slab 的坐标噪声"
                f"常使默认容差漏掉操作(实测 1H-NbSe2 单层: 1e-5 -> 4 个, "
                f"1e-4 -> 12 个), 对称化只恢复了那个更小的群。若非有意为之, "
                f"请用 --symprec {probe:g} 重跑。",
                file=sys.stderr)
            return


def _force_utf8_output() -> None:
    """把 stdout/stderr 切到 UTF-8。

    服务器上 LANG 可能是 C/POSIX, 此时 sys.stdout 的编码是 ASCII ——
    直接 print 中文会抛 UnicodeEncodeError, CLI 整个崩掉。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):      # pragma: no cover - 平台相关
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _force_utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        # 顶层兜底: 缺文件 / 参数不自洽 这类**用户错误**不该甩一脸 traceback
        print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
