"""几何与对称性：结构解析、变换矩阵、候选折叠矢量、公共对称操作集。

约定(全模块统一, Ruling 8: 直接空间用 M, 倒空间用 M^-T):
  * 晶格矩阵 lattice: 行 = 实矢量(Å);  倒格矢 reciprocal(): 行 = 倒矢量(含 2π)
  * 变换矩阵 m_eff: 行约定 A_sc = m_eff @ A_prim
    -> 倒格矢   B_sc = (m_eff^-1)^T @ B_prim   (由 A_sc B_sc^T = 2πI 推得)
    -> 位置     r_prim = r_sc @ m_eff          (分数坐标换基)
    -> k        k_prim = k_sc @ (m_eff^-1)^T   (分数坐标换基)
  * 分数坐标: 原胞/超胞各自基底下的无量纲坐标, 行向量写法 k @ M
  * spglib 的对称操作按**列向量**约定存储: x' = R x + t
    (故对**直接空间**的行向量作用是 x' = x @ R.T + t);
    **倒空间**的分数基算符的伴随是 **R^-1**(不是 R.T!) —— 分数基不是正交阵,
    "R 的转置 = R 的逆"在这里不成立:
        k' = k @ R^-1   (行向量约定)
    笛卡尔几何真值(12 个操作 × 多个 k)裁决: k@R^-1 与真值 48/48 一致,
    k@R.T 只有 16/48、k@R 只有 32/48 —— 见 tests/test_geometry.py 的
    `test_symmetry_ops_apply_matches_the_cartesian_geometry_truth` 与
    docs/algorithms.md §1.2。
    超胞基底下的旋转 = M^-T R M^T, 整数性判据即 M^-T R M^T ∈ Z³
    (行向量约定下才是 M R M^-1; 对称 M 时两者恒等)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class Structure:
    lattice: np.ndarray
    positions: np.ndarray
    species: Tuple[str, ...]

    @property
    def n_atoms(self) -> int:
        return len(self.species)


def read_poscar(path: str) -> Structure:
    """读 POSCAR/PRIMCELL.vasp -> Structure(分数坐标)。

    **只支持 VASP-5 格式**(第 6 行是元素符号、第 7 行是各元素的原子数)。
    VASP-4 格式(没有元素符号行, 第 6 行直接是原子数)在这里给出明确报错 ——
    否则它会掉进 ``int("Direct")`` 这种看不懂的 ValueError。
    """
    with open(path) as fh:
        lines = [ln.rstrip() for ln in fh]
    if len(lines) < 8:
        raise ValueError(
            f"{os.path.basename(path)} 被截断: 只有 {len(lines)} 行, "
            "至少需要 8 行(晶格 3 行 + 缩放 + 元素符号 + 原子数 + 坐标模式)")
    scale = float(lines[1].split()[0])
    raw = np.array(
        [[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    )
    # 负的 scale = 目标晶胞体积(VASP 约定): 先把基矢缩放到该体积。
    if scale < 0:
        s = (abs(scale) / abs(np.linalg.det(raw))) ** (1.0 / 3.0)
    else:
        s = scale
    lattice = raw * s
    if _looks_like_counts(lines[5]):
        raise ValueError(
            f"{os.path.basename(path)} 看起来是 **VASP-4 格式**(第 6 行是原子数"
            "计数, 没有元素符号行) —— 本工具只支持 **VASP-5 格式**: "
            "第 6 行必须是元素符号(如 'Mo S'), 第 7 行才是各元素的原子数。"
            "请在 POSCAR 里补上元素符号行(VASP-5 格式)。")
    symbols = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    idx = 8
    if lines[7].strip().lower().startswith("s"):      # Selective dynamics
        idx = 9
    # 坐标模式在 Selective dynamics 的**下一行**; 只看第 8 行会把
    # "Selective dynamics + Cartesian" 误当成分数坐标。
    mode = lines[idx - 1].strip()
    cartesian = mode.lower().startswith(("c", "k"))
    inv = np.linalg.inv(lattice)
    positions, species = [], []
    for sym, n in zip(symbols, counts):
        for _ in range(n):
            p = np.array([float(x) for x in lines[idx].split()[:3]])
            # POSCAR 的笛卡尔坐标与基矢乘**同一个** scale ⇒ 用 p·s 再换基
            positions.append((p * s) @ inv if cartesian else p)
            species.append(sym)
            idx += 1
    return Structure(lattice, np.array(positions), tuple(species))


def _looks_like_counts(line: str) -> bool:
    """该行是不是"原子数计数"行(VASP-4 格式的第 6 行)。"""
    parts = line.split()
    if not parts:
        return False
    try:
        for p in parts:
            int(p)
    except ValueError:
        return False
    return True


def reciprocal(lattice: np.ndarray) -> np.ndarray:
    """行=倒格矢, 含 2π (2π/Å)。"""
    vol = np.dot(lattice[0], np.cross(lattice[1], lattice[2]))
    return 2.0 * np.pi * np.array([
        np.cross(lattice[1], lattice[2]),
        np.cross(lattice[2], lattice[0]),
        np.cross(lattice[0], lattice[1]),
    ]) / vol


def reciprocal_inplane(lattice: np.ndarray) -> np.ndarray:
    """面内倒格矢的 2×2 基(行向量, 含 2π)。

    ⚠ **不能直接切 ``reciprocal(lattice)[:2, :2]``**: 对 fcc 原胞那样切会得到
    一个**奇异**的 2×2 块(行列式 0) ⇒ 面内分数坐标到笛卡尔的映射退化,
    模糊核的支撑集算出天文数字而挂死。六方晶格恰好非奇异, 所以这个坑在
    之前的六方算例里没有暴露。

    做法: 在倒格矢的整数组合里找 z 分量为 0 的面内矢量, 取两个线性无关的。
    对六方晶格, b1、b2 本身就在面内 ⇒ 结果与直接切片**完全一致**。
    """
    b = np.asarray(reciprocal(lattice), dtype=float)
    # 优先用原来的前两行: 六方晶格它们本来就在面内 ⇒ 与旧行为逐位一致
    if (abs(b[0, 2]) < 1e-8 and abs(b[1, 2]) < 1e-8
            and abs(np.linalg.det(b[:2, :2])) > 1e-8):
        return b[:2, :2].copy()
    cands: List[np.ndarray] = []
    for p in range(-3, 4):
        for q in range(-3, 4):
            for r in range(-3, 4):
                if p == 0 and q == 0 and r == 0:
                    continue
                v = p * b[0] + q * b[1] + r * b[2]
                if abs(v[2]) > 1e-8 or np.linalg.norm(v[:2]) < 1e-8:
                    continue
                cands.append(v)
    if len(cands) < 2:
        raise ValueError("找不到两个独立的面内倒格矢(晶格退化?)")
    base = [cands[0]]
    for v in cands[1:]:
        m = np.array([[base[0][0], base[0][1]], [v[0], v[1]]])
        if abs(np.linalg.det(m)) > 1e-8:
            base.append(v)
            break
    if len(base) < 2:
        raise ValueError("面内倒格矢基不独立(晶格退化?)")
    # 只取面内(xy)分量 ⇒ 2×2
    return np.array([[v[0], v[1]] for v in base], dtype=float)


def read_transmat(path: str) -> np.ndarray:
    """读 TRANSMAT.in -> (3,3) 整数矩阵(跳过注释行)。"""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append([int(float(x)) for x in parts])
    if len(rows) != 3:
        raise ValueError(f"TRANSMAT 解析失败, 得到 {len(rows)} 行")
    return np.array(rows, dtype=int)


@dataclass(frozen=True)
class Transform:
    m_eff: np.ndarray
    m_inv: np.ndarray

    @property
    def det(self) -> int:
        return int(round(abs(np.linalg.det(self.m_eff))))

    def prim_from_super(self, k_super: np.ndarray, g: np.ndarray) -> np.ndarray:
        """k'_prim = (K + G) · (M_eff^-1)^T   (倒空间用 M^-T)"""
        return (k_super + g) @ self.m_inv.T

    def super_from_prim(self, k_prim: np.ndarray) -> np.ndarray:
        """K = k'_prim · M_eff^T (mod 1)   (倒空间用 M^-T 的逆变换)"""
        return np.mod(k_prim @ self.m_eff.T, 1.0)


def resolve_transform(sc: Structure, prim: Structure, m: np.ndarray,
                     *, allow_mismatch: bool = False) -> Transform:
    """探测 TRANSMAT 的行/列约定, 统一到行约定 (A_sc = M_eff @ A_prim)。

    ``allow_mismatch=True``: 晶格与变换**不自洽**时也接受(只警告)。
    vaspkit 的 -unfold 就是这个口径 —— 它只拿 TRANSMAT 映 k 点, 不校核晶格。
    有些算例里参考胞是**另一个结构**(例如正交超胞弛豫过、而参考胞是理想
    四方的原胞), 两者相差百分之几 ⇒ 严格校核会直接拒绝, 而用户手上的
    vaspkit 结果就是这样算出来的 ⇒ 要能复现它就得允许这种偏差。
    """
    best = None
    for cand in (m, m.T):
        err = float(np.abs(cand @ prim.lattice - sc.lattice).max())
        scale = float(np.abs(sc.lattice).max())
        if best is None or err < best[0]:
            best = (err, cand)
        if np.allclose(cand @ prim.lattice, sc.lattice, atol=1e-4):
            m_eff = np.array(cand, dtype=int)
            return Transform(m_eff, np.linalg.inv(m_eff.astype(float)))
    err, cand = best
    if allow_mismatch:
        m_eff = np.array(cand, dtype=int)
        import warnings
        warnings.warn(
            "TRANSMAT 与超胞晶格不自洽(最大偏差 %.4f Å, 相对 %.1f%%)—— "
            "按 vaspkit 的口径继续(只映 k 点, 不校核晶格)"
            % (err, 100 * err / max(scale, 1e-9)), stacklevel=2)
        return Transform(m_eff, np.linalg.inv(m_eff.astype(float)))
    raise ValueError(
        "TRANSMAT/POSCAR/PRIMCELL 不自洽: "
        f"M={m.tolist()} 与超胞晶格 {sc.lattice.tolist()} 不匹配"
    )


def periodic_delta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐点周期距离: (n,3) x (n,3) -> (n,)。

    周期距离 = min(|Δ|, 1-|Δ|): 0.99999997 与 0.0 的距离是 3e-8 而不是 1。
    (spglib 的平移代表元带 ~3e-8 残差, 且取模后 0.99999997 与 0.0 是同一个点
    —— 用非周期距离会选错候选。)
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    d = np.abs(a - b)
    d = np.minimum(d, 1.0 - d)
    return np.linalg.norm(d, axis=1)


def periodic_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两组分数坐标点之间的周期距离(L2): (n,3) x (m,3) -> (n,m)。"""
    d = np.abs(np.atleast_2d(a)[:, None, :] - np.atleast_2d(b)[None, :, :])
    d = np.minimum(d, 1.0 - d)
    return np.linalg.norm(d, axis=2)


def matrix_denominator_lcm(m_eff: np.ndarray) -> int:
    """comm(M_eff^-1): 使 M_eff^-1 所有元素分母整除的最小正整数。"""
    inv = np.linalg.inv(np.asarray(m_eff, dtype=float))
    dens = [Fraction(float(x)).limit_denominator(1000).denominator for x in inv.ravel()]
    out = 1
    for d in dens:
        out = out * d // _gcd(out, d)
    return int(out)


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def candidate_g_vectors(m_eff: np.ndarray) -> np.ndarray:
    """{g ∈ Z³ : g·(M_eff^-1)^T ∈ [0,1)³}, 恰 det(M) 个。

    基本区域判据用 (M^-1)^T (倒空间用 M^-T), 与 prim_from_super 保持一致。

    搜索范围由 **M 的行和界**给出: 候选 g 满足 g·M^-T = f ∈ [0,1)³,
    即 g = f·M^T, 故 g_i = Σ_j f_j·M_ij 的取值范围是
    [Σ_j min(0,M_ij), Σ_j max(0,M_ij)] (M 的第 i 行)。
    用 max|M| 给界会漏掉离对角元素大的矩阵(莫尔型超胞)的候选 ——
    实测随机整数 M 的失败率随 |M| 增大: |M| ~ 3 时 ~9%, |M| ~ 30 时 ~93%;
    换成行和界后降到 0。(unfold.candidate_g_for_k 用同一界, 两处必须保持一致。)
    """
    m = np.asarray(m_eff)
    m_f = m.astype(float)
    inv = np.linalg.inv(m_f)
    det = int(round(abs(np.linalg.det(m_f))))
    hi = np.clip(m, 0, None).sum(axis=1)     # 每行正部分之和 -> g_i 上界
    lo = np.clip(-m, 0, None).sum(axis=1)    # 每行负部分之和 -> g_i 下界
    # 逐轴区间外扩一格作数值余量(边界候选本身会被分数判据挡掉)
    axes = [np.arange(-lo[i] - 1, hi[i] + 2, dtype=int) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frac = grid @ inv.T
    keep = np.all(frac >= -1e-9, axis=1) & np.all(frac < 1.0 - 1e-9, axis=1)
    out = grid[keep]
    if out.shape[0] != det:
        rng_desc = "×".join(f"[{-lo[i] - 1},{hi[i] + 1}]" for i in range(3))
        raise ValueError(
            f"候选 G 数 {out.shape[0]} != 期望 {det} 个 "
            f"(逐轴搜索区间 {rng_desc}, 由 M_eff 行和界给出) —— "
            "整数可逆的 m_eff 不该出现此错: 请检查 m_eff 是否为整数矩阵、是否奇异")
    return out.astype(int)


@dataclass(frozen=True)
class SymmetryOps:
    rotations: np.ndarray
    translations: np.ndarray

    def apply(self, k_prim: np.ndarray, op_index: int) -> np.ndarray:
        """对称操作作用到**原胞分数坐标**的 k 上(行向量约定)。

        k' = k @ R^-1

        ⚠ 倒空间的伴随是 **R^-1**, 不是 R.T: 分数基下的算符不是正交阵,
        "R 的转置 = R 的逆"只对笛卡尔正交阵成立。笛卡尔几何真值裁决
        (12 个操作 × 多个 k): k@R^-1 一致 48/48, k@R.T 只有 16/48。
        见 docs/algorithms.md §1.2 与 tests/test_geometry.py 的回归测试。

        ⚠ **实空间平移 t 不作用到 k 上**: 空间群操作 {R|t} 把 Bloch 态
        |k⟩ 映到 |Rk⟩(t 只贡献相位 e^{ik·t}, 不改变约化 k)。把 t 加到 k 上
        会在非简单空间群/原点偏离时丢掉一半操作(实测 1H-NbSe₂ 的
        t=(0,0,0.997) 使 12 个操作只剩 6 个可用, 背景退化成二重)。
        ``translations`` 只保留作记录/实空间用途。
        """
        r = self.rotations[op_index]
        return np.mod(k_prim @ rotation_inverse(r), 1.0)


def cartesian_rotations(ops: SymmetryOps, b_prim: np.ndarray) -> np.ndarray:
    """点群操作在**笛卡尔**坐标下的矩阵。

    ``R_cart = Aᵀ R A⁻ᵀ``, 其中 ``A = 2π(B⁻¹)ᵀ`` 是实空间基矢(行 = 基矢)。
    解释: 列向量写法 v = Aᵀ s、spglib 的分数旋转 s' = R s ⇒ v' = Aᵀ R A⁻ᵀ v,
    故 R_cart = Aᵀ R A⁻ᵀ; 只有它是正交阵(旧式 A R A⁻¹ 在非立方晶格上不正交)。

    ⚠ **不要在分数基上判断几何**: 分数基下的 R 不是正交阵(它只是整数阵),
      而且 k 的 mod 1 包装会把**方向**的相等判断毁掉(方向不是格矢)。
    """
    b = np.asarray(b_prim, dtype=float)
    a_mat = 2.0 * np.pi * np.linalg.inv(b).T
    a_inv = np.linalg.inv(a_mat)
    rot = np.asarray(ops.rotations, dtype=float)
    return np.einsum("ij,njk,kl->nil", a_mat.T, rot, a_inv.T)


def ops_preserving_magnetization(ops: SymmetryOps, b_prim: np.ndarray,
                                  m_hat=(0.0, 0.0, 1.0), *,
                                  allow_sign_flip: bool = False,
                                  tol: float = 1e-6) -> SymmetryOps:
    """选出把**磁化方向**映到自身(可选反号)的操作。

    ⚠ **磁矩是赝矢量**: 镜像(m→−m 的反射)会把磁矩**翻转** ⇒
      ``m' = det(R)·R·m``, 不是 ``R·m``。用极向量判据会把"翻转磁矩的
      镜面"当成保持磁化的操作 ⇒ 自旋分辨的谱被混在一起(实测 fcc 沿 z:
      极向量判据选出 8 个操作, 其中 **4 个是翻转磁矩的镜面** ✗)。

    * ``allow_sign_flip=False``(自旋分辨的谱): 要求 ``m' = +m`` ——
      翻转磁矩的操作把自旋↑映到自旋↓ ⇒ 不能参与平均;
    * ``allow_sign_flip=True``(自旋求和的**总谱**): 要求 ``m' = ±m`` ——
      翻转磁矩的操作把 ↑ 映到 ↓, 但**总和不变** ⇒ 总谱可以在这个子群里
      对称化。

    ⚠ 磁化有序的态**不是**原胞点群的全部操作下的不变态(那些把 m 映到别的
      方向的操作会把态映到另一个态)⇒ 总谱也**不能**用完整点群对称化。
    """
    b = np.asarray(b_prim, dtype=float)
    m = np.asarray(m_hat, dtype=float)
    norm = float(np.linalg.norm(m))
    if norm < 1e-12:
        raise ValueError("磁化方向不能为零向量")
    m = m / norm
    r_cart = cartesian_rotations(ops, b)
    keep = []
    for i, rc in enumerate(r_cart):
        det = float(np.linalg.det(rc))
        m2 = det * (rc @ m)          # 赝矢量的变换
        if np.linalg.norm(m2 - m) < tol:
            keep.append(i)
        elif allow_sign_flip and np.linalg.norm(m2 + m) < tol:
            keep.append(i)
    if not keep:
        raise ValueError("没有保持该磁化方向的操作 —— 检查点群与方向")
    rot = np.asarray(ops.rotations)[keep]
    tra = np.asarray(ops.translations)[keep]
    return SymmetryOps(rot, tra)


def ops_preserving_plane(ops: SymmetryOps, plane_axis: int = 2,
                          frac: float = 0.0, tol: float = 1e-8) -> SymmetryOps:
    """选出把某个**分数坐标平面**映到自身的操作。

    切片平面 = 分数坐标的第 ``plane_axis`` 个分量恒定 ⇒ 操作必须把该分量
    映到 ±它(第三列 = ±e_axis)。

    ``frac`` = 该分量在切片上的取值(分数坐标): 只有当 ``frac ≡ 0`` 或
    ``frac ≡ 0.5`` 时, ``-frac ≡ frac`` ⇒ 反号也把切片映到自身; 其余取值
    下只有 ``+e_axis`` 才行(把别的 kz 层的点混进来就等于把不同平面平均)。
    """
    axis = int(plane_axis)
    sel = []
    same = abs(frac - round(frac)) < tol
    half = abs(abs(frac - round(frac)) - 0.5) < tol
    for i, r in enumerate(np.asarray(ops.rotations)):
        col = r[:, axis]
        ok = (abs(float(col[axis]) - 1.0) < tol
              and all(abs(float(col[j])) < tol for j in range(3) if j != axis))
        if not ok and (same or half):
            ok = (abs(float(col[axis]) + 1.0) < tol
                  and all(abs(float(col[j])) < tol for j in range(3) if j != axis))
        if ok:
            sel.append(i)
    rot = np.asarray(ops.rotations)[sel]
    tra = np.asarray(ops.translations)[sel]
    return SymmetryOps(rot, tra)


def rotation_inverse(r: np.ndarray) -> np.ndarray:
    """整数阵 R 的**精确**逆(仍是整数阵)。

    R 是幺模整数阵(对称操作的旋转部分)⇒ R^-1 也是整数阵, 故用
    "浮点 inv 再取整"求它是精确的(不是近似)。不用 ``np.linalg.inv`` 直接返回
    浮点: 大分量下会丢精度, 而这里的下游全是整数性判据。
    """
    r_int = np.asarray(r)
    inv = np.round(np.linalg.inv(r_int.astype(float))).astype(int)
    if not np.allclose(inv @ r_int, np.eye(3, dtype=int), atol=1e-6):
        raise ValueError(
            f"R 不是幺模整数阵, 求不出整数逆: R={r_int.tolist()}")
    return inv


def common_symmetry_ops_detailed(prim: Structure, m_eff: np.ndarray,
                                 symprec: float = 1e-5):
    """原胞对称操作中, 同时也是超胞对称的那些 —— 并报告**被剔除**的操作。

    判据 (行约定):  M^-T R M^T 为整数矩阵 (该旋转把超胞晶格映到自身)。
    spglib 的 R 是列向量约定 (x' = R x), 故超胞基底下的旋转是 M^-T R M^T;
    行向量约定下才是 M R M^-1 (对称 M 时两者恒等)。

    平移**不参与**筛选: spglib 给的 t 是模原胞格矢的代表元 (C3^2 的代表元是
    (1,0,0)), 换基底后 t·M^-1 未必是整数 —— 用它筛选会误删操作, 得到不成群的
    集合 (C3 在内而 C3^2 不在)。平移只需是原胞晶格平移 (spglib 已保证),
    而 A(k,E) 对整个原胞点群不变。

    返回 (ops, dropped): dropped 是 [(旋转, 平移, 原因), ...], 供 `info`
    打印"保留 N / 剔除 M(原因: …)"(spec §7)。
    """
    import spglib

    # spglib 的 cell = (lattice, positions, numbers): lattice 行=基矢, positions 分数坐标
    cell = (prim.lattice, prim.positions, _species_ids(prim.species))
    # spglib >= 2.0: get_symmetry 返回 dict(rotations/translations/equivalent_atoms)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    rotations = sym["rotations"]
    translations = sym["translations"]
    m = np.asarray(m_eff, dtype=float)
    inv = np.linalg.inv(m)
    keep_r, keep_t = [], []
    dropped = []
    for r, t in zip(rotations, translations):
        r_sc = inv.T @ r.astype(float) @ m.T
        if not np.allclose(r_sc, np.round(r_sc), atol=1e-6):
            dropped.append((r.astype(int), _harden_translation(t),
                            "M^-T·R·M^T 在超胞基底非整数 —— 该旋转不保持超胞晶格"))
            continue        # 旋转在超胞基底非整数 -> 该操作不保持超胞晶格
        keep_r.append(r.astype(int))
        keep_t.append(_harden_translation(t))
    if not keep_r:
        raise ValueError("未找到任何公共对称操作")
    return SymmetryOps(np.array(keep_r), np.array(keep_t)), dropped


def common_symmetry_ops(prim: Structure, m_eff: np.ndarray,
                        symprec: float = 1e-5) -> SymmetryOps:
    """原胞对称操作中, 同时也是超胞对称的那些(只返回保留的操作)。"""
    ops, _dropped = common_symmetry_ops_detailed(prim, m_eff, symprec)
    return ops


def primitive_symmetry_ops(prim: Structure, symprec: float = 1e-5) -> SymmetryOps:
    """原胞的**完整**点群(spglib 给的全部对称操作), 不按超胞变换过滤。

    与 ``common_symmetry_ops`` 的区别 —— 后者只保留"同时也是超胞对称"的操作
    (判据 ``M^-T·R·M^T ∈ Z³``)⇒ **破坏对称性的超胞**只剩下一小部分
    (实测 1T-TaS2 的 M=diag(3,1,1): 12 个操作里只剩 4 个)⇒ 用它做对称化
    只能恢复那个更小的对称性, 六重对称恢复不了。

    ⇒ 本函数给的是**原胞自己的**点群。原胞的谱函数按构造就在这个点群下
    不变, 所以把展开谱投影到"在这个点群下不变"的子空间是**有物理依据**的
    (见 docs/algorithms.md §15.8)—— 任何超胞 M 都能这样折回原胞的对称性。

    * **只保留整数旋转矩阵**: 非整数矩阵无法作用在分数坐标上
      (``rotation_inverse`` 要求幺模整数阵)。spglib 在原胞基底下给的就是
      整数阵, 这一步是防御性的(传入的"原胞"若其实不是原胞, 分数旋转会
      被这里挡掉而不是在下游静默算错)。
    * **平移分量保留**: spglib 给的是模原胞格矢的代表元(C3² 的代表元是
      ``(1,0,0)``), ``_harden_translation`` 把接近 0/1 的分量吸附到 0。
      平移不参与任何筛选(见 ``common_symmetry_ops_detailed`` 的说明)。
    """
    import spglib

    cell = (prim.lattice, prim.positions, _species_ids(prim.species))
    sym = spglib.get_symmetry(cell, symprec=symprec)
    keep_r, keep_t = [], []
    for r, t in zip(sym["rotations"], sym["translations"]):
        r_int = np.asarray(r)
        if not np.allclose(r_int, np.round(r_int), atol=1e-6):
            continue                    # 非整数旋转: 无法作用在分数坐标上
        keep_r.append(r_int.astype(int))
        keep_t.append(_harden_translation(t))
    if not keep_r:
        raise ValueError(
            "原胞点群为空(spglib 一个整数旋转都没给) —— 检查结构文件与 "
            f"symprec={symprec}")
    return SymmetryOps(np.array(keep_r), np.array(keep_t))


def _harden_translation(t: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """平移归一化到 [0,1)³, 并把接近 0/1 的分量吸附到 0。

    spglib 给 C3^2 的代表元是 t=(0.9999999999999999, 0, 0) —— 与 0 等价但
    数值上 != 0; 原样存下, 下游按 int(mod(t*n,1)*n) 做网格检查会静默错一格。
    """
    t_mod = np.mod(np.asarray(t, dtype=float), 1.0)
    return np.where(t_mod > 1.0 - tol, 0.0, t_mod)


def _species_ids(species: Tuple[str, ...]) -> np.ndarray:
    uniq = sorted(set(species))
    index = {s: i + 1 for i, s in enumerate(uniq)}
    return np.array([index[s] for s in species], dtype=int)
