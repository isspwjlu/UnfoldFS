"""平面波路线的超胞能带反折叠 (Popescu--Zunger 平面波构造)。

**本模块只保留平面波路线** —— 旧的 Bloch-character 投影路线(PROCAR 分波 +
副本相位还原平均 + 相位约定择优)已于 2026-11-29 移除; 严格谱权重只有
平面波构造能给出(分波基非正交不完备, 见 :mod:`unfoldfs.pwunfold` 的模块
文档与 docs/algorithms.md §17)。

公式 (Popescu & Zunger, PRB **85**, 085201 (2012), 附录 Eq. (A8))::

    P_{Km}(k0) = Σ_g |C_{Km}(g + k0 - K)|²,   g 跑遍原胞倒格矢 G_prim

* 权重是**严格的谱权重**(平面波基正交完备);
* **没有相位约定** —— 权重是模方, 与超胞态的整体相位无关;
* **没有"代表原子平均"这一步** ⇒ 没有那一步带来的协变性破缺;
* **不需要原子对应**(缺陷/合金超胞同样适用)。

实现细节(等价类划分、完备性恒等式)见 :mod:`unfoldfs.pwunfold`。

约定(与 geometry.py 一致):

* 晶格行 = 实矢量; 倒格矢行 = 倒矢量(含 2π);
* 超胞 k(分数) K 与原胞 k(分数) k' 的关系: ``k' = (K + g)·(M^-1)^T``
  (倒空间用 M^-T); 候选 g **逐 k 计算** —— 一般 M 下候选集随 K 平移,
  用固定 gset 会给出错误的候选;
* 原胞 k 全部用 EIGENVAL 的分数坐标。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import sys
from typing import List, Optional, Tuple

import numpy as np

from .geometry import Transform, periodic_distance
from .pwunfold import plane_wave_weights
from .vaspio import BandData
from .wfc import iter_wavecar_kpoints, read_wavecar_header, wavecar_k_list

__all__ = [
    "UnfoldedResult", "DominanceReport", "candidate_g_for_k",
    "unfold_supercell_plane_waves",
]

# 单 G 主导度下限: 低于此值说明态没有被集中到唯一一个候选 G 上 -> 展开不可信
MIN_DOMINANCE = 0.5

# 统计每态主导度时的最小总权重
_MIN_STATE_WEIGHT = 1e-12

# "好"的每态主导度阈值(真实 VASP 数据实测 0.85~1.0)
DOMINANCE_GOOD = 0.85

# 平面波路线: 平面波归入候选等价类的残差容差(分数坐标的周期距离)
_PW_CLASS_TOL = 1e-6

# 平面波路线: 完备性 Σ_j w_j = 1 的容差(候选集是平面波基的划分 ⇒ 必为 1)
_PW_COMPLETENESS_TOL = 1e-6

# k 点匹配容差(分数坐标, 周期距离)
_K_TOL = 1e-5


@dataclass(frozen=True)
class DominanceReport:
    """单 G 主导度的分布。

    分布(全量权重 pass 上, 每个 (k,带) 是一个"态"):
        mean / min / median     主导度的均值 / 最小 / 中位数
        frac_above_good         主导度 > DOMINANCE_GOOD(=0.85) 的态占比

    平面波路线**没有相位约定**, 也就没有"约定择优"的判别性诊断
    (旧的 scores/margin/degenerate 字段随轨道投影路线一起移除)。
    """

    mean: float = float("nan")
    min: float = float("nan")
    median: float = float("nan")
    frac_above_good: float = float("nan")


@dataclass(frozen=True)
class UnfoldedResult:
    """一个超胞 k 点集合的展开结果。

    k_cand   (n_k, detM, 3)  每个计算点的候选原胞 k(分数坐标)
    energies (n_k, detM, n_band_eff)  候选内按能量升序排列的带能量
    weights  (n_k, detM, n_band_eff)  对应权重; 补位处权重 0、能量 +inf
    valid    (n_k, detM, n_band_eff)  有效位掩码: 补位槽为 False
             (下游若对带轴做 argmin/求最小值, 必须用它排除 +inf 补位槽)
    """

    k_cand: np.ndarray
    energies: np.ndarray
    weights: np.ndarray
    dominance: float = float("nan")   # 单 G 主导度(均值)
    valid: Optional[np.ndarray] = None
    dominance_report: Optional[DominanceReport] = None
    # --- 经典展开能带图需要的**完整**带表(可选) ---
    band_energies: Optional[np.ndarray] = None   # (n_k, n_band) 全部超胞带能量
    band_weights: Optional[np.ndarray] = None    # (n_k, detM, n_band)
    #   每条超胞带在**每个**候选通道上的权重(不是只保留归属到该候选的那些带)
    band_spin: Optional[np.ndarray] = None       # (n_k, detM, n_band_eff)
    #   **重组后**每条带的自旋分量号(0/1); 非磁性体系为 None。
    #   与 energies/weights 同形 ⇒ 下游按自旋切片即可拿到自旋分辨的谱函数。


def candidate_g_for_k(k_super_frac: np.ndarray, m_eff: np.ndarray,
                      m_inv_T: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """使 (K+g)·(M^-1)^T 落在原胞第一布里渊区 [0,1)³ 的整数 g(恰 det(M) 个)。

    一般 M 下候选集**随 K 平移**(fixture 的 M=diag(3,3,1) 恰好与 K 无关),
    故不能用固定的全局 gset。

    搜索范围用 |M| 的**行和**给界: 由 (K+g)·(M^-1)^T ∈ [0,1)³ 可得
    K+g = v·M^T (v ∈ [0,1)³), 即 u_j = Σ_i v_i·M_ji, 故 |g_j| ≤ Σ_i|M_ji| + 1。
    用 max|M| 给界会漏掉离对角元素大的矩阵的候选(实测 300 个随机 M 中有 ~11%
    漏候选, 行和界后降到 0)。

    入口先把 K 折回 [0,1)³(``k = k % 1``): 上面那条界隐含 K ∈ [0,1)³ 的假设,
    K 落在第一布里渊区之外时(如 -0.2 / 10.3)候选会落在搜索范围之外而找不到。
    折回不改变候选的**分数值**: K -> K+n(整数) 时候选集平移 g -> g-n, 而
    (K+n+g-n)·(M^-1)^T ≡ (K+g)·(M^-1)^T; 相位项也用同一个折回后的 K
    (见 ``_candidate_k``), 保证候选集合与相位自洽。
    """
    m = np.asarray(m_eff, dtype=float)
    k = np.mod(np.asarray(k_super_frac, dtype=float), 1.0)
    m_inv_T = np.asarray(m_inv_T, dtype=float)
    spans = np.abs(m).sum(axis=1).astype(int) + 1          # 每轴的行和界
    axes = [np.arange(-s, s + 1, dtype=int) for s in spans]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"),
                    axis=-1).reshape(-1, 3)
    frac = (k + grid) @ m_inv_T
    keep = np.all(frac >= -tol, axis=1) & np.all(frac < 1.0 - tol, axis=1)
    out = grid[keep]
    det = int(round(abs(np.linalg.det(m))))
    if out.shape[0] != det:
        raise ValueError(
            f"k={k.tolist()} 的候选 G 数 {out.shape[0]} != det(M)={det}")
    return out.astype(int)


def _candidate_k(k_super_frac: np.ndarray, m_eff: np.ndarray,
                 m_inv_T: np.ndarray, b_prim: np.ndarray,
                 b_super: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """候选 g、候选原胞 k(分数) 与 (k'−K) 的笛卡尔差。"""
    g = candidate_g_for_k(k_super_frac, m_eff, m_inv_T)
    # 与 candidate_g_for_k 用**同一个** K(折回 [0,1)³) —— 否则候选集合与
    # 相位项不自洽(VASP 的 KPOINTS 本身就在 [0,1)³ 内, 此时折回是恒等变换)。
    k = np.mod(np.asarray(k_super_frac, dtype=float), 1.0)
    k_frac = (k + g) @ m_inv_T
    k_cart = k_frac @ b_prim
    k_super_cart = k @ b_super
    return g, k_frac, k_cart - k_super_cart


def _dominance(w: np.ndarray) -> np.ndarray:
    """每条带在候选 G 上的单 G 主导度 max(w)/sum(w); w 的形状是 (..., detM, nb)。"""
    tot = w.sum(axis=-2)
    mx = w.max(axis=-2)
    out = np.zeros_like(tot)
    ok = tot > 0
    out[ok] = mx[ok] / tot[ok]
    return out


def _check_transform(tr: Transform, m_eff: np.ndarray) -> None:
    if not np.allclose(np.asarray(tr.m_eff, dtype=float),
                       np.asarray(m_eff, dtype=float)):
        raise ValueError(
            "tr.m_eff 与 m_eff 不一致 —— 候选 G 与相位都依赖变换矩阵, "
            "两者必须相同")


def _match_k(target: np.ndarray, source: np.ndarray,
             tol: float = _K_TOL) -> np.ndarray:
    """把 target 的每个 k 匹配到 source 中周期距离最近的 k(下标), **一一分配**。

    匹配必须**单射**: 两个不同的目标 k 不能落到同一个源 k 上 ——
    否则会静默复用同一组系数, 展开结果悄悄错掉。源 k 点集合缺一个点时,
    这里报"塌缩"而不是笼统的"找不到"。

    ⚠ 按距离升序做**贪心一一分配**, 而不是对每个目标各取一次 argmin:
    路径的公共端点(如 vaspkit 的 Γ 在 Γ-X-M-Γ-Y 里出现 6 次)在 target 与
    source 里都是重复点 —— 各取 argmin 会让所有重复点全部塌缩到第一个同值
    源点, 其余同值源点永远匹配不上(实测 La3Ni2O7: 8 个 k 报"没有匹配到")。
    一一分配让重复组按出现顺序依次配对, 同时保留单射保护。
    """
    t = np.mod(np.atleast_2d(np.asarray(target, dtype=float)), 1.0)
    s = np.mod(np.atleast_2d(np.asarray(source, dtype=float)), 1.0)
    dist = periodic_distance(t, s)                # (n_target, n_source)
    n_t, n_s = dist.shape
    idx = np.full(n_t, -1, dtype=int)
    used = np.zeros(n_s, dtype=bool)
    for f in np.argsort(dist, axis=None, kind="stable"):
        i, j = divmod(int(f), n_s)
        if idx[i] >= 0 or used[j]:
            continue
        if dist[i, j] > tol:
            break                                 # 剩下的只会更远
        idx[i] = j
        used[j] = True
    bad = np.nonzero(idx < 0)[0]
    if not bad.size:
        return idx
    i = int(bad[0])
    # 区分两种失败: 最近的那个源点被别的目标占走了(塌缩) vs 根本没有源点
    jmin = int(dist[i].argmin())
    holders = np.nonzero(idx == jmin)[0]
    holders = holders[holders != i]
    if holders.size:
        j2 = int(holders[0])
        raise ValueError(
            f"两个不同的目标 k ({t[j2].tolist()} 与 {t[i].tolist()}) 匹配到了"
            f"同一个源 k(下标 {jmin}) —— 匹配发生塌缩, 会静默复用同一"
            "组系数; 检查 EIGENVAL/WAVECAR 的 k 点集合是否有重复或缺失")
    raise ValueError(
        f"k 点 {np.asarray(target, dtype=float)[i].tolist()} 在 "
        "EIGENVAL/WAVECAR 里找不到(周期距离 "
        f"{float(dist[i].min()):.2e} > {tol:.0e}) —— k 点集合与计算结果不一致")


def _match_distances(target: np.ndarray, source: np.ndarray,
                     idx: np.ndarray) -> np.ndarray:
    """``_match_k`` 给出的配对 (target[i] ↔ source[idx[i]]) 的周期距离。"""
    t = np.mod(np.atleast_2d(np.asarray(target, dtype=float)), 1.0)
    s = np.mod(np.atleast_2d(np.asarray(source, dtype=float)), 1.0)[idx]
    d = np.abs(t - s)
    d = np.minimum(d, 1.0 - d)
    return np.linalg.norm(d, axis=1)


def _band_slot_table(band, band_idx, n_k: int, nspin: int,
                     n_per_spin: int) -> np.ndarray:
    """(自旋, 该自旋内的带号) -> EIGENVAL 带轴下标 的映射表。

    返回 (n_k, nspin, n_per_spin) 的整数数组; -1 表示该槽不存在。

    非自旋时退化成恒等映射(EIGENVAL 的带轴就是 WAVECAR 的带轴)。
    """
    if nspin == 1:
        tab = np.tile(np.arange(n_per_spin)[None, None, :], (n_k, 1, 1))
        return tab.astype(int)
    bs = np.asarray(band.band_spin)[band_idx]            # (n_k, n_total)
    bi = np.asarray(band.band_index_in_spin)[band_idx]    # (n_k, n_total)
    tab = np.full((n_k, nspin, n_per_spin), -1, dtype=int)
    for k in range(n_k):
        for slot in range(bs.shape[1]):
            s = int(bs[k, slot])
            b = int(bi[k, slot])
            if 0 <= s < nspin and 0 <= b < n_per_spin:
                tab[k, s, b] = slot
    return tab


def _place_spin_weights(w, comp, w_best, completeness, slot_of, j, kp,
                         nspin_wc: int, n_per_spin: int,
                         n_band_use: int, band=None, band_idx=None,
                         magnetic: bool = False,
                         eig_tol: float = 1e-3,
                         eig_rel_tol: float = 0.0) -> None:
    """把一个 (自旋, k) 的权重放进 EIGENVAL 的带轴槽位, 并核对特征值。

    * 共线磁性: WAVECAR 的第 s 个自旋分量的第 b 条带 -> EIGENVAL 的
      (spin=s, 带号=b) 槽。
    * 非共线磁性: WAVECAR 只有一个分量, 但它的 nbands 是**总数**, 前半是
      自旋 0、后半是自旋 1。

    循环上界取 ``min(WAVECAR 带数, n_band_use)`` —— EIGENVAL 带数比 WAVECAR
    少时(合成/截断文件允许 WAVECAR 带数更多)只处理 EIGENVAL 有的那些带;
    非自旋时 WAVECAR 带数少于 EIGENVAL 仍由调用方的前置检查拦住。

    特征值核对: WAVECAR 头记录里带着该 k 的特征值, 必须与 EIGENVAL 对应
    槽位的能量一致 —— 这是"自旋分段方式理解错了"的唯一兜底, 不一致就报错
    而不是静默算错。``eig_tol`` 是绝对容差, ``eig_rel_tol`` 是相对容差
    (按 max(1, |E_ref|) 计): 默认 1e-3 eV / 0; 只有晶格不自洽(匹配到的 k
    与真实计算的 k 有偏差)时调用方才放宽 ``eig_rel_tol``。
    """
    nb_wc = w.shape[1]
    nb_use = min(int(nb_wc), int(n_band_use))
    if nspin_wc > 1:
        spin = int(kp.spin)
        if spin >= slot_of.shape[1]:
            raise ValueError(
                "WAVECAR 的自旋分量 %d 超出 EIGENVAL 的 %d 个分量 —— "
                "两个文件不自洽" % (spin, slot_of.shape[1]))
        for b in range(nb_use):
            if b >= n_per_spin:
                raise ValueError(
                    "WAVECAR 自旋分量 %d 有 %d 条带, 超过每自旋的 %d 条 —— "
                    "两个文件不自洽" % (spin, nb_wc, n_per_spin))
            slot = int(slot_of[j, spin, b])
            if slot < 0:
                raise ValueError(
                    "EIGENVAL 里找不到 (自旋 %d, 带 %d) 对应的带槽 —— "
                    "两个文件的带结构不符" % (spin, b))
            w_best[j, :, slot] = w[:, b]
            completeness[j, slot] = comp[b]
    else:
        for b in range(nb_use):
            if b < n_per_spin:
                spin, bb = 0, b
            else:
                spin, bb = 1, b - n_per_spin
            if spin >= slot_of.shape[1] or bb >= slot_of.shape[2]:
                raise ValueError(
                    "WAVECAR 的第 %d 条带超出了 EIGENVAL 的自旋/带结构 —— "
                    "两个文件不自洽" % b)
            slot = int(slot_of[j, spin, bb])
            if slot < 0:
                raise ValueError(
                    "EIGENVAL 里找不到 (自旋 %d, 带 %d) 对应的带槽 —— "
                    "两个文件的带结构不符" % (spin, bb))
            w_best[j, :, slot] = w[:, b]
            completeness[j, slot] = comp[b]
    # ---- 特征值交叉核对(兜底): **只对磁性路径**做。
    #   非自旋时两文件的带轴顺序唯一, 不存在分段歧义; 磁性时 EIGENVAL 与
    #   WAVECAR 的自旋分段方式不同(前者每 k 块内分段, 后者全局按分量排),
    #   一旦理解错就会把自旋错配 —— 这正是特征值核对要抓的。
    eig = getattr(kp, "energies", None)
    if eig is not None and band is not None and band_idx is not None and magnetic:
        for b in range(nb_use):
            if b < n_per_spin:
                spin, bb = (int(kp.spin), b) if nspin_wc > 1 else (0, b)
            else:
                spin, bb = (1, b - n_per_spin)
            if spin >= slot_of.shape[1] or bb >= slot_of.shape[2]:
                continue
            slot = int(slot_of[j, spin, bb])
            if slot < 0:
                continue
            ref = _eig_energy_at(band, band_idx, j, slot)
            if not np.isfinite(ref):
                continue
            d = abs(float(eig[b]) - float(ref))
            tol = max(float(eig_tol),
                      float(eig_rel_tol) * max(1.0, abs(ref)))
            if d > tol:
                raise ValueError(
                    "WAVECAR 与 EIGENVAL 的带对不上: k=%d 自旋=%d 带=%d 处 "
                    "WAVECAR 特征值 %.6f eV, EIGENVAL %.6f eV (差 %.2e eV) —— "
                    "两个文件的自旋分段方式或带序不一致"
                    % (j, spin, bb, float(eig[b]), float(ref), d))


def _eig_energy_at(band, band_idx, j: int, slot: int) -> float:
    """EIGENVAL 在 k_list 位置 j、带槽 slot 处的能量。"""
    e = np.asarray(band.energies, dtype=float)
    try:
        return float(e[band_idx[j], slot])
    except (IndexError, ValueError):
        return float("nan")


def _pack_unfolded(w_best, band, band_idx, k_list, m_eff, tr, b_prim, b_super,
                   strict_dominance,
                   min_dominance: float = MIN_DOMINANCE) -> UnfoldedResult:
    """主导度统计 + 候选重组 + 打包。

    w_best : (n_k, det_m, n_band) 每个候选原胞动量上的谱权重

    ``min_dominance``: 单 G 主导度的下限(硬错)。默认 0.5。对**破坏平移对称**
    的态(CDW、缺陷超胞)要放宽 —— 那里的主导度低是**态的性质**(态不是原胞
    平移的本征态), 不是展开的数值失败。
    """
    n_k, det_m, _ = w_best.shape
    # --- 每态主导度的分布 + 聚合下限(硬错)
    dom = _dominance(w_best)                       # (n_k, n_band)
    states = dom[w_best.sum(axis=1) > 0]
    if states.size == 0:
        raise ValueError("所有候选的权重都是 0 —— 展开结果为空")
    dominance = float(states.mean())
    if dominance < min_dominance:
        raise ValueError(
            f"全量展开的平均单 G 主导度 {dominance:.4f} < {min_dominance} —— "
            "展开没有把态集中到唯一一个候选 G 上, 谱函数不可信"
            "(对破坏平移对称的态可放宽 --min-dominance)")
    report = DominanceReport(mean=dominance, min=float(states.min()),
                             median=float(np.median(states)),
                             frac_above_good=float(np.mean(states > DOMINANCE_GOOD)))
    if strict_dominance and float(states.min()) < min_dominance:
        raise ValueError(
            f"严格每态主导度下限: 最差的态只有 {states.min():.4f} < "
            f"{min_dominance} —— 展开把态摊到了多个候选 G 上, 谱函数不可信")

    n_band = w_best.shape[2]
    e_all = np.asarray(band.energies, dtype=float)[band_idx, :n_band]
    k_cand = np.zeros((n_k, det_m, 3))
    for ik in range(n_k):
        _, k_frac, _ = _candidate_k(k_list[ik], m_eff, tr.m_inv.T,
                                    b_prim, b_super)
        k_cand[ik] = k_frac

    # 候选重组: 每条带归属到权重最大的候选, 候选内按能量升序
    assign = w_best.argmax(axis=1)                  # (n_k, n_band)
    nonzero = w_best.sum(axis=1) > 0
    per_cand: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    counts = np.zeros((n_k, det_m), dtype=int)
    for ik in range(n_k):
        row = []
        for j in range(det_m):
            sel = np.nonzero((assign[ik] == j) & nonzero[ik])[0]
            order = sel[np.argsort(e_all[ik, sel], kind="stable")]
            row.append((e_all[ik, order], w_best[ik, j, order]))
            counts[ik, j] = order.size
        per_cand.append(row)
    n_band_eff = int(counts.max())
    energies = np.full((n_k, det_m, n_band_eff), np.inf)
    weights = np.zeros((n_k, det_m, n_band_eff))
    valid = np.zeros((n_k, det_m, n_band_eff), dtype=bool)
    # 自旋标签: 跟着重组走(重组后第 t 条带对应原始带 order[t])
    spin_raw = getattr(band, "band_spin", None)
    spin_out = (np.full((n_k, det_m, n_band_eff), -1, dtype=int)
                if spin_raw is not None else None)
    spin_by_cand: List[List[np.ndarray]] = []
    for ik in range(n_k):
        row = []
        for j in range(det_m):
            sel = np.nonzero((assign[ik] == j) & nonzero[ik])[0]
            order = sel[np.argsort(e_all[ik, sel], kind="stable")]
            row.append(order)
        spin_by_cand.append(row)
    for ik in range(n_k):
        for j in range(det_m):
            e, w = per_cand[ik][j]
            energies[ik, j, :e.size] = e
            weights[ik, j, :e.size] = w
            valid[ik, j, :e.size] = True
            if spin_out is not None:
                spin_out[ik, j, :e.size] = np.asarray(
                    spin_raw)[band_idx[ik], spin_by_cand[ik][j]]
    return UnfoldedResult(k_cand=k_cand, energies=energies, weights=weights,
                          dominance=dominance,
                          valid=valid, dominance_report=report,
                          band_energies=e_all, band_weights=w_best,
                          band_spin=spin_out)


def _plane_wave_primitive_coords(gidx: np.ndarray,
                                 m_inv_T: np.ndarray) -> np.ndarray:
    """平面波的整数索引 -> **原胞倒空间分数坐标**。

    超胞倒格矢基 B_sc = M^{-T} · B_prim(行向量约定) ⇒ 整数索引 n 的平面波,
    在原胞倒空间基下的分数坐标 = n · M^{-T}。
    """
    return gidx.astype(float) @ m_inv_T


def unfold_supercell_plane_waves(band: BandData, wavecar_path: str, tr: Transform,
                                  m_eff: np.ndarray, a_prim: np.ndarray,
                                  prim_cart: np.ndarray, b_prim: np.ndarray,
                                  b_super: np.ndarray, k_super_list: np.ndarray,
                                  strict_dominance: bool = False,
                                  min_dominance: float = MIN_DOMINANCE,
                                  k_tol: float = _K_TOL,
                                  eig_tol: float = 1e-3
                                  ) -> UnfoldedResult:
    """平面波路线: 严格谱权重 w(k') = Σ_g |C(g + k' - K)|²。

    公式出自 Popescu & Zunger, PRB **85**, 085201 (2012) 附录 Eq. (A8);
    实现细节见 :mod:`unfoldfs.pwunfold`。

    * 权重是**严格的谱权重**(平面波基正交完备)而不是相对量;
    * **没有相位约定**: 权重是模方, 与超胞态的整体相位无关 ⇒ 不做约定择优;
    * **没有"代表原子平均"这一步** ⇒ 没有那一步带来的协变性破缺;
    * **不需要原子对应** —— 缺陷/合金/畸变超胞同样适用。

    WAVECAR 的 k 点顺序**不假定**与 EIGENVAL 相同: WAVECAR 头里带的是**分数** k
    (超胞晶体坐标, 与 EIGENVAL 同约定), 直接与 k 列表逐点做周期距离匹配;
    EIGENVAL 的行序也通过同一份 k 列表匹配 ⇒ 系数与能量在同一个 k 上对齐。

    det(M) == 1 时没有展开可言, 直接报错(原胞直算的参考谱函数用
    ``scripts/analysis/primitive_reference.py`` 从原胞 EIGENVAL 直接构造,
    权重 = 1)。
    """
    _check_transform(tr, m_eff)
    if tr.det == 1:
        raise ValueError(
            "det(M) == 1 没有展开可言(原胞不需要反折叠)。原胞直算的参考谱函数"
            "请用 scripts/analysis/primitive_reference.py 从原胞 EIGENVAL 构造")
    k_list = np.atleast_2d(np.asarray(k_super_list, dtype=float))
    n_k = k_list.shape[0]
    n_band_eig = int(band.energies.shape[1])
    # EIGENVAL 的行序**不假定**与 grid_map.k_super 相同: k 点的物理身份由
    # 周期距离匹配给出。WAVECAR 的 k 也按同一份 k_list 匹配 ⇒ 两者的系数
    # 与能量在同一个 k 上对齐。
    band_idx = _match_k(k_list, band.kpoints, tol=k_tol)
    header = read_wavecar_header(wavecar_path, nkpts=n_k)
    nspin_eig = int(getattr(band, "nspin", 1))
    nspin_wc = max(1, int(header.nspin))
    if nspin_eig == 1 and nspin_wc > 1:
        raise ValueError(
            "WAVECAR 有 %d 个自旋分量, 而 EIGENVAL 是非自旋的 —— 两者必须出自"
            "同一次计算" % nspin_wc)
    if nspin_eig > 1 and nspin_wc == 1:
        # 非共线磁性: WAVECAR 的 nbands 已经是**总数**(两个自旋分量合在一个
        # 分量里), 而 EIGENVAL 里是每 k 2×NBANDS 条 ⇒ 每自旋带数减半
        if header.nbands != n_band_eig:
            raise ValueError(
                "WAVECAR 的 %d 条带与 EIGENVAL 的 %d 条总带不符 —— "
                "非共线磁性的 WAVECAR 与 EIGENVAL 必须出自同一次计算"
                % (header.nbands, n_band_eig))
        n_per_spin = n_band_eig // 2
    elif nspin_eig > 1:
        # 共线磁性: WAVECAR 每个自旋分量各有 nbands 条, EIGENVAL 是总带数
        n_per_spin = n_band_eig // 2
        if header.nbands != n_per_spin:
            raise ValueError(
                "WAVECAR 每个自旋分量有 %d 条带, 而 EIGENVAL 的总带数 %d "
                "对应每自旋 %d 条 —— 两者必须出自同一次计算"
                % (header.nbands, n_band_eig, n_per_spin))
    else:
        # 非自旋: 带轴顺序唯一(EIGENVAL 与 WAVECAR 都是带号顺序), 没有分段
        # 歧义 ⇒ 用原来的 min 语义(合成/截断的文件允许 WAVECAR 带数更多)
        n_per_spin = n_band_eig
        if header.nbands < n_band_eig:
            raise ValueError(
                "WAVECAR 只有 %d 条带, 少于 EIGENVAL 的 %d 条 —— WAVECAR 与 "
                "EIGENVAL 必须出自同一次计算" % (header.nbands, n_band_eig))
        n_band_use = min(header.nbands, n_band_eig)
    if nspin_eig > 1:
        n_band_use = n_band_eig
    # 特征值交叉核对容差: 公度算例 1e-3 eV; k 点匹配被放宽(k_tol 高于精确
    # 匹配的默认值)说明参考胞与超胞不自洽 ⇒ 匹配到的 k 与真实计算的 k 有
    # 偏差, 特征值差可达 ~1e-2 eV ⇒ 才放宽到 5%·max(1,|E_ref|) 并告警。
    _relax_eig = float(k_tol) > float(_K_TOL)
    _eig_rel_tol = 5e-2 if _relax_eig else 0.0
    if _relax_eig:
        print(
            "警告: k 点匹配容差放宽到 %.0e ⇒ WAVECAR/EIGENVAL 特征值交叉核对"
            "容差已放宽到 max(%.0e eV, 5%%·max(1 eV, |E_ref|))"
            "(|E_ref|=10 eV 时约 0.5 eV) —— 自旋/带序错配的兜底在此口径下变弱"
            % (float(k_tol), float(eig_tol)), file=sys.stderr)
    # 每个 k 的带槽映射: (自旋, 该自旋内的带号) -> EIGENVAL 带轴下标。
    # EIGENVAL 与 WAVECAR 的自旋分段方式不同(EIGENVAL 每个 k 块内分段,
    # WAVECAR 全局按自旋分量排), 直接展平会错位 ⇒ 用显式映射表。
    slot_of = _band_slot_table(band, band_idx, n_k, nspin_eig, n_per_spin)
    det_m = int(tr.det)
    m_inv_T = np.asarray(tr.m_inv, dtype=float).T
    w_best = np.zeros((n_k, det_m, n_band_use))
    completeness = np.zeros((n_k, n_band_use))
    matched = np.zeros(n_k, dtype=bool)
    n_matched = 0
    # WAVECAR 头里的 k 是**分数** k(超胞晶体坐标, 与 EIGENVAL 同一约定)。
    # 先只读所有 k 的头记录, 与 k 列表做**一一**分配 —— 路径的公共端点
    # (如 vaspkit 的 Γ 出现 6 次)在两边都是重复点: 逐个 argmin 会让它们全部
    # 塌缩到第一个同值点, 其余重复槽永远没有 matched。一一分配按出现顺序
    # 配对, 同时保留单射保护(源多于目标时多出的源不会被用到)。
    wc_k = wavecar_k_list(wavecar_path, header)
    wc_to_j = _match_k(wc_k, k_list, tol=k_tol)
    # 匹配距离告警: 容差放宽后, 偏差 > 1e-2 的配对要显式报出来(否则
    # 源点缺失会被静默配到远处的邻居)。
    _d_eig = _match_distances(k_list, band.kpoints, band_idx)
    _d_wc = _match_distances(wc_k, k_list, wc_to_j)
    _dmax = max(float(np.max(_d_eig)) if _d_eig.size else 0.0,
                float(np.max(_d_wc)) if _d_wc.size else 0.0)
    _nfar = int((_d_eig > 1e-2).sum() + (_d_wc > 1e-2).sum())
    if _dmax > 1e-2:
        print(
            "警告: k 点匹配的最大偏差 %.3e (> 1e-2; %d 个配对 > 1e-2, "
            "k_tol=%.0e) —— k 点集合只是'近似'一致, 请核对参考胞与超胞"
            % (_dmax, _nfar, float(k_tol)), file=sys.stderr)
    for kp in iter_wavecar_kpoints(wavecar_path, header):
        if kp.index >= n_k:
            break
        j = int(wc_to_j[kp.index])
        matched[j] = True
        k_wc = np.mod(np.asarray(kp.k_frac, dtype=float), 1.0)
        # 候选: 每个超胞 k 有 det(M) 个候选原胞 k'
        g_cand, _k_frac, _d_g = _candidate_k(k_wc, m_eff, m_inv_T, b_prim, b_super)
        # 等价类判定: 平面波 n 属于候选 j <=> (K+n)·M^{-T} ≡ k'_j·M^{-T} (mod 1)
        u = np.mod(_plane_wave_primitive_coords(kp.gvec, m_inv_T), 1.0)
        u_cand = np.mod(_plane_wave_primitive_coords(g_cand, m_inv_T), 1.0)
        dd = np.abs(u[:, None, :] - u_cand[None, :, :])
        dd = np.minimum(dd, 1.0 - dd).max(axis=2)          # (nplw, detM)
        labels = np.argmin(dd, axis=1)
        if float(dd.min(axis=1).max()) > _PW_CLASS_TOL:
            raise ValueError(
                "第 %d 个 k 点有平面波无法归入任何一个候选等价类(最大残差 "
                "%.2e) —— 变换矩阵与 WAVECAR 的晶胞不自洽" % (kp.index,
                                                             dd.min(axis=1).max()))
        w, comp = plane_wave_weights(kp.coeffs.T, labels, np.arange(det_m))
        _place_spin_weights(w, comp, w_best, completeness, slot_of, j, kp,
                            nspin_wc, n_per_spin, n_band_use,
                            band=band, band_idx=band_idx,
                            magnetic=(nspin_eig > 1 or nspin_wc > 1),
                            eig_tol=eig_tol, eig_rel_tol=_eig_rel_tol)
        n_matched += 1
    if nspin_wc == 1 and n_matched != n_k:
        raise ValueError("WAVECAR 匹配到 %d 个 k 点, 期望 %d" % (n_matched, n_k))
    if not matched.all():
        raise ValueError("WAVECAR 有 %d 个 k 点没有匹配到 k 列表"
                         % int((~matched).sum()))
    # 完备性: Σ_j w_j = 1(候选集是平面波基的划分)。偏离即说明分类有错。
    dev = np.abs(completeness - 1.0)
    if float(dev.max()) > _PW_COMPLETENESS_TOL:
        raise ValueError(
            "完备性 Σ_j w_j = 1 不成立(最大偏差 %.2e) —— 候选等价类的构造有误"
            % float(dev.max()))
    return _pack_unfolded(w_best, band, band_idx, k_list, m_eff, tr, b_prim,
                          b_super, strict_dominance,
                          min_dominance=min_dominance)
