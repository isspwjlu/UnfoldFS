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
from typing import List, Optional, Tuple

import numpy as np

from .geometry import Transform, periodic_distance
from .pwunfold import plane_wave_weights
from .vaspio import BandData
from .wfc import iter_wavecar_kpoints, read_wavecar_header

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
    """把 target 的每个 k 匹配到 source 中周期距离最近的 k(下标)。

    匹配必须**单射**: 两个不同的目标 k 不能落到同一个源 k 上 ——
    否则会静默复用同一组系数, 展开结果悄悄错掉。源 k 点集合缺一个点时,
    这里报"塌缩"而不是笼统的"找不到"。
    """
    t = np.mod(np.atleast_2d(np.asarray(target, dtype=float)), 1.0)
    s = np.mod(np.atleast_2d(np.asarray(source, dtype=float)), 1.0)
    dist = periodic_distance(t, s)                # (n_target, n_source)
    idx = dist.argmin(axis=1)
    best = dist[np.arange(t.shape[0]), idx]
    bad = np.nonzero(best > tol)[0]
    if bad.size:
        i = int(bad[0])
        # 塌缩检测: 是否有**另一个**目标 k 也匹配到了同一个源 k?
        others = np.nonzero((idx == idx[i]) & (np.arange(t.shape[0]) != i))[0]
        if others.size:
            j = int(others[0])
            raise ValueError(
                f"两个不同的目标 k ({t[j].tolist()} 与 {t[i].tolist()}) 匹配到了"
                f"同一个源 k(下标 {int(idx[i])}) —— 匹配发生塌缩, 会静默复用同一"
                "组系数; 检查 EIGENVAL/WAVECAR 的 k 点集合是否有重复或缺失")
        raise ValueError(
            f"k 点 {np.asarray(target, dtype=float)[i].tolist()} 在 "
            "EIGENVAL/WAVECAR 里找不到(周期距离 "
            f"{best[i]:.2e} > {tol:.0e}) —— k 点集合与计算结果不一致")
    return idx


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
    for ik in range(n_k):
        for j in range(det_m):
            e, w = per_cand[ik][j]
            energies[ik, j, :e.size] = e
            weights[ik, j, :e.size] = w
            valid[ik, j, :e.size] = True
    return UnfoldedResult(k_cand=k_cand, energies=energies, weights=weights,
                          dominance=dominance,
                          valid=valid, dominance_report=report,
                          band_energies=e_all, band_weights=w_best)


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
                                  min_dominance: float = MIN_DOMINANCE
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
    header = read_wavecar_header(wavecar_path, nkpts=n_k, nspin=1)
    if header.nbands < n_band_eig:
        raise ValueError(
            "WAVECAR 只有 %d 条带, 少于 EIGENVAL 的 %d 条 —— WAVECAR 与 "
            "EIGENVAL 必须出自同一次计算" % (header.nbands, n_band_eig))
    n_band_use = min(header.nbands, n_band_eig)
    det_m = int(tr.det)
    m_inv_T = np.asarray(tr.m_inv, dtype=float).T
    # EIGENVAL 的行序**不假定**与 grid_map.k_super 相同: k 点的物理身份由
    # 周期距离匹配给出。WAVECAR 的 k 也按同一份 k_list 匹配 ⇒ 两者的系数
    # 与能量在同一个 k 上对齐。
    band_idx = _match_k(k_list, band.kpoints)
    w_best = np.zeros((n_k, det_m, n_band_use))
    completeness = np.zeros((n_k, n_band_use))
    matched = np.zeros(n_k, dtype=bool)
    n_matched = 0
    for kp in iter_wavecar_kpoints(wavecar_path, header):
        if kp.index >= n_k:
            break
        # WAVECAR 头里的 k 是**分数** k(超胞晶体坐标, 与 EIGENVAL 同一约定),
        # 直接与 k_list 逐点比对(不依赖两个文件的 k 顺序一致)
        k_wc = np.mod(np.asarray(kp.k_frac, dtype=float), 1.0)
        dd_k = np.abs(k_list - k_wc[None, :])
        dd_k = np.minimum(dd_k, 1.0 - dd_k)
        d = np.linalg.norm(dd_k, axis=1)
        j = int(np.argmin(d))
        if d[j] > 1e-4:
            raise ValueError(
                "WAVECAR 的第 %d 个 k 点在 EIGENVAL 的 k 列表里找不到"
                "(最近距离 %.2e)" % (kp.index, d[j]))
        if matched[j]:
            raise ValueError(
                "两个 WAVECAR k 点匹配到了同一个 k 列表位置(下标 %d) —— "
                "匹配发生塌缩, 会静默覆盖系数; 检查 WAVECAR/EIGENVAL 的 "
                "k 集合" % j)
        matched[j] = True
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
        w, comp = plane_wave_weights(kp.coeffs[:n_band_use].T, labels,
                                     np.arange(det_m))
        w_best[j] = w
        completeness[j] = comp
        n_matched += 1
    if n_matched != n_k:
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
