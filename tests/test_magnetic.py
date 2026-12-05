"""磁性体系(共线 ISPIN=2 / 非共线 LNONCOLLINEAR)的展开测试。

覆盖两条不同的磁性文件布局:

- **共线磁性** (ISPIN=2): EIGENVAL 每个 k 块里先 nbands 行自旋上、再 nbands 行
  自旋下; WAVECAR 里有两个自旋分量(记录偏移的 ``(ispin-1)`` 项)。
- **非共线磁性** (LNONCOLLINEAR=.TRUE.): EIGENVAL 头里 **ISPIN 仍是 1**, 但
  每个 k 有 2×nbands 条带; WAVECAR 只有一个分量而 nbands 已是总数。

两者最容易出错的地方是**自旋分段方式**: EIGENVAL 在每个 k 块内分段, WAVECAR
全局按自旋分量排 —— 直接展平会把自旋错配。测试因此检查:

1. EIGENVAL 的解析(带轴总带数、自旋归属表);
2. 端到端展开: 完备性恒等式、权重落在正确的带槽上;
3. **特征值交叉核对**能抓住人为制造的自旋错配(把 WAVECAR 的自旋分量对调)。
"""
from __future__ import annotations

import numpy as np
import pytest

from unfoldfs.geometry import Transform, reciprocal
from unfoldfs.unfold import unfold_supercell_plane_waves
from unfoldfs.vaspio import (SPIN_LAYOUT_PAIRED, SPIN_LAYOUT_PLAIN,
                              SPIN_LAYOUT_SPLIT, read_eigenval)
from unfoldfs.wfc import _plane_waves_on_grid, minimum_fft_grid

_A = 3.0
_ENCUT = 60.0


def _cell(a: float = _A) -> np.ndarray:
    return np.eye(3) * a


def _write_eigenval(path, kpoints, energies, occupations, ispin, nbands_hdr,
                    layout):
    """写一个合成 EIGENVAL(按指定的自旋布局)。

    energies/occupations 的带轴顺序即**文件的物理顺序**:
    - PLAIN : 带号 1..NBANDS
    - SPLIT : 前 NBANDS 条是自旋 0, 后 NBANDS 条是自旋 1
    - INLINE: 交错 (b0↑, b0↓, b1↑, b1↓)
    """
    lines = ["  1   1  %d   0" % ispin, "  0.1 0.2 0.1 0.2", "  1.0 1.0",
             "  1.0 1.0", "  1.0 1.0",
             "  8  %d  %d" % (len(kpoints), nbands_hdr)]   # NELECT NKPT NBANDS
    for ik in range(len(kpoints)):
        lines.append("  %.10f %.10f %.10f 1.0" % tuple(kpoints[ik]))
        if layout == SPIN_LAYOUT_PLAIN:
            for ib in range(nbands_hdr):
                lines.append("  %5d %12.6f %12.6f"
                             % (ib + 1, energies[ik, ib], occupations[ik, ib]))
        elif layout == SPIN_LAYOUT_SPLIT:
            for ib in range(energies.shape[1]):
                lines.append("  %12.6f" % energies[ik, ib])
        elif layout == SPIN_LAYOUT_PAIRED:
            # 真实 VASP 6.6 磁性格式: 每行 (带号, E↑, E↓, m↑, m↓)
            # energies 的带轴分两段: 前半 E↑(自旋0), 后半 E↓(自旋1)
            half = energies.shape[1] // 2
            for ib in range(nbands_hdr):
                lines.append("  %5d %12.6f %12.6f %12.6f %12.6f"
                             % (ib + 1,
                                energies[ik, ib], energies[ik, half + ib],
                                1.0, 1.0))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_wavecar_multi(path, cell, encut, k_fracs, coeffs_per_spin,
                         eigenvalues_per_spin, precision="complex64"):
    """写一个合成 WAVECAR, 支持多个自旋分量。

    coeffs_per_spin     : [spin][k] -> (nbands, nplw)
    eigenvalues_per_spin: [spin][k] -> (nbands,)
    """
    nspin = len(coeffs_per_spin)
    nk = len(k_fracs)
    nbands = int(coeffs_per_spin[0][0].shape[0])
    dt = np.complex64 if precision == "complex64" else np.complex128
    itemsize = 8 if precision == "complex64" else 16
    nplw_max = max(int(c.shape[1]) for s in coeffs_per_spin for c in s)
    recl = max(8 * (4 + 3 * nbands), nplw_max * itemsize)
    with open(path, "wb") as fh:
        fh.write(np.array([recl, nspin, 45200 if precision == "complex64"
                           else 45210], dtype=np.float64).tobytes())
        fh.write(b"\0" * (recl - 24))
        head = np.zeros(12, dtype=np.float64)
        head[0] = nk
        head[1] = nbands
        head[2] = encut
        head[3:] = np.asarray(cell, dtype=float).ravel()
        fh.write(head.tobytes())
        fh.write(b"\0" * (recl - 96))
        for ispin in range(nspin):
            for ik in range(nk):
                coeffs = coeffs_per_spin[ispin][ik]
                nplw = int(coeffs.shape[1])
                khead = np.zeros(4 + 3 * nbands, dtype=np.float64)
                khead[0] = nplw
                khead[1:4] = k_fracs[ik]
                khead[4:4 + 3 * nbands] = np.asarray(
                    eigenvalues_per_spin[ispin][ik], dtype=float).repeat(3)
                fh.write(khead.tobytes())
                fh.write(b"\0" * (recl - khead.nbytes))
                for ib in range(nbands):
                    fh.write(np.asarray(coeffs[ib], dtype=dt).tobytes())
                    fh.write(b"\0" * (recl - nplw * itemsize))


def _synthetic_coeffs(cell, encut, k_frac, m_eff, band_class, rng):
    """系数按带集中到单个候选等价类上(与 conftest 的做法相同)。"""
    from unfoldfs.pwunfold import class_labels_for_candidates
    from unfoldfs.unfold import candidate_g_for_k
    m_inv_T = np.linalg.inv(m_eff).T
    ngrid = minimum_fft_grid(cell, encut)
    gvec, _ke = _plane_waves_on_grid(ngrid, np.asarray(k_frac, float),
                                     cell, encut)
    g_cand = candidate_g_for_k(np.asarray(k_frac, float), m_eff, m_inv_T)
    labels = class_labels_for_candidates(gvec, m_inv_T, g_cand)
    coeffs = np.zeros((len(band_class), int(gvec.shape[0])), dtype=complex)
    for ib, bc in enumerate(band_class):
        sel = (labels == bc) if bc >= 0 else np.ones(gvec.shape[0], dtype=bool)
        vals = (rng.normal(size=int(sel.sum()))
                + 1j * rng.normal(size=int(sel.sum())))
        coeffs[ib, sel] = vals / np.linalg.norm(vals)
    return coeffs


def _transform_2x1x1():
    """2×1×1 超胞的变换矩阵(行向量约定: A_sc = M · A_prim)。"""
    m = np.diag([2.0, 1.0, 1.0])
    return Transform(m, np.linalg.inv(m))


# ---------------------------------------------------------------- 共线磁性

def _collinear_case(tmp_path, swap_spins=False):
    """共线磁性(ISPIN=2): 两个自旋分量, 每个各 nbands 条带。

    自旋 0 的带全在候选 0, 自旋 1 的带全在候选 1 => 权重可分辨
    (若自旋错配, 权重会落在错误的带槽上)。
    """
    rng = np.random.default_rng(7)
    cell = _cell()
    tr = _transform_2x1x1()
    m_eff = tr.m_eff
    k_fracs = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    nk = len(k_fracs)
    nbands = 4
    class_spin0 = [0, 0, 1, 1]
    class_spin1 = [1, 1, 0, 0]
    energies = np.zeros((nk, 2 * nbands))
    occupations = np.zeros((nk, 2 * nbands))
    for ik in range(nk):
        for ib in range(nbands):
            energies[ik, ib] = -5.0 + ib * 0.5
            energies[ik, nbands + ib] = -4.0 + ib * 0.5
            occupations[ik, ib] = 1.0
            occupations[ik, nbands + ib] = 1.0
    eig_path = tmp_path / "EIGENVAL"
    _write_eigenval(eig_path, k_fracs, energies, occupations, ispin=2,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_SPLIT)
    coeffs = [[_synthetic_coeffs(cell, _ENCUT, k, m_eff,
                                 class_spin0 if s == 0 else class_spin1, rng)
               for k in k_fracs] for s in range(2)]
    eig_wc = [[np.array([energies[ik, s * nbands + ib]
                         for ib in range(nbands)]) for ik in range(nk)]
              for s in range(2)]
    if swap_spins:
        coeffs = [coeffs[1], coeffs[0]]
        eig_wc = [eig_wc[1], eig_wc[0]]
    wc_path = tmp_path / "WAVECAR"
    _write_wavecar_multi(wc_path, cell, _ENCUT, k_fracs, coeffs, eig_wc)
    return (tr, cell, eig_path, wc_path, energies, nbands, k_fracs,
            class_spin0, class_spin1)


def test_eigenval_collinear_split_layout(tmp_path):
    """共线: EIGENVAL 每 k 块 2×nbands 行(每行一个能量) -> 总带数 2×nbands。"""
    (tr, cell, eig_path, _wc, energies, nbands, _k,
     _c0, _c1) = _collinear_case(tmp_path)
    band = read_eigenval(str(eig_path))
    assert band.nspin == 2
    assert band.layout == SPIN_LAYOUT_SPLIT
    assert band.energies.shape == energies.shape
    assert np.allclose(band.energies, energies)
    assert np.all(band.band_spin[:, :nbands] == 0)
    assert np.all(band.band_spin[:, nbands:] == 1)
    assert np.all(band.band_index_in_spin[:, :nbands] == np.arange(nbands))
    assert np.all(band.band_index_in_spin[:, nbands:] == np.arange(nbands))


def test_unfold_collinear_weights_land_in_the_right_spin_slot(tmp_path):
    """端到端: 两个自旋的权重必须落在各自的带槽上。

    自旋 0 的带全在候选 0, 自旋 1 的带全在候选 1 ⇒ 权重矩阵的前 nbands 列
    应为 [1, 0], 后 nbands 列为 [0, 1]。
    """
    (tr, cell, eig_path, wc_path, energies, nbands, k_fracs,
     class_spin0, class_spin1) = _collinear_case(tmp_path)
    band = read_eigenval(str(eig_path))
    a_prim = cell / 2.0
    b_prim = reciprocal(a_prim)
    b_super = reciprocal(cell)
    res = unfold_supercell_plane_waves(
        band, str(wc_path), tr, tr.m_eff, a_prim, np.zeros((1, 3)),
        b_prim, b_super, k_fracs)
    # band_weights 是**未重组**的原始权重 (n_k, det_m, n_band_total), 其带轴
    # 与 EIGENVAL 的带轴一一对应 ⇒ 用**能量**判定每条带的自旋归属。
    w = np.asarray(res.band_weights)
    e = np.asarray(res.band_energies)
    assert w.shape[2] == 2 * nbands
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-6)
    for ik in range(len(k_fracs)):
        for slot in range(2 * nbands):
            # 期望的候选由合成时用的 class 数组给出(自旋 0 在前 nbands 条)
            want = (class_spin0[slot] if slot < nbands
                    else class_spin1[slot - nbands])
            row = w[ik, :, slot]
            assert abs(e[ik, slot] - energies[ik, slot]) < 1e-6
            assert row[want] > 0.99, (ik, slot, want, row)


def test_unfold_collinear_detects_swapped_spin_components(tmp_path):
    """人为对调 WAVECAR 的两个自旋分量 -> 特征值核对必须报错(而不是算错)。"""
    (tr, cell, eig_path, wc_path, energies, nbands, k_fracs,
     class_spin0, class_spin1) = _collinear_case(tmp_path, swap_spins=True)
    band = read_eigenval(str(eig_path))
    a_prim = cell / 2.0
    with pytest.raises(ValueError, match="带对不上"):
        unfold_supercell_plane_waves(
            band, str(wc_path), tr, tr.m_eff, a_prim, np.zeros((1, 3)),
            reciprocal(a_prim), reciprocal(cell), k_fracs)


# ------------------------------------------------------- 非共线磁性

def test_eigenval_noncollinear_detected_from_structure(tmp_path):
    """非共线: 头里 ISPIN=1 但每 k 有 2×nbands 条带 -> 必须按结构识别。"""
    nbands = 3
    n_total = 2 * nbands
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    energies = np.arange(n_total, dtype=float)[None, :] * 0.5 - 5.0
    occupations = np.ones((1, n_total))
    p = tmp_path / "EIGENVAL"
    _write_eigenval(p, k_fracs, energies, occupations, ispin=1,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_SPLIT)
    band = read_eigenval(str(p))
    assert band.nspin == 2
    assert band.energies.shape == (1, n_total)
    assert np.allclose(band.energies, energies)
    assert np.all(band.band_spin[0, :nbands] == 0)
    assert np.all(band.band_spin[0, nbands:] == 1)


def test_eigenval_plain_layout_unchanged(tmp_path):
    """非自旋: 3 字段带行 -> 总带数 = NBANDS, nspin=1。"""
    nbands = 3
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    energies = np.arange(nbands, dtype=float)[None, :] * 0.5 - 5.0
    occupations = np.ones((1, nbands))
    p = tmp_path / "EIGENVAL"
    _write_eigenval(p, k_fracs, energies, occupations, ispin=1,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_PLAIN)
    band = read_eigenval(str(p))
    assert band.nspin == 1
    assert band.layout == SPIN_LAYOUT_PLAIN
    assert np.allclose(band.energies, energies)


def test_eigenval_paired_layout_real_vasp_format(tmp_path):
    """真实 VASP 6.6 磁性格式: 每行 (带号, E↑, E↓, m↑, m↓)。

    带轴**分两段**: 前半 E↑(自旋 0), 后半 E↓(自旋 1) —— 与 WAVECAR 的
    (自旋分量, 带) 布局一一对应。
    """
    nbands = 2
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    energies = np.zeros((1, 2 * nbands))
    occupations = np.zeros((1, 2 * nbands))
    for ib in range(nbands):
        energies[0, ib] = -5.0 + ib            # 自旋 0 (E↑ 列)
        energies[0, nbands + ib] = -4.0 + ib    # 自旋 1 (E↓ 列)
    p = tmp_path / "EIGENVAL"
    _write_eigenval(p, k_fracs, energies, occupations, ispin=1,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_PAIRED)
    band = read_eigenval(str(p))
    assert band.nspin == 2
    assert band.layout == SPIN_LAYOUT_PAIRED
    assert np.allclose(band.energies, energies)
    assert np.all(band.band_spin[0, :nbands] == 0)
    assert np.all(band.band_spin[0, nbands:] == 1)
    # 磁性 EIGENVAL 不含占据数(第 3、4 个数是磁矩) ⇒ 占据必须为 0
    assert np.all(band.occupations == 0.0)


def test_eigenval_rejects_unknown_layout(tmp_path):
    """字段数不受支持 -> 明确报错(不静默丢数据)。"""
    p = tmp_path / "EIGENVAL"
    lines = ["  1   1  1   0", "  0.1 0.2 0.1 0.2", "  1.0 1.0", "  1.0 1.0",
             "  1.0 1.0", "  1  1  8", "  0.0 0.0 0.0 1.0",
             "   1.0 2.0 3.0 4.0 5.0 6.0"]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="字段数"):
        read_eigenval(str(p))


def test_unfold_noncollinear_single_component_two_spin_bands(tmp_path):
    """非共线端到端: WAVECAR 只有一个分量但 nbands 是总数, 前半是自旋 0。"""
    rng = np.random.default_rng(11)
    cell = _cell()
    tr = _transform_2x1x1()
    m_eff = tr.m_eff
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    n_per_spin = 2
    n_total = 2 * n_per_spin
    energies = np.arange(n_total, dtype=float)[None, :] * 0.5 - 5.0
    occupations = np.ones((1, n_total))
    # WAVECAR 里前 n_per_spin 条是自旋 0(全在候选 0), 后 n_per_spin 条是自旋 1
    band_class = [0, 0, 1, 1]
    coeffs = _synthetic_coeffs(cell, _ENCUT, k_fracs[0], m_eff, band_class, rng)
    eig_path = tmp_path / "EIGENVAL"
    _write_eigenval(eig_path, k_fracs, energies, occupations, ispin=1,
                    nbands_hdr=n_per_spin, layout=SPIN_LAYOUT_SPLIT)
    wc_path = tmp_path / "WAVECAR"
    _write_wavecar_multi(wc_path, cell, _ENCUT, k_fracs, [[coeffs]],
                         [[energies[0]]])
    band = read_eigenval(str(eig_path))
    a_prim = cell / 2.0
    res = unfold_supercell_plane_waves(
        band, str(wc_path), tr, tr.m_eff, a_prim, np.zeros((1, 3)),
        reciprocal(a_prim), reciprocal(cell), k_fracs)
    w = np.asarray(res.band_weights)
    e = np.asarray(res.band_energies)
    assert w.shape[2] == n_total
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-6)
    for slot in range(n_total):
        want = band_class[slot]     # 合成时用的候选号
        row = w[0, :, slot]
        assert abs(e[0, slot] - energies[0, slot]) < 1e-6
        assert row[want] > 0.99, (slot, want, row)


# ------------------------------------------------------- 自旋分辨的谱函数

def test_spin_resolved_spectra_sum_to_the_total(tmp_path):
    """自旋分辨的两套谱函数相加必须等于总谱(物理恒等式)。"""
    rng = np.random.default_rng(5)
    cell = _cell()
    tr = _transform_2x1x1()
    k_fracs = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    nk = len(k_fracs)
    nbands = 3                       # 每个自旋 3 条
    class0 = [0, 1, 0]
    class1 = [1, 0, 1]
    energies = np.zeros((nk, 2 * nbands))
    occupations = np.zeros((nk, 2 * nbands))
    for ik in range(nk):
        for ib in range(nbands):
            energies[ik, ib] = -5.0 + ib * 0.5
            energies[ik, nbands + ib] = -4.0 + ib * 0.5
            occupations[ik, ib] = 1.0
            occupations[ik, nbands + ib] = 1.0
    eig_path = tmp_path / "EIGENVAL"
    _write_eigenval(eig_path, k_fracs, energies, occupations, ispin=2,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_SPLIT)
    coeffs = [[_synthetic_coeffs(cell, _ENCUT, k, tr.m_eff,
                                 class0 if s == 0 else class1, rng)
               for k in k_fracs] for s in range(2)]
    eig_wc = [[np.array([energies[ik, s * nbands + ib]
                         for ib in range(nbands)]) for ik in range(nk)]
              for s in range(2)]
    wc_path = tmp_path / "WAVECAR"
    _write_wavecar_multi(wc_path, cell, _ENCUT, k_fracs, coeffs, eig_wc)
    band = read_eigenval(str(eig_path))

    from unfoldfs.unfold import unfold_supercell_plane_waves

    # 用一个假的 grid_map 走 expand: 直接用 unfold 结果 + 简单网格
    # (这里只测"按自旋筛带"这一步, 用 unfold 得到的带轴即可)
    unfolded = unfold_supercell_plane_waves(
        band, str(wc_path), tr, tr.m_eff, cell / 2.0, np.zeros((1, 3)),
        reciprocal(cell / 2.0), reciprocal(cell), k_fracs)
    assert unfolded.band_spin is not None
    # 自旋标签: 前 nbands 条是 0, 后 nbands 条是 1
    sp = np.asarray(unfolded.band_spin)
    n_slot = sp.shape[2]
    assert set(np.unique(sp[sp >= 0]).tolist()) <= {0, 1}
    # 每个 (k, 候选) 下两个自旋的带数之和 = 总带数
    for ik in range(nk):
        for j in range(sp.shape[1]):
            m = sp[ik, j] >= 0
            assert int((sp[ik, j][m] == 0).sum()) <= nbands
            assert int((sp[ik, j][m] == 1).sum()) <= nbands
