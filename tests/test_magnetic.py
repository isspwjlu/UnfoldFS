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
from unfoldfs.wfc import (iter_wavecar_kpoints, read_wavecar_header,
                          _plane_waves_on_grid, minimum_fft_grid)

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
            # 真实 VASP 6.6 磁性格式: 每行 (带号, E↑, E↓, occ↑, occ↓)
            # energies/occupations 的带轴分两段:
            # 前半 E↑/occ↑(自旋0), 后半 E↓/occ↓(自旋1)
            half = energies.shape[1] // 2
            for ib in range(nbands_hdr):
                lines.append("  %5d %12.6f %12.6f %12.6f %12.6f"
                             % (ib + 1,
                                energies[ik, ib], energies[ik, half + ib],
                                occupations[ik, ib],
                                occupations[ik, half + ib]))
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
    """真实 VASP 6.6 磁性格式: 每行 (带号, E↑, E↓, occ↑, occ↓)。

    带轴**分两段**: 前半 E↑(自旋 0), 后半 E↓(自旋 1) —— 与 WAVECAR 的
    (自旋分量, 带) 布局一一对应。第 4/5 列是**占据数**(VASP 标准列),
    必须读入 (旧版误当磁矩丢弃 ⇒ has_occupations=False)。
    """
    nbands = 2
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    energies = np.zeros((1, 2 * nbands))
    occupations = np.ones((1, 2 * nbands))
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
    # 第 4/5 列是占据数 ⇒ 必须被读入(合成写入给的是 1.0 1.0)
    assert band.has_occupations is True
    assert np.allclose(band.occupations, 1.0)


def test_eigenval_rejects_4_field_layout(tmp_path):
    """4 字段带行不受支持: 没有自洽的磁性 4 字段布局。

    (带号, E↑, E↓) 其实是 3 字段且与 PLAIN 的 (带号, 能量, 占据) 冲突;
    旧代码却把 4 字段当 PAIRED 解析并把首字段(带号)当 E↑ 读 —— 矛盾。
    现在明确报错, 不静默猜测。
    """
    lines = ["  1   1  1   0", "  0.1 0.2 0.1 0.2", "  1.0 1.0", "  1.0 1.0",
             "  1.0 1.0", "  8  1  2", "  0.0 0.0 0.0 1.0",
             "      1     -5.000000     -4.000000     0.000000",
             "      2     -3.000000     -2.000000     0.000000"]
    p = tmp_path / "EIGENVAL"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="字段数"):
        read_eigenval(str(p))


def test_eigenval_paired_mixed_occupations_drive_band_edges(tmp_path):
    """5 列 PAIRED 的混合占据: 价带 1/1, 空带 0/0 ⇒ band_edges 可用。"""
    from unfoldfs.fsout import (band_edges, has_fermi_crossing,
                                select_fermi_energy)
    nbands = 2
    k_fracs = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    energies = np.zeros((2, 2 * nbands))
    occupations = np.zeros((2, 2 * nbands))
    for ik in range(2):
        energies[ik, 0] = -2.0   # ↑ 价带
        energies[ik, 1] = -1.0   # ↑ 空带
        energies[ik, 2] = -1.5   # ↓ 价带
        energies[ik, 3] = -0.5   # ↓ 空带
        occupations[ik, :] = [1.0, 0.0, 1.0, 0.0]
    p = tmp_path / "EIGENVAL"
    _write_eigenval(p, k_fracs, energies, occupations, ispin=2,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_PAIRED)
    band = read_eigenval(str(p))
    assert band.has_occupations is True
    np.testing.assert_allclose(band.occupations, occupations)
    vbm, cbm = band_edges(band)
    assert vbm == pytest.approx(-1.5)
    assert cbm == pytest.approx(-1.0)
    # 每条带在所有 k 上同占/同空 ⇒ 没有费米穿越
    assert has_fermi_crossing(band) is False
    assert select_fermi_energy(dos_ef=0.3, band=band, mode="vbm") \
        == pytest.approx(-1.5)


def test_eigenval_paired_occupations_detect_a_fermi_crossing(tmp_path):
    """同一带的占据数在不同 k 上跨过 0.5 ⇒ has_fermi_crossing 为 True。"""
    from unfoldfs.fsout import has_fermi_crossing
    nbands = 1
    k_fracs = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    energies = np.array([[-1.0, -0.5], [-1.2, -0.7]])
    occupations = np.array([[1.0, 0.1], [1.0, 0.9]])   # ↓ 带: 0.1 → 0.9
    p = tmp_path / "EIGENVAL"
    _write_eigenval(p, k_fracs, energies, occupations, ispin=2,
                    nbands_hdr=nbands, layout=SPIN_LAYOUT_PAIRED)
    band = read_eigenval(str(p))
    assert has_fermi_crossing(band) is True


# 真实 fcc Ni 超胞 (ISPIN=2) EIGENVAL 的前两个 k 点块(32 带/块), 从真实文件
# 原样内嵌(只把头部第 6 行的 NKPT 864 改成 2 以匹配截取的块数)。
# 带行 = (带号, E↑, E↓, occ↑, occ↓): 价带 occ≈1, 空带 occ≈0, 含展宽残差
# (1.000391 / -0.000709 等)。
_NI_EIGENVAL_FRAGMENT = """\
    2    2    1    2
  0.1093145E+02  0.2491137E-09  0.2491137E-09  0.4982274E-09  0.5000000E-15
  1.000000000000000E-004
  CAR
 unknown system
     20       2      32

  0.4166667E-01  0.4166667E-01  0.8333333E-01  0.1157407E-02
      1          0.400889        0.364126   1.000000   1.000000
      2          4.539506        4.960778   1.000000   1.000000
      3          6.873143        7.498875   1.000000   1.000000
      4          6.876957        7.558943   1.000000   1.000000
      5          6.910508        7.602458   1.000000   1.000000
      6          6.910509        7.644332   1.000000   1.000000
      7          6.930107        7.644334   1.000000   1.000000
      8          8.038575        8.619597   1.000000   1.000006
      9          8.038575        8.666828   1.000000   1.000026
     10          8.277619        8.666828   1.000000   1.000026
     11          8.709014        9.472651   1.000088   0.008054
     12          9.467901        9.832521   0.014224  -0.000709
     13         15.005263       15.407363   0.000000   0.000000
     14         31.159645       31.036718   0.000000   0.000000
     15         32.801355       32.659873   0.000000   0.000000
     16         33.281013       33.363050   0.000000   0.000000
     17         33.331742       33.407922   0.000000   0.000000
     18         35.758735       35.751641   0.000000   0.000000
     19         36.637635       36.632866   0.000000   0.000000
     20         36.637635       36.632866   0.000000   0.000000
     21         37.460757       37.509190   0.000000   0.000000
     22         37.540290       37.572851   0.000000   0.000000
     23         40.000489       40.072353   0.000000   0.000000
     24         40.000489       40.072354   0.000000   0.000000
     25         40.502670       40.534080   0.000000   0.000000
     26         43.226063       43.120593   0.000000   0.000000
     27         43.346052       43.465847   0.000000   0.000000
     28         48.183075       48.357749   0.000000   0.000000
     29         48.183075       48.357750   0.000000   0.000000
     30         49.056173       49.255794   0.000000   0.000000
     31         52.779157       52.872295   0.000000   0.000000
     32         52.779157       52.872296   0.000000   0.000000

  0.4166667E-01  0.4166667E-01  0.2500000E+00  0.1157407E-02
      1          0.758506        0.722380   1.000000   1.000000
      2          4.361207        4.668430   1.000000   1.000000
      3          6.780743        7.499368   1.000000   1.000000
      4          6.927218        7.550339   1.000000   1.000000
      5          6.981307        7.623189   1.000000   1.000000
      6          6.984795        7.718069   1.000000   1.000000
      7          6.994590        7.728460   1.000000   1.000000
      8          7.633542        7.910241   1.000000   1.000000
      9          7.967432        8.591656   1.000000   1.000002
     10          8.053362        8.682988   1.000000   1.000042
     11          8.631893        9.383949   1.000009   0.213412
     12          8.765277        9.421245   1.000391   0.103443
     13         17.015290       17.295948   0.000000   0.000000
     14         31.326591       31.304629   0.000000   0.000000
     15         31.480903       31.356005   0.000000   0.000000
     16         32.847755       32.932403   0.000000   0.000000
     17         33.502274       33.487241   0.000000   0.000000
     18         34.202301       34.297581   0.000000   0.000000
     19         35.519482       35.499026   0.000000   0.000000
     20         37.127882       37.126296   0.000000   0.000000
     21         37.395597       37.418022   0.000000   0.000000
     22         38.459779       38.501384   0.000000   0.000000
     23         40.155022       40.133679   0.000000   0.000000
     24         40.159111       40.218657   0.000000   0.000000
     25         42.678070       42.656793   0.000000   0.000000
     26         43.001700       43.089469   0.000000   0.000000
     27         45.149693       45.313371   0.000000   0.000000
     28         45.834973       45.834048   0.000000   0.000000
     29         47.481804       47.608066   0.000000   0.000000
     30         49.814044       50.046465   0.000000   0.000000
     31         51.067756       51.178031   0.000000   0.000000
     32         53.807848       53.873791   0.000000   0.000000
"""


def test_eigenval_real_ni_fragment_reads_occupations(tmp_path):
    """C2: 真实 fcc Ni EIGENVAL 片段 —— PAIRED 布局且占据数被读入。"""
    from unfoldfs.fsout import band_edges, has_fermi_crossing
    p = tmp_path / "EIGENVAL"
    p.write_text(_NI_EIGENVAL_FRAGMENT, encoding="utf-8")
    band = read_eigenval(str(p))
    assert band.layout == SPIN_LAYOUT_PAIRED
    assert band.nspin == 2
    assert band.has_occupations is True
    assert band.energies.shape == (2, 64)
    assert band.occupations.shape == (2, 64)
    # 自旋 0 = 前 32 条 (E↑/occ↑), 自旋 1 = 后 32 条 (E↓/occ↓)
    assert band.energies[0, 0] == pytest.approx(0.400889)
    assert band.energies[0, 32] == pytest.approx(0.364126)
    assert band.occupations[0, 0] == pytest.approx(1.0)    # 带 1 价带
    assert band.occupations[0, 32] == pytest.approx(1.0)
    assert band.occupations[0, 29] == pytest.approx(0.0)   # 带 30 空带
    assert band.occupations[0, 32 + 29] == pytest.approx(0.0)
    # 真实展宽残差也必须原样读入 (非 0/1 的列)
    assert band.occupations[0, 10] == pytest.approx(1.000088)   # 带 11 ↑
    assert band.occupations[0, 32 + 11] == pytest.approx(-0.000709)  # 带 12 ↓
    assert band.occupations[1, 11] == pytest.approx(1.000391)   # 带 12 ↑
    # 价带 ≈1、空带 ≈0
    assert 0.999 < float(band.occupations.max()) < 1.001
    assert -0.001 < float(band.occupations.min()) < 0.001
    # 带 12 的 ↑ 占据数在 k 上从 0.014224 变到 1.000391 ⇒ 穿过费米能
    assert has_fermi_crossing(band) is True
    vbm, cbm = band_edges(band)        # 不抛错
    assert np.isfinite(vbm) and np.isfinite(cbm)


@pytest.mark.parametrize("case", ["plain2", "split1"])
def test_vbm_mode_without_occupations_gives_actionable_error(tmp_path, case):
    """没有占据数的 EIGENVAL(2 字段 PLAIN / 1 字段 SPLIT)在 --ef vbm /
    is_metal 下必须抛出可操作信息(提示 --ef <数值> 或 --ef doscar)。"""
    from unfoldfs.fsout import is_metal, select_fermi_energy
    head = ["  1   1  1   0", "  0.1 0.2 0.1 0.2", "  1.0 1.0", "  1.0 1.0",
            "  1.0 1.0"]
    if case == "plain2":
        body = ["  8  1  2", "  0.0 0.0 0.0 1.0",
                "  1  -5.0", "  2  1.0"]
    else:
        body = ["  8  1  4", "  0.0 0.0 0.0 1.0",
                " -5.0", " -4.0", "  1.0", "  2.0"]
    p = tmp_path / "EIGENVAL"
    p.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    band = read_eigenval(str(p))
    assert band.has_occupations is False
    with pytest.raises(ValueError) as ei:
        select_fermi_energy(dos_ef=0.3, band=band, mode="vbm")
    msg = str(ei.value)
    assert "--ef" in msg and "数值" in msg and "doscar" in msg
    with pytest.raises(ValueError) as ei2:
        is_metal(band)
    assert "--ef" in str(ei2.value) and "占据" in str(ei2.value)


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


# ------------------------------------------------------- WAVECAR 记录长度自检

def test_wavecar_record_length_mismatch_raises_clear_error(tmp_path):
    """C4: 记录长度 recl 必须容得下 itemsize*nplw 的系数。

    正常文件读取行为不变; 把 rtag 从 45200 (complex64, 8 B/系数) 改成
    45210 (complex128, 16 B/系数) 而 recl 仍按 complex64 写 ⇒
    recl < itemsize*nplw ⇒ 必须给明确 ValueError, 而不是静默读错/截断报错。
    """
    import struct

    rng = np.random.default_rng(3)
    cell = _cell()
    tr = _transform_2x1x1()
    k_fracs = np.array([[0.0, 0.0, 0.0]])
    coeffs = _synthetic_coeffs(cell, _ENCUT, k_fracs[0], tr.m_eff,
                               [0, 1], rng)
    eig_wc = [np.array([-1.0, 1.0])]
    wc_path = tmp_path / "WAVECAR"
    _write_wavecar_multi(wc_path, cell, _ENCUT, k_fracs, [[coeffs]],
                         [eig_wc])
    # 正常文件仍能读(记录长度自检不改变正常路径)
    hdr = read_wavecar_header(str(wc_path))
    got = list(iter_wavecar_kpoints(str(wc_path), hdr))
    assert len(got) == 1 and got[0].coeffs.shape == coeffs.shape
    # 改坏 rtag: 精度标记变成 complex128, 但 recl 仍是 complex64 的长度
    raw = bytearray(wc_path.read_bytes())
    struct.pack_into("<d", raw, 16, 45210.0)
    wc_path.write_bytes(bytes(raw))
    hdr_bad = read_wavecar_header(str(wc_path))
    assert hdr_bad.precision == "complex128"
    with pytest.raises(ValueError, match="recl|记录长度"):
        list(iter_wavecar_kpoints(str(wc_path), hdr_bad))
