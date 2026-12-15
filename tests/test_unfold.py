"""unfold 模块测试: 平面波路线的超胞反折叠 (Popescu--Zunger 构造)。

fixture = 3x3x1 MoS2 超胞 (27 原子) + 原胞 (3 原子), M = diag(3,3,1), det(M)=9。
EIGENVAL 提供**真实**的 k 点(Γ 与 (0.1,0,0))与 120 条带能量; WAVECAR 用
conftest 的合成写入器(记录布局与 VASP 6.6 一致, k 为超胞晶体坐标, 晶胞为
超胞晶格), 系数按带集中到单个候选等价类 ⇒ 单 G 主导度 = 1。

旧的 Bloch-character 投影路线(副本相位还原平均 + 相位约定择优 +
det(M)=1 原胞直通)已于 2026-11-29 移除 —— 本文件只测平面波路线。
"""
import numpy as np
import pytest

from unfoldfs.geometry import (Transform, candidate_g_vectors, read_poscar,
                               read_transmat, reciprocal, resolve_transform)
from unfoldfs.unfold import (_match_k, MIN_DOMINANCE, candidate_g_for_k,
                             unfold_supercell_plane_waves)
from unfoldfs.vaspio import BandData, read_eigenval
from tests.conftest import (FIXTURE_EIGENVAL, FIXTURE_POSCAR, FIXTURE_PRIMCELL,
                            FIXTURE_TRANSMAT, synthetic_wavecar_for_supercell)

_ENCUT = 30.0          # eV —— 取小值让平面波数只有一千多


def _fixture():
    """fixture 的几何与 EIGENVAL(测试里到处都要用, 统一在这里组装)。"""
    prim = read_poscar(str(FIXTURE_PRIMCELL))
    sc = read_poscar(str(FIXTURE_POSCAR))
    tr = resolve_transform(sc, prim, read_transmat(str(FIXTURE_TRANSMAT)))
    return {
        "prim": prim,
        "sc": sc,
        "tr": tr,
        "band": read_eigenval(str(FIXTURE_EIGENVAL)),
        "m_eff": tr.m_eff,
        "a_prim": prim.lattice,
        "prim_cart": prim.positions @ prim.lattice,
        "b_prim": reciprocal(prim.lattice),
        "b_super": reciprocal(sc.lattice),
    }


def _write_fixture_wavecar(tmp_path, fx, band_class=None, name="WAVECAR"):
    """给 fixture(2 个 k × 120 条带)写一个合成 WAVECAR。

    band_class 缺省 = 每条带集中到候选 ``b % 9`` 上(单 G 主导度 = 1);
    值为 -1 的带把系数摊到**所有**类上(主导度 ~1/9)。
    """
    if band_class is None:
        band_class = np.arange(fx["band"].energies.shape[1]) % 9
    path = str(tmp_path / name)
    synthetic_wavecar_for_supercell(path, fx["sc"].lattice, _ENCUT,
                                    fx["band"].kpoints, fx["m_eff"],
                                    band_class, np.random.default_rng(5))
    return path


def _unfold_pw(fx, wavecar, k_list=None, **kwargs):
    """跑 unfold_supercell_plane_waves(k 列表缺省 = EIGENVAL 的 k)。"""
    band = fx["band"]
    return unfold_supercell_plane_waves(
        band, wavecar, fx["tr"], fx["m_eff"], fx["a_prim"], fx["prim_cart"],
        fx["b_prim"], fx["b_super"],
        band.kpoints if k_list is None else k_list, **kwargs)


# ------------------------------------------------------------------ 候选 G

def test_candidate_g_for_k_returns_det_candidates_inside_bz():
    fx = _fixture()
    for k in (np.zeros(3), np.array([0.1, 0.0, 0.0]),
              np.array([0.37, 0.62, 0.0])):
        g = candidate_g_for_k(k, fx["m_eff"], fx["tr"].m_inv.T)
        assert g.shape == (9, 3)
        frac = (k + g) @ fx["tr"].m_inv.T
        assert np.all(frac >= -1e-9) and np.all(frac < 1.0 - 1e-9)


def test_candidate_g_for_k_at_gamma_agrees_with_geometry_candidate_g_vectors():
    """K=0 时逐 k 计算的候选与 geometry.candidate_g_vectors 给出同一组分数值。

    只比**分数值集合**(g 的成员可以不同), 这是两个实现口径一致的可观测量。
    """
    fx = _fixture()
    g_geo = candidate_g_vectors(fx["m_eff"])
    frac_geo = g_geo @ fx["tr"].m_inv.T
    g = candidate_g_for_k(np.zeros(3), fx["m_eff"], fx["tr"].m_inv.T)
    frac = g @ fx["tr"].m_inv.T
    assert sorted(map(tuple, np.round(frac, 9))) == \
        sorted(map(tuple, np.round(frac_geo, 9)))


def test_candidate_g_for_k_shifts_with_k_for_non_diagonal_transform():
    """一般 M 下候选集随 K 平移 —— fixture 的对角 M 无法区分, 这里用合成 M。

    用非对角 M 时, 固定 gset 会给出错误的候选, 故必须逐 k 计算。
    """
    m_eff = np.array([[2, 1, 0], [0, 2, 0], [0, 0, 1]])
    m_inv_t = np.linalg.inv(m_eff.astype(float)).T
    det = int(round(abs(np.linalg.det(m_eff))))
    sets = []
    for k in (np.zeros(3), np.array([0.13, 0.41, 0.0]),
              np.array([0.77, 0.05, 0.0])):
        g = candidate_g_for_k(k, m_eff, m_inv_t)
        assert g.shape == (det, 3)
        frac = (k + g) @ m_inv_t
        assert np.all(frac >= -1e-9) and np.all(frac < 1.0 - 1e-9)
        sets.append({tuple(np.round(x, 9)) for x in frac})
    # K=0 的候选集 == geometry.candidate_g_vectors 的分数值集合
    frac_geo = candidate_g_vectors(m_eff) @ m_inv_t
    assert sets[0] == {tuple(np.round(x, 9)) for x in frac_geo}
    # 非零 K 的候选集与 K=0 不同(否则"逐 k 计算"就没有意义)
    assert sets[1] != sets[0]
    assert sets[2] != sets[0]


def test_candidate_g_for_k_finds_all_candidates_for_large_offdiagonal_transform():
    """搜索范围必须按 |M| 的**行和**给界, 否则会漏掉离对角元素大的候选。

    这个 M 的合法候选里 g 的第三个分量可达 5, 而 max|M|+2 = 5 的立方体搜索
    范围不够 —— 用行和界(6,6,7)才找得全 16 个。
    """
    m_eff = np.array([[2, -3, 0], [1, -3, 1], [3, 2, 1]])
    m_inv_t = np.linalg.inv(m_eff.astype(float)).T
    det = int(round(abs(np.linalg.det(m_eff.astype(float)))))
    assert det == 16
    for k in (np.zeros(3), np.array([0.137, 0.419, 0.815])):
        g = candidate_g_for_k(k, m_eff, m_inv_t)
        assert g.shape == (det, 3)
        frac = (k + g) @ m_inv_t
        assert np.all(frac >= -1e-9) and np.all(frac < 1.0 - 1e-9)
        # 候选互不重复
        assert len({tuple(int(x) for x in row) for row in g}) == det


def test_candidate_g_for_k_is_robust_to_k_outside_the_first_bz():
    """K 落在 [0,1)³ 之外时(如 -0.2 / 10.3)也必须给出同一组候选分数值。

    候选集的搜索范围按 |M| 行和给界, 该界隐含假设 K ∈ [0,1)³。
    """
    fx = _fixture()
    k = np.array([0.37, 0.62, 0.0])
    g = candidate_g_for_k(k, fx["m_eff"], fx["tr"].m_inv.T)
    ref = sorted(map(tuple, np.round((k + g) @ fx["tr"].m_inv.T, 9)))
    for k_shift in (k + 1.0, k - 1.0, k + 10.0, k + np.array([1.0, -1.0, 2.0])):
        g2 = candidate_g_for_k(k_shift, fx["m_eff"], fx["tr"].m_inv.T)
        got = sorted(map(tuple, np.round(
            (np.mod(k_shift, 1.0) + g2) @ fx["tr"].m_inv.T, 9)))
        assert got == ref


# ------------------------------------------------------------------ k 点匹配

def test_match_k_raises_when_two_targets_hit_the_same_source():
    """两个不同的目标 k 落到同一个源 k(源 k 点集合缺一个)时必须报"塌缩"。

    否则会静默复用同一组系数 -> 展开结果悄悄错掉。
    """
    source = np.array([[0.0, 0.0, 0.0]])
    targets = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    with pytest.raises(ValueError, match="塌缩"):
        _match_k(targets, source)


def test_match_k_raises_when_a_target_k_is_absent():
    """目标 k 在源 k 点集合里找不到(周期距离超容差)时必须报错。"""
    with pytest.raises(ValueError, match="找不到"):
        _match_k(np.array([[0.123, 0.456, 0.0]]), np.zeros((1, 3)))


def test_match_k_matches_across_the_periodic_boundary():
    """0.9999999 与 0.0 是同一个点(周期距离), 必须匹配上。"""
    source = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    idx = _match_k(np.array([[0.99999999, 0.0, 0.0]]), source)
    assert idx.tolist() == [0]


def test_match_k_pairs_duplicate_points_one_to_one():
    """target 与 source 都含重复点时**按出现顺序一一配对**(不能塌缩)。

    回归: vaspkit 的 KPOINTS 在 Γ-X-M-Γ-Y 里把公共端点写出了多次(实测
    La3Ni2O7: Γ 出现 6 次), EIGENVAL/WAVECAR 也是 211 个含重复的 k。
    逐点 argmin 会让所有 Γ 都落到第一个 Γ 上, 其余 5 个槽永远匹配不上。
    """
    source = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    target = source.copy()
    assert _match_k(target, source).tolist() == [0, 1, 2]
    # 目标里重复点的顺序打乱后, 两个 Γ 仍各自配到不同的源槽
    target2 = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    idx = _match_k(target2, source)
    assert idx[0] == 1 and sorted(idx[1:].tolist()) == [0, 2]


def test_match_k_raises_when_duplicate_targets_exceed_duplicate_sources():
    """目标里的重复点比源里的多 → 剩下的那个无处可去, 仍报"塌缩"。

    单射保护不能被一一分配削弱: 一个源点不能被两个不同的目标复用。
    """
    source = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    target = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    with pytest.raises(ValueError, match="塌缩"):
        _match_k(target, source)


# ---------------------------------------------------- 平面波展开(端到端)

def test_unfold_with_duplicated_path_endpoints_pairs_each_copy(tmp_path):
    """路径的公共端点(Γ 出现两次)必须各自配对到 EIGENVAL/WAVECAR 的重复 k。

    回归: k 匹配改为一一分配之前, 两个 Γ 副本都会塌缩到第一个 Γ 槽,
    第二个槽永远 matched=False ⇒ 展开直接报错(La3Ni2O7 的 8 个 k 就是这样)。
    """
    from dataclasses import replace
    fx = _fixture()
    base = fx["band"]
    kd = np.vstack([base.kpoints[0], base.kpoints[1], base.kpoints[0]])

    def _repeat(arr):
        return (None if arr is None
                else np.vstack([arr[0], arr[1], arr[0]]))

    band = replace(base, kpoints=kd,
                   energies=np.vstack([base.energies[0], base.energies[1],
                                       base.energies[0]]),
                   occupations=np.vstack([base.occupations[0],
                                          base.occupations[1],
                                          base.occupations[0]]),
                   band_spin=_repeat(getattr(base, "band_spin", None)),
                   band_index_in_spin=_repeat(
                       getattr(base, "band_index_in_spin", None)))
    wavecar = str(tmp_path / "WAVECAR")
    synthetic_wavecar_for_supercell(
        wavecar, fx["sc"].lattice, _ENCUT, kd, fx["m_eff"],
        np.arange(band.energies.shape[1]) % 9, np.random.default_rng(7))
    res = unfold_supercell_plane_waves(
        band, wavecar, fx["tr"], fx["m_eff"], fx["a_prim"], fx["prim_cart"],
        fx["b_prim"], fx["b_super"], kd)
    assert res.k_cand.shape[0] == 3
    # 两个 Γ 副本的展开谱逐点相同
    assert np.allclose(res.weights[0], res.weights[2])
    assert np.allclose(res.energies[0], res.energies[2])


def test_unfold_supercell_plane_waves_shapes_and_candidate_consistency(tmp_path):
    fx = _fixture()
    wavecar = _write_fixture_wavecar(tmp_path, fx)
    res = _unfold_pw(fx, wavecar)
    k_list = fx["band"].kpoints
    n_k, det_m = k_list.shape[0], 9
    assert res.k_cand.shape == (n_k, det_m, 3)
    assert res.energies.shape[:2] == (n_k, det_m)
    assert res.weights.shape == res.energies.shape
    assert res.band_weights.shape == (n_k, det_m,
                                      fx["band"].energies.shape[1])
    # 候选原胞 k 与逐 k 计算的结果一致
    for ik, k in enumerate(k_list):
        g = candidate_g_for_k(k, fx["m_eff"], fx["tr"].m_inv.T)
        assert np.allclose(res.k_cand[ik], (k + g) @ fx["tr"].m_inv.T)
    # 完备性: 每条带在 9 个候选上的权重和 = 1(平面波基的划分 ⇒ 恒等式)
    np.testing.assert_allclose(res.band_weights.sum(axis=1), 1.0, atol=1e-9)


def test_unfold_supercell_plane_waves_reports_the_dominance_distribution(tmp_path):
    """系数集中在一个类上 ⇒ 每态主导度都是 1 ⇒ mean/min/median 全为 1。"""
    fx = _fixture()
    wavecar = _write_fixture_wavecar(tmp_path, fx)
    res = _unfold_pw(fx, wavecar)
    rep = res.dominance_report
    assert rep.mean == pytest.approx(1.0, abs=1e-9)
    assert rep.min == pytest.approx(1.0, abs=1e-9)
    assert rep.median == pytest.approx(1.0, abs=1e-9)
    assert rep.frac_above_good == pytest.approx(1.0)
    assert res.dominance == pytest.approx(1.0, abs=1e-9)


def test_unfold_supercell_plane_waves_returns_valid_mask_for_padding_slots(tmp_path):
    """补位槽(能量 +inf、权重 0)必须被有效位掩码标出来, 否则下游 argmin 会选中它。

    每条带都集中在一个候选上 ⇒ 其余 8 个候选对每条带都是补位槽。
    """
    fx = _fixture()
    wavecar = _write_fixture_wavecar(tmp_path, fx)
    res = _unfold_pw(fx, wavecar)
    assert res.valid is not None
    assert res.valid.shape == res.energies.shape
    assert np.all(np.isinf(res.energies[~res.valid]))
    assert np.all(np.isfinite(res.energies[res.valid]))
    assert np.all(res.weights[~res.valid] == 0.0)
    # 每条带恰好归属到一个候选 ⇒ 有效槽总数 = n_k × n_band(不是槽位总数)
    assert not res.valid.all()
    assert int(res.valid.sum()) == (res.energies.shape[0]
                                    * fx["band"].energies.shape[1])


def test_unfold_supercell_plane_waves_strict_dominance_enforces_per_state_floor(
        tmp_path):
    """严格开关: 一半的带集中(主导度 1)、一半摊开(~1/9) ⇒ min < 0.5。

    平均主导度仍 >= 0.5 ⇒ 默认路径放行; strict_dominance=True 必须报错。
    """
    fx = _fixture()
    nb = fx["band"].energies.shape[1]
    band_class = np.concatenate([np.arange(nb // 2) % 9,
                                 -np.ones(nb - nb // 2, dtype=int)])
    wavecar = _write_fixture_wavecar(tmp_path, fx, band_class=band_class)
    res = _unfold_pw(fx, wavecar)
    assert res.dominance_report.min < 0.5        # 摊开的那些态不达标
    assert res.dominance_report.frac_above_good == pytest.approx(0.5)
    with pytest.raises(ValueError, match="每态"):
        _unfold_pw(fx, wavecar, strict_dominance=True)


def test_unfold_supercell_plane_waves_min_dominance_relaxes_the_floor(tmp_path):
    """全部摊开 ⇒ 平均主导度 ~1/9 < 0.5 ⇒ 默认报错; --min-dominance 放宽后放行。

    对**破坏平移对称**的态(CDW、缺陷超胞)这就是放宽路径 —— 主导度低是态的
    性质, 不是展开的数值失败。
    """
    fx = _fixture()
    nb = fx["band"].energies.shape[1]
    wavecar = _write_fixture_wavecar(tmp_path, fx,
                                     band_class=-np.ones(nb, dtype=int))
    with pytest.raises(ValueError, match="主导度"):
        _unfold_pw(fx, wavecar)
    assert MIN_DOMINANCE == 0.5
    res = _unfold_pw(fx, wavecar, min_dominance=0.05)
    assert 0.05 < res.dominance < 0.5


def test_unfold_supercell_plane_waves_raises_when_det_is_one():
    """det(M) == 1 没有展开可言 —— 直接报错(不再有原胞直通分支)。"""
    m = np.eye(3, dtype=int)
    tr = Transform(m, np.eye(3))
    a = np.eye(3) * 3.0
    band = BandData(kpoints=np.zeros((1, 3)), energies=np.zeros((1, 2)),
                    occupations=np.ones((1, 2)), efermi=float("nan"))
    with pytest.raises(ValueError, match="没有展开可言"):
        unfold_supercell_plane_waves(band, "nope.wave", tr, tr.m_eff, a,
                                     np.zeros((1, 3)), reciprocal(a),
                                     reciprocal(a), band.kpoints)


# ------------------------------------------------------------ WAVECAR 守卫

def test_unfold_supercell_plane_waves_rejects_a_wavecar_with_fewer_bands(tmp_path):
    """WAVECAR 的带数少于 EIGENVAL 时必须报错(两个文件必须出自同一次计算)。"""
    fx = _fixture()
    wavecar = _write_fixture_wavecar(tmp_path, fx, band_class=np.zeros(2, int))
    with pytest.raises(ValueError, match="条带"):
        _unfold_pw(fx, wavecar)


def test_unfold_supercell_plane_waves_rejects_a_wavecar_k_outside_the_list(tmp_path):
    """WAVECAR 的 k 与 k 列表对不上时必须报错, 不能静默取最近的 k。"""
    fx = _fixture()
    path = str(tmp_path / "WAVECAR_SHIFT")
    synthetic_wavecar_for_supercell(path, fx["sc"].lattice, _ENCUT,
                                    fx["band"].kpoints + 0.5, fx["m_eff"],
                                    np.arange(fx["band"].energies.shape[1]) % 9,
                                    np.random.default_rng(5))
    with pytest.raises(ValueError, match="找不到"):
        _unfold_pw(fx, wavecar=path)


# ---------------------------------------------------- B5: WAVECAR 带数 > EIGENVAL

def test_unfold_accepts_a_wavecar_with_more_bands_than_eigenval(tmp_path):
    """EIGENVAL 40 带 / WAVECAR 48 带的合成文件不再崩(只处理 EIGENVAL 有的带)。"""
    from dataclasses import replace
    fx = _fixture()
    base = fx["band"]
    n_keep = 40
    band = replace(
        base,
        energies=base.energies[:, :n_keep],
        occupations=base.occupations[:, :n_keep],
        band_spin=(None if getattr(base, "band_spin", None) is None
                   else base.band_spin[:, :n_keep]),
        band_index_in_spin=(None if getattr(base, "band_index_in_spin", None)
                            is None else base.band_index_in_spin[:, :n_keep]),
    )
    wavecar = str(tmp_path / "WAVECAR")
    synthetic_wavecar_for_supercell(
        wavecar, fx["sc"].lattice, _ENCUT, base.kpoints, fx["m_eff"],
        np.arange(48) % 9, np.random.default_rng(5))
    res = unfold_supercell_plane_waves(
        band, wavecar, fx["tr"], fx["m_eff"], fx["a_prim"], fx["prim_cart"],
        fx["b_prim"], fx["b_super"], base.kpoints)
    assert res.energies.shape[0] == base.kpoints.shape[0]
    assert res.energies.shape[2] <= n_keep


# ------------------------------------------- B6: 特征值容差按 mismatch 放宽

def _noncollinear_magnetic_case(tmp_path, eig_shift=0.01):
    """2×1×1 的非共线磁性最小算例(4 条总带 = 每自旋 2 条)。"""
    m = np.diag([2.0, 1.0, 1.0])
    tr = Transform(m, np.linalg.inv(m))
    a_prim = np.diag([3.0, 4.0, 5.0])
    cell = tr.m_eff @ a_prim
    k = np.array([[0.0, 0.0, 0.0]])
    energies = np.array([[-5.0, -4.0, -3.0, -2.0]]) + eig_shift
    band = BandData(
        kpoints=k, energies=energies, occupations=np.ones((1, 4)),
        efermi=float("nan"), nspin=2,
        band_spin=np.array([[0, 0, 1, 1]]),
        band_index_in_spin=np.array([[0, 1, 0, 1]]))
    wavecar = str(tmp_path / "WAVECAR")
    synthetic_wavecar_for_supercell(
        wavecar, cell, _ENCUT, k, tr.m_eff, np.arange(4) % 2,
        np.random.default_rng(11))
    return tr, a_prim, k, band, wavecar


def _unfold_magnetic_case(tr, a_prim, k, band, wavecar, **kwargs):
    return unfold_supercell_plane_waves(
        band, wavecar, tr, tr.m_eff, a_prim, np.zeros((1, 3)),
        reciprocal(a_prim), reciprocal(tr.m_eff @ a_prim), k, **kwargs)


def test_eigenvalue_cross_check_keeps_the_strict_tolerance_by_default(tmp_path):
    """公度算例(默认 k_tol)特征值差 0.01 eV > 1e-3 ⇒ 必须报错。"""
    tr, a_prim, k, band, wavecar = _noncollinear_magnetic_case(
        tmp_path, eig_shift=0.01)
    with pytest.raises(ValueError, match="带对不上"):
        _unfold_magnetic_case(tr, a_prim, k, band, wavecar)


def test_eigenvalue_tolerance_is_relaxed_only_with_a_loose_k_tolerance(
        tmp_path, capsys):
    """k_tol 放宽(晶格不自洽)时才放宽特征值容差, 并打印明确告警。"""
    tr, a_prim, k, band, wavecar = _noncollinear_magnetic_case(
        tmp_path, eig_shift=0.01)
    res = _unfold_magnetic_case(tr, a_prim, k, band, wavecar, k_tol=2e-2)
    err = capsys.readouterr().err
    assert "容差已放宽" in err
    assert res.energies.shape[0] == 1
    # 无 mismatch(特征值一致)时默认严格口径照常通过
    tr0, a0, k0, band0, wc0 = _noncollinear_magnetic_case(
        tmp_path, eig_shift=0.0)
    res0 = _unfold_magnetic_case(tr0, a0, k0, band0, wc0)
    assert res0.energies.shape[0] == 1


# ------------------------------------------- B7: k 匹配距离 > 1e-2 要告警

def test_unfold_warns_when_matched_k_points_deviate_more_than_1e_2(
        tmp_path, capsys):
    """k 容差放宽后匹配到的点偏差 0.012 (>1e-2) ⇒ 必须显式告警。"""
    fx = _fixture()
    wavecar = _write_fixture_wavecar(tmp_path, fx)
    k_shift = fx["band"].kpoints + np.array([0.012, 0.0, 0.0])
    res = unfold_supercell_plane_waves(
        fx["band"], wavecar, fx["tr"], fx["m_eff"], fx["a_prim"],
        fx["prim_cart"], fx["b_prim"], fx["b_super"], k_shift, k_tol=2e-2)
    err = capsys.readouterr().err
    assert "最大偏差" in err
    assert res.energies.shape[0] == k_shift.shape[0]
    # 默认紧容差下同一偏移报"找不到" (不会静默配到 0.012 远处)
    with pytest.raises(ValueError, match="找不到"):
        unfold_supercell_plane_waves(
            fx["band"], wavecar, fx["tr"], fx["m_eff"], fx["a_prim"],
            fx["prim_cart"], fx["b_prim"], fx["b_super"], k_shift)
