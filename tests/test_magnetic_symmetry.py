"""磁性体系的对称化分组: "保持磁化方向"的子群。

被测对象: :func:`unfoldfs.geometry.ops_preserving_magnetization` 与
:func:`unfoldfs.geometry.ops_preserving_plane`。

为什么要有这两个函数: 磁性体系的**自旋分辨**谱**不能**用完整点群做轨道平均 ——

* 磁矩是**赝矢量**: ``m' = det(R)·R·m``。镜像会翻转磁矩 ⇒ 用极向量判据
  (``R·m = m``)会把"翻转磁矩的镜面"误当成保持磁化的操作 ⇒ 自旋分辨的谱
  被混在一起(fcc 沿 z: 极向量判据选出 8 个, 其中 4 个正是翻转磁矩的镜面);
* 自旋分辨的谱: 磁化有序的态**不是**完整点群下的不变态(把 m 映到别的方向
  的操作会把态映到另一个态)⇒ 只能在"保持磁化方向"的严格子群 ``m' = +m``
  里平均。

**CLI 策略**(unfold/band/fs):

* **总谱**(``A_spin0 + A_spin1``)默认用**余群** ``m' = ±m`` 对称化
  (``allow_sign_flip=True``)。翻转磁矩的操作把 ↑ 映到 ↓, 总谱(自旋和)不变;
  把 m 映到别的方向的操作**不在**任何磁性对称群里 —— 完整点群会强加体系
  没有的对称性(实测铁磁 fcc Ni: 总谱 δ(R) 对余群 16 个操作 = 0, 对完整
  点群 48 个操作 = 9.9e-2)。La3Ni2O7(I4pri, 8 个操作)在几何公式修复后
  严格子群 4 / 余群 8 = 完整点群 8 ⇒ 两种策略给出相同操作集。
* **自旋分辨**的谱用严格子群 ``m' = +m``(翻转磁矩的操作把 ↑ 映到 ↓)。
* 显式开关 ``--magnetic-symmetrization {coset,full}``(默认 ``coset``)可复现
  5333415 的旧行为(``full`` = 原胞完整点群, 打印警告)。
* 这两个函数仍保留两种选项(``allow_sign_flip``)。

不依赖外部数据文件(结构都是现造的)⇒ 开源版本也能跑。
"""
import numpy as np
import pytest

from unfoldfs import cli
from unfoldfs.geometry import (Structure, cartesian_rotations,
                               ops_preserving_magnetization,
                               ops_preserving_plane, primitive_symmetry_ops,
                               reciprocal)


def _structure(lattice):
    return Structure(lattice=np.asarray(lattice, dtype=float),
                     positions=np.zeros((1, 3)), species=("X",))


def _fcc(a=3.523):
    h = a / 2.0
    return [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]


def _hexagonal(a=3.28, c=13.07):
    return [[a, 0.0, 0.0],
            [-a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, c]]


def _cubic(a=3.0):
    return [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]


def _tetragonal(a=3.36, c=14.0):
    """I 心四方原胞(非对角基)。

    对角的 P4 基会让 A 对称 ⇒ A·R·A⁻¹ 与 Aᵀ·R·A⁻ᵀ 恰好相同, 掩盖错误;
    I 心原胞是真正的非正交晶格。
    """
    return [[-a / 2.0, a / 2.0, c / 2.0],
            [a / 2.0, -a / 2.0, c / 2.0],
            [a / 2.0, a / 2.0, -c / 2.0]]


def _ops(lattice, symprec=1e-4):
    lat = np.asarray(lattice, dtype=float)
    return primitive_symmetry_ops(_structure(lat), symprec=symprec), lat


def _independent_cartesian_rotations(ops, b):
    """独立于被测实现的笛卡尔旋转: 行向量约定 R_cart = Aᵀ R A⁻ᵀ, A = 2π B⁻ᵀ。

    不调用 ``cartesian_rotations`` —— 避免"用实现自己的输出做真值"的同源自证。
    """
    a_mat = 2.0 * np.pi * np.linalg.inv(np.asarray(b, dtype=float)).T
    a_inv = np.linalg.inv(a_mat)
    return np.array([a_mat.T @ np.asarray(r, dtype=float) @ a_inv.T
                     for r in ops.rotations])


# ------------------------------------------------------------------ 计数

def test_fcc_magnetization_subgroups():
    ops, lat = _ops(_fcc())
    b = np.asarray(reciprocal(lat))
    strict = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0))
    co = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0),
                                      allow_sign_flip=True)
    assert len(strict.rotations) == 8
    assert len(co.rotations) == 16
    assert len(co.rotations) > len(strict.rotations)


def test_hexagonal_magnetization_subgroups():
    ops, lat = _ops(_hexagonal())
    b = np.asarray(reciprocal(lat))
    strict = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0))
    co = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0),
                                      allow_sign_flip=True)
    # 单原子六方原胞的点群是 D6h(24 个操作): 12 个保持磁化方向, 12 个翻转
    assert len(strict.rotations) == 12
    assert len(co.rotations) == 24


@pytest.mark.parametrize("m_hat", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                         ids=["m_x", "m_y"])
def test_hexagonal_inplane_magnetization_subgroups(m_hat):
    """六方(D6h)面内磁化: 严格子群 4 / 余群 8。

    修复前 A·R·A⁻¹ 在六方晶格上不是正交阵: m∥x 只选出 2/4(漏选);
    m∥y 数目碰巧对(4/8)但集合错 —— 混进 2 个把 ŷ 转到 (-√3/2, 1/2, 0)
    的操作。这里再用独立解析的笛卡尔旋转逐操作把关。
    """
    ops, lat = _ops(_hexagonal())
    b = np.asarray(reciprocal(lat))
    m = np.asarray(m_hat, dtype=float)
    strict = ops_preserving_magnetization(ops, b, m)
    co = ops_preserving_magnetization(ops, b, m, allow_sign_flip=True)
    assert len(strict.rotations) == 4
    assert len(co.rotations) == 8
    r_cart = _independent_cartesian_rotations(ops, b)
    chosen = {tuple(int(x) for x in np.asarray(r).ravel())
              for r in strict.rotations}
    for i, rc in enumerate(r_cart):
        key = tuple(int(x) for x in np.asarray(ops.rotations[i]).ravel())
        m2 = float(np.linalg.det(rc)) * (rc @ m)
        assert (key in chosen) == (np.linalg.norm(m2 - m) < 1e-6)


def test_hexagonal_z_magnetization_regression_lock():
    """回归锁: 六方 m∥z 的严格子群=12 / 余群=24, 且与旧公式 A R A⁻¹ 的
    选择集合逐位相同(A1 修复不改变 m∥z 的既有结论)。"""
    ops, lat = _ops(_hexagonal())
    b = np.asarray(reciprocal(lat))
    strict = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0))
    co = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0),
                                      allow_sign_flip=True)
    assert len(strict.rotations) == 12
    assert len(co.rotations) == 24

    def keys(sub):
        return {tuple(int(x) for x in np.asarray(r).ravel())
                for r in sub.rotations}

    a_mat = 2.0 * np.pi * np.linalg.inv(b).T
    a_inv = np.linalg.inv(a_mat)
    old_r = np.array([a_mat @ np.asarray(r, dtype=float) @ a_inv
                      for r in ops.rotations])
    m = np.array([0.0, 0.0, 1.0])
    old_strict, old_co = set(), set()
    for i, rc in enumerate(old_r):
        m2 = float(np.linalg.det(rc)) * (rc @ m)
        key = tuple(int(x) for x in np.asarray(ops.rotations[i]).ravel())
        if np.linalg.norm(m2 - m) < 1e-6:
            old_strict.add(key)
        if min(np.linalg.norm(m2 - m), np.linalg.norm(m2 + m)) < 1e-6:
            old_co.add(key)
    assert keys(strict) == old_strict
    assert keys(co) == old_co


def test_inplane_magnetization_differs():
    """面内磁化的子群与沿 z 的**不同**(大小可能相同, 成员不同)⇒ 给错方向
    会静默混自旋。"""
    ops, lat = _ops(_fcc())
    b = np.asarray(reciprocal(lat))
    z = ops_preserving_magnetization(ops, b, (0.0, 0.0, 1.0))
    x = ops_preserving_magnetization(ops, b, (1.0, 0.0, 0.0))
    key = lambda sub: {tuple(int(v) for v in np.asarray(r).ravel())
                       for r in sub.rotations}
    assert key(z) != key(x)
    # 两者只重叠恒等与少数几个操作
    assert len(key(z) & key(x)) <= 2


# ------------------------------------------------------------------ 判据

@pytest.mark.parametrize("lattice", [_fcc(), _hexagonal(), _cubic(), _tetragonal()],
                         ids=["fcc", "hexagonal", "cubic", "tetragonal"])
def test_axial_criterion_is_satisfied(lattice):
    """选出的每个操作都必须把 m 变成 ±m(赝矢量判据), 且不含别的。

    真值**独立于被测实现**: 不调用 cartesian_rotations, 直接按行向量约定
    的解析式 R_cart = Aᵀ R A⁻ᵀ 构造笛卡尔旋转; 对多个磁化方向验证选出的
    集合与判据逐个吻合。
    """
    ops, lat = _ops(lattice)
    b = np.asarray(reciprocal(lat))
    r_cart = _independent_cartesian_rotations(ops, b)
    for m_hat in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        m = np.asarray(m_hat, dtype=float)
        for kw in ({}, {"allow_sign_flip": True}):
            sub = ops_preserving_magnetization(ops, b, m, **kw)
            chosen = {tuple(int(x) for x in np.asarray(r).ravel())
                      for r in sub.rotations}
            for i, rc in enumerate(r_cart):
                m2 = float(np.linalg.det(rc)) * (rc @ m)
                ok = np.linalg.norm(m2 - m) < 1e-6
                if kw.get("allow_sign_flip"):
                    ok = ok or np.linalg.norm(m2 + m) < 1e-6
                key = tuple(int(x) for x in np.asarray(ops.rotations[i]).ravel())
                assert (key in chosen) == bool(ok)


@pytest.mark.parametrize("lattice", [_fcc(), _hexagonal(), _cubic(), _tetragonal()],
                         ids=["fcc", "hexagonal", "cubic", "tetragonal"])
def test_cartesian_rotations_are_orthogonal(lattice):
    """R_cart 必须是正交阵(否则"方向"的比较没有意义)。

    必须覆盖非立方晶格: A·R·A⁻¹ 在 fcc/立方(A 对称)下恰好正交,
    在六方/四方原胞上却不是正交阵 ⇒ 只测 fcc 测不出公式错误。
    """
    ops, lat = _ops(lattice)
    b = np.asarray(reciprocal(lat))
    rc_all = cartesian_rotations(ops, b)
    assert len(rc_all) > 0
    for rc in rc_all:
        assert np.allclose(rc @ rc.T, np.eye(3), atol=1e-8)
        assert abs(abs(np.linalg.det(rc)) - 1.0) < 1e-8


@pytest.mark.parametrize("lattice", [_fcc(), _hexagonal(), _cubic(), _tetragonal()],
                         ids=["fcc", "hexagonal", "cubic", "tetragonal"])
def test_cartesian_rotations_match_the_row_vector_analytic_formula(lattice):
    """R_cart = Aᵀ R A⁻ᵀ(行向量约定: v = Aᵀ s, s' = R s)。

    锁定公式方向: 旧式 A R A⁻¹ 在非立方晶格上既不正交, 也不与独立的
    解析表达式吻合。
    """
    ops, lat = _ops(lattice)
    b = np.asarray(reciprocal(lat))
    assert np.allclose(cartesian_rotations(ops, b),
                       _independent_cartesian_rotations(ops, b), atol=1e-10)


def test_mirror_flips_axial_magnetization():
    """镜面( det = -1 )把磁矩翻转 ⇒ 不能进自旋分辨的子群。

    ⚠ 用极向量判据(R·m = m)会**选中**这些镜面 ⇒ 混自旋。
    """
    ops, lat = _ops(_cubic())
    b = np.asarray(reciprocal(lat))
    m = np.array([0.0, 0.0, 1.0])
    strict = ops_preserving_magnetization(ops, b, m)
    for r in strict.rotations:
        idx = tuple(int(x) for x in np.asarray(r).ravel())
        rc = None
        for i, r2 in enumerate(ops.rotations):
            if tuple(int(x) for x in np.asarray(r2).ravel()) == idx:
                rc = cartesian_rotations(ops, b)[i]
                break
        assert rc is not None
        assert float(np.linalg.det(rc)) * (rc @ m)[2] > 0.5


# ------------------------------------------------------------------ 平面

def test_ops_preserving_plane():
    ops, lat = _ops(_fcc())
    b = np.asarray(reciprocal(lat))
    at_zero = ops_preserving_plane(ops, 2, 0.0)
    at_half = ops_preserving_plane(ops, 2, 0.5)
    at_other = ops_preserving_plane(ops, 2, 0.25)
    # 切片在 z ≡ 0 或 0.5 ⇒ 反号也把切片映到自身; 别的取值不行
    assert len(at_zero.rotations) == len(at_half.rotations)
    assert len(at_other.rotations) < len(at_zero.rotations)
    for r in at_zero.rotations:
        col = np.asarray(r)[:, 2]
        assert abs(abs(float(col[2])) - 1.0) < 1e-8


def test_zero_magnetization_direction_rejected():
    ops, lat = _ops(_fcc())
    b = np.asarray(reciprocal(lat))
    with pytest.raises(ValueError):
        ops_preserving_magnetization(ops, b, (0.0, 0.0, 0.0))


def test_full_point_group_links_all_four_x_directions():
    """完整点群把 X 的四个方向(0,±½,0)/(±½,0,0)放进同一轨道。

    纯几何事实(不依赖磁性策略): 完整点群确实把这四个方向连通。
    (A1 修复几何公式后 La3Ni2O7 的余群 = 完整点群 = 8 个操作, 这条不再
    作为"总谱用完整点群"的依据 —— 默认策略是余群。)
    """
    lat = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 6.0]]   # P4/mmm
    ops, _ = _ops(lat)
    assert len(ops.rotations) >= 16
    xs = [np.array([0.0, 0.5, 0.0]), np.array([0.0, -0.5, 0.0]),
          np.array([0.5, 0.0, 0.0]), np.array([-0.5, 0.0, 0.0])]
    orbit = set()
    for o in range(len(ops.rotations)):
        img = np.mod(ops.apply(np.array([[0.0, 0.5, 0.0]]), o)[0], 1.0)
        orbit.add(tuple(np.round(img, 6)))
    for k in xs:
        assert tuple(np.round(np.mod(k, 1.0), 6)) in orbit


# ------------------------------------------------------------------ CLI 策略

def _keys(sub):
    return {tuple(int(x) for x in np.asarray(r).ravel())
            for r in sub.rotations}


def test_fcc_total_spectrum_default_uses_coset_not_full_point_group():
    """fcc(48 ops) m∥z: 余群 16, 严格子群 8, 完整点群 48。

    默认策略(coset)下总谱必须用余群 16 个操作的集合; 只有显式
    ``--magnetic-symmetrization full`` 才退回复现旧行为的完整点群 48。
    """
    ops, lat = _ops(_fcc())
    assert len(ops.rotations) == 48
    b = np.asarray(reciprocal(lat))
    m = (0.0, 0.0, 1.0)
    strict = ops_preserving_magnetization(ops, b, m)
    coset = ops_preserving_magnetization(ops, b, m, allow_sign_flip=True)
    assert len(strict.rotations) == 8
    assert len(coset.rotations) == 16

    parser = cli.build_parser()
    args = parser.parse_args(["unfold", "--dir", "x", "--wavecar", "y"])
    assert cli._magnetic_strategy(args) == "coset"
    default_total = cli._magnetic_total_ops(
        ops, b, m, cli._magnetic_strategy(args))
    assert len(default_total.rotations) == 16
    assert _keys(default_total) == _keys(coset)

    full_total = cli._magnetic_total_ops(ops, b, m, "full")
    assert len(full_total.rotations) == 48
    assert _keys(full_total) == _keys(ops)

