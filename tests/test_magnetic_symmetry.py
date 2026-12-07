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

* **总谱**(``A_spin0 + A_spin1``)用**原胞完整点群**对称化。总谱是自旋和,
  磁化方向在其中不可见; 四方结构的对称等价方向应给出相同的展开权重。
  实测 La3Ni2O7(I4pri, 8 个操作): 只取余群(``m' = ±m``, 2/8 个操作)时 X
  的四个方向 A=0.146/0.279 不等; 用完整点群平均后统一为 0.106。
* **自旋分辨**的谱用严格子群 ``m' = +m``(翻转磁矩的操作把 ↑ 映到 ↓)。
* 这两个函数仍保留两种选项(``allow_sign_flip``), CLI 总谱**不再**用它。

不依赖外部数据文件(结构都是现造的)⇒ 开源版本也能跑。
"""
import numpy as np
import pytest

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


def _ops(lattice, symprec=1e-4):
    lat = np.asarray(lattice, dtype=float)
    return primitive_symmetry_ops(_structure(lat), symprec=symprec), lat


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

@pytest.mark.parametrize("lattice", [_fcc(), _hexagonal(), _cubic()])
def test_axial_criterion_is_satisfied(lattice):
    """选出的每个操作都必须把 m 变成 ±m(赝矢量判据), 且不含别的。"""
    ops, lat = _ops(lattice)
    b = np.asarray(reciprocal(lat))
    m = np.array([0.0, 0.0, 1.0])
    r_cart = cartesian_rotations(ops, b)
    for sign_ok, kw in ((False, {}), (True, {"allow_sign_flip": True})):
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


def test_cartesian_rotations_are_orthogonal():
    """R_cart 必须是正交阵(否则"方向"的比较没有意义)。"""
    ops, lat = _ops(_fcc())
    b = np.asarray(reciprocal(lat))
    for rc in cartesian_rotations(ops, b):
        assert np.allclose(rc @ rc.T, np.eye(3), atol=1e-8)
        assert abs(abs(np.linalg.det(rc)) - 1.0) < 1e-8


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

    这是 CLI 对**总谱**用完整点群的依据: La3Ni2O7(I4pri) 只取余群
    (m'=±z, 2/8 个操作)时 X 的四个方向 A=0.146/0.279 不等, 完整点群
    平均后统一。这里验证完整点群确实把这些方向连通。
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
