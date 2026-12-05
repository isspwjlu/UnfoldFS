"""出图脚本的几何层测试: 切片平面坐标系 + 第一 BZ 截面(任意晶系)。

被测对象是 ``scripts/figures/plot_fs.py`` 里的几何函数(论文图与任意晶系
出图共用)。断言都用**解析可算**的结构:

* **六方**(论文体系): 截面必须与 ``bz_hexagon`` 一致, 且切片平面的 2×2
  基必须与旧的 ``b_prim[:2,:2]`` **逐位相同**(⇒ 论文图不受影响);
* **简单立方**: 第一 BZ 是立方体 ⇒ 面内截面是**正方形**, 半宽 = |b|/2;
* **fcc**: 第一 BZ 是截半立方体 ⇒ 与 (1,1,−1) 面平行的截面是**六边形**,
  半径可解析求出(见 ``_fcc_section_radii``)。

不依赖任何外部数据文件(结构都是现造的)⇒ 开源版本也能跑。
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

import plot_fs as P  # noqa: E402
from unfoldfs.geometry import reciprocal  # noqa: E402


def _hexagonal(a=3.0, c=6.0):
    """六方原胞(a1、a2 在 xy 面内, 夹角 120°; a3 沿 z)。"""
    return np.array([[a, 0.0, 0.0],
                     [-a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
                     [0.0, 0.0, c]])


def _cubic(a=3.0):
    return np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])


def _fcc(a=3.0):
    """fcc 原胞(面心立方 ⇒ 倒格矢是 bcc)。"""
    h = a / 2.0
    return np.array([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])


def _fcc_section_radius(a):
    """fcc 的切片截面(过原点)的解析半径。

    fcc 原胞 a1=(0,h,h)、a2=(h,0,h)、a3=(h,h,0) ⇒ 倒格矢 ∝ (−1,1,1)、
    (1,−1,1)、(1,1,−1); 切片平面 = b1、b2 张成的面, 法向 ∝ (1,1,0) ⇒
    以倒格矢的常规立方胞为参考(边长 a_rec = 4π/a), 平面是 x + y = 0。
    第一 BZ = {|x|,|y|,|z| ≤ a_rec/2, |x|+|y|+|z| ≤ 3a_rec/4}, 于是截面 =
    {2|x| + |z| ≤ 3a_rec/4}(菱形) 再被 |z| ≤ a_rec/2 切掉上下两角 ⇒
    **六边形**, 六个顶点**等半径** 3a_rec/(4√2)。
    """
    a_rec = 4.0 * np.pi / a
    return 3.0 * a_rec / (4.0 * np.sqrt(2.0))


# ------------------------------------------------------------------ 六方

def test_hexagonal_is_detected():
    b = np.asarray(reciprocal(_hexagonal()))
    assert P.is_hexagonal_2d(b)
    assert not P.is_hexagonal_2d(np.asarray(reciprocal(_cubic())))
    assert not P.is_hexagonal_2d(np.asarray(reciprocal(_fcc())))


def test_hexagonal_slice_frame_matches_legacy_2x2():
    """六方的切片基必须与旧的 b_prim[:2,:2] **逐位相同** ⇒ 论文图不变。"""
    b = np.asarray(reciprocal(_hexagonal()))
    u, v, n, B2 = P.slice_frame(b)
    assert np.allclose(B2, b[:2, :2], atol=0.0, rtol=0.0)
    assert np.allclose(np.abs(n), [0.0, 0.0, 1.0])


def test_hexagonal_section_equals_bz_hexagon():
    b = np.asarray(reciprocal(_hexagonal()))
    hexv = P.bz_hexagon(b)
    poly = P.bz_slice_polygon(b)
    assert len(poly) == 6
    assert np.abs(np.sort(hexv, axis=0) - np.sort(poly, axis=0)).max() < 1e-12


# ------------------------------------------------------------------ 立方

def test_cubic_section_is_a_square():
    b = np.asarray(reciprocal(_cubic()))
    u, v, n, B2 = P.slice_frame(b)
    poly = P.bz_slice_polygon(b, u, v, n)
    assert len(poly) == 4
    half = 0.5 * float(np.linalg.norm(b[0]))
    assert np.allclose(np.abs(poly), half, atol=1e-9)


# ------------------------------------------------------------------ fcc

def test_fcc_section_is_a_hexagon_with_analytic_radius():
    a = 3.523
    b = np.asarray(reciprocal(_fcc(a)))
    u, v, n, B2 = P.slice_frame(b)
    poly = P.bz_slice_polygon(b, u, v, n)
    assert len(poly) == 6
    radii = np.linalg.norm(poly, axis=1)
    # 六个顶点等半径(见 _fcc_section_radius 的推导)
    assert np.allclose(radii, _fcc_section_radius(a), atol=1e-8)


def test_fcc_slice_frame_is_orthonormal():
    """切片平面的 2D 基必须正交且归一(否则画出来的图会被拉伸)。"""
    b = np.asarray(reciprocal(_fcc()))
    u, v, n, _ = P.slice_frame(b)
    assert abs(float(u @ v)) < 1e-12
    assert abs(float(np.linalg.norm(u)) - 1.0) < 1e-12
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-12
    assert abs(float(u @ n)) < 1e-12
    assert abs(float(v @ n)) < 1e-12


def test_offset_section_shrinks():
    """切片平面偏离中心 ⇒ 截面按几何收缩(偏心 d 的符号要正确)。

    用简单立方的**面对角线**平面(法向 (1,1,0)/√2): 立方体的中心截面是
    一个矩形, 偏心 d 之后两端被切掉 ⇒ 最大半径变小。

    ⚠ 沿 z 方向偏心时截面**不变**(立方体沿 z 是棱柱)—— 这也是
       "偏心只改常数项" 的实现没错的旁证。
    """
    b = np.asarray(reciprocal(_cubic()))
    n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    u = b[0] - float(b[0] @ n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    poly0 = P.bz_slice_polygon(b, u, v, n, d=0.0)
    d = 0.2 * float(np.linalg.norm(b[2]))
    poly1 = P.bz_slice_polygon(b, u, v, n, d=d)
    r0 = np.linalg.norm(poly0, axis=1).max()
    r1 = np.linalg.norm(poly1, axis=1).max()
    assert r1 < r0

    # 沿棱柱方向偏心 ⇒ 截面不变
    u2, v2, n2, _ = P.slice_frame(b)
    same0 = P.bz_slice_polygon(b, u2, v2, n2, d=0.0)
    same1 = P.bz_slice_polygon(b, u2, v2, n2, d=d)
    assert np.abs(np.sort(same0, axis=0) - np.sort(same1, axis=0)).max() < 1e-9
