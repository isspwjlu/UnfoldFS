"""**三维体系**的费米面: 第一 BZ 线框 + 自旋分辨的费米面(3D 曲线)。

为什么 3D 体系不能用 2D 切片图:
    3D 体系的布里渊区是**三维多面体** —— fcc 的第一 BZ 是**截半立方体**
    (truncated octahedron), bcc 是菱形十二面体。2D 图里画的那个轮廓只是它
    在某个方向上的**截面或投影**, 不是 BZ 本身 ⇒ 画 fcc 时那个六边形看着
    就不像 fcc 的 BZ(六方体系没有这个问题: 它的 BZ 就是二维的六边形)。
    ⇒ 这里直接画 3D: BZ 线框 + 费米面曲线。

费米面怎么来:
    * 逐 kz 层取脊顶场 E*(k)(与 2D 管线同一套三道闸门, 见 unfoldfs.fs);
    * 零等值线在 **3D 里折回第一 BZ**(3D Wigner-Seitz)⇒ 曲线真的在 BZ 里;
    * 自旋分辨: 每个自旋用**自己的**谱函数 ⇒ up / down 两张图, **没有**
      "总谱费米面"(总谱的脊顶是两个通道里更强的那一个, 画出来是混合的)。

用法:
    python plot_fs_3d_bz.py --prim PRIMCELL.vasp --npz "A(k,E).npz" \
        --spins "0,1" --titles "自旋↑ (up),自旋↓ (down)" --out fs3d.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyvista as pv
from pyvista import Plotter

from unfoldfs.fs import blur_cartesian, crest_curves
from unfoldfs.geometry import read_poscar, reciprocal

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------ 数据

def load3d(npz_path: str, spin=None):
    """读 A(k,E).npz 的**三维**网格 -> (A, e_grid, e_f, sigma, k_frac, n1,n2,n3)。

    网格点序 i1·n2·n3 + i2·n3 + i3 ⇒ 直接 reshape 成 (n1, n2, n3, n_E) ✓。
    ``spin`` = None(总谱) / 0 / 1(自旋分辨)。
    """
    d = np.load(npz_path, allow_pickle=True)
    kf = np.asarray(d["k_frac"], dtype=float)
    n1 = len(np.unique(np.round(kf[:, 0], 12)))
    n2 = len(np.unique(np.round(kf[:, 1], 12)))
    n3 = len(np.unique(np.round(kf[:, 2], 12)))
    if n1 * n2 * n3 != kf.shape[0]:
        raise ValueError("这个 npz 不是三维网格(%d×%d×%d ≠ %d 点)"
                         % (n1, n2, n3, kf.shape[0]))
    n_e = np.asarray(d["e_grid"]).shape[0]
    if spin is None:
        a = np.asarray(d["A"], dtype=float)
    else:
        key = "A_spin%d" % int(spin)
        if key not in d.files:
            raise ValueError("npz 里没有 %s —— 该文件可能不是磁性算例的输出"
                             % key)
        a = np.asarray(d[key], dtype=float)
    a = a.reshape(n1, n2, n3, n_e)
    return (a, np.asarray(d["e_grid"], dtype=float), float(d["ef"]),
            float(d["sigma"]), kf, n1, n2, n3)


def crest3d(a, e_grid, e_f, sigma, *, win=0.20, max_shift=0.25,
             min_weight_frac=0.02, blur_cells=1.0, b2d=None, b3d=None,
             wref=None, blur3d_cells=0.0):
    """逐 kz 层取脊顶场, 拼成 (n1, n2, n3) —— 三道闸门与 2D 管线一致。

    ① 峰必须是**真的局域极大**(A[j-1] < A[j] > A[j+1]);
    ② |E*(k) − E_F| < max_shift;
    ③ A(k, E_F) > min_weight_frac · max A。

    通过的给 E*(k)(eV), 其余给 NaN ⇒ 等值线自然断开。

    ⚠ ``wref``: 闸门③的**参照最大值**。自旋分辨时必须用**总谱**的最大值 ——
      用该自旋自己的最大值, 一个"几乎没有态"的通道(E_F 处只有高斯尾巴)会以
      自己的小峰值为参照 ⇒ 门槛同样很小 ⇒ **凭空造出费米面**(实测铁磁 Ni 的
      多数自旋: 多数自旋的 d 带在 E_F 处已填满, 本该没有费米面)。
    """
    from unfoldfs.fs import crest_field
    out = np.full(a.shape[:3], np.nan)
    for k3 in range(a.shape[2]):
        c = crest_field(a[:, :, k3, :], e_grid, e_f, sigma, win=win,
                        max_shift=max_shift,
                        min_weight_frac=min_weight_frac,
                        b2d=b2d, blur_cells=0.0)
        if blur_cells and b2d is not None:
            c = blur_cartesian(c, b2d, blur_cells, b3d=b3d)
        if wref is not None:
            # 闸门③改用总谱的尺度: 该自旋在 E_F 处没有态的地方直接砍掉
            a_ef = a[:, :, k3, int(np.argmin(np.abs(e_grid - e_f)))]
            c = np.where(a_ef >= min_weight_frac * wref, c, np.nan)
        out[:, :, k3] = c
    if blur3d_cells:
        out = blur3d(out, blur3d_cells, b3d)
    return out


def refine_slices(crest, weight, b_plane, sigma_cells, n_out):
    """把每一层的脊顶场用**协变高斯插值**重建到 n_out×n_out 的细网格。

    12×12 的网格太粗: 直接提等值线得到的是**折线碎片**(采样不足, 不是物理)
    ⇒ 与 2D 管线的 ``--refine`` 同一套核、同一个口径。

    ``b_plane``: 切片平面内的 2×2 倒格矢基(行=倒格矢, 列=平面内正交分量)
    ⇒ **不能**用 ``b_prim[:2,:2]``: fcc 的面内 2×2 块是**奇异**的(行列式 0)
    ⇒ 倒格矢的 xy 分量互相平行 ⇒ 那个映射退化 ✗。
    """
    import plot_fs as P
    f = (np.arange(n_out) + 0.5) / n_out - 0.5
    F1, F2 = np.meshgrid(f, f, indexing="ij")
    cart = np.stack([F1 * b_plane[0, 0] + F2 * b_plane[1, 0],
                     F1 * b_plane[0, 1] + F2 * b_plane[1, 1]],
                    axis=-1).reshape(-1, 2)
    out = np.empty((n_out, n_out, crest.shape[2]))
    wout = np.empty((n_out, n_out, crest.shape[2]))
    for k3 in range(crest.shape[2]):
        vals = P.sample_equiv(crest[:, :, k3], cart, b_plane, sigma_cells)
        out[:, :, k3] = vals.reshape(n_out, n_out)
        wvals = P.sample_equiv(weight[:, :, k3], cart, b_plane, sigma_cells)
        wout[:, :, k3] = wvals.reshape(n_out, n_out)
    return out, wout, f


def symmetrize3d(field, ops, b_prim):
    """三维场的**点群轨道平均**(NaN 安全)。

    为什么必需: 脊顶场 E*(k) 取的是"主峰"的能量, 而主峰在对称相关点上可能
    属于**不同的带** ⇒ E* 不协变 ⇒ 零等值面会碎成一地麻点 ✗。
    二维管线靠 symmetrize_field 解决 ✓, 三维要自己写一份。

    ⚠ 操作必须**保持该切片平面**(把别的 kz 层的点混进来等于把不同平面平均)。
    """
    from unfoldfs.geometry import rotation_inverse
    f = np.asarray(field, dtype=float)
    n1, n2, n3 = f.shape
    idx = np.arange(n1 * n2 * n3)
    frac = np.column_stack([(idx // (n2 * n3)) / n1,
                             ((idx // n3) % n2) / n2,
                             (idx % n3) / n3])
    vals = f.ravel()
    out = np.zeros_like(vals)
    cnt = np.zeros_like(vals)
    for r in np.asarray(ops.rotations if hasattr(ops, "rotations") else ops):
        f2 = np.mod(frac @ rotation_inverse(r), 1.0)
        i2 = np.rint(f2[:, 0] * n1).astype(int) % n1
        j2 = np.rint(f2[:, 1] * n2).astype(int) % n2
        k2 = np.rint(f2[:, 2] * n3).astype(int) % n3
        img = vals[(i2 * n2 + j2) * n3 + k2]
        ok = np.isfinite(img)
        np.add.at(out, (i2 * n2 + j2) * n3 + k2, np.where(ok, img, 0.0))
        np.add.at(cnt, (i2 * n2 + j2) * n3 + k2, ok.astype(float))
    res = np.where(cnt > 0, out / np.maximum(cnt, 1e-12), np.nan)
    return res.reshape(f.shape)


def blur3d(field, sigma_cells, b_prim, rmax=2.0):
    """三维的笛卡尔等距高斯模糊(周期边界, NaN 安全)。

    二维模糊只处理切片平面内 ✗ —— 三维的脊顶场在 kz 方向也会"换带"跳变
    ⇒ 不模糊的话等值面会碎成一地麻点 ✗。
    """
    b = np.asarray(b_prim, dtype=float)
    h = float(np.linalg.norm(b[0]))
    sigma = sigma_cells * h
    R = int(max(1, np.ceil(rmax * sigma / h)))
    offs, wts = [], []
    for a in range(-R, R + 1):
        for c in range(-R, R + 1):
            for e in range(-R, R + 1):
                if a == 0 and c == 0 and e == 0:
                    continue
                d = a * b[0] + c * b[1] + e * b[2]
                r = float(np.linalg.norm(d))
                if r > rmax * sigma:
                    continue
                offs.append((a, c, e))
                wts.append(np.exp(-r * r / (2.0 * sigma * sigma)))
    if not offs:
        return field
    wts = np.asarray(wts)
    wts = wts / wts.sum()
    num = np.zeros_like(field)
    den = np.zeros_like(field)
    for (a, c, e), w in zip(offs, wts):
        sh = np.roll(np.roll(np.roll(field, -a, axis=0), -c, axis=1), -e, axis=2)
        ok = np.isfinite(sh)
        num += w * np.where(ok, sh, 0.0)
        den += w * ok
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def fs_surface(crest, b_prim, e_f, level=0.0):
    """脊顶场的零等值面 -> 三维费米面**面**(marching cubes)。

    为什么不用"一叠等值线": 32 个切片的等值线堆在一起看着像一块板 ✗,
    不像费米面。真正的费米面是**面** ⇒ 用零等值面。

    ⚠ **周期平铺**: 谱函数在原胞基下周期 ⇒ 场也是周期的 ⇒ 直接在
      12/32 个点上提等值面会把跨边界的面切掉(Γ 附近的面会被切成四块 ✗)。
      ⇒ 先 3×3×3 平铺, 在中间那一块上取面(= 完整的一个费米面)✓。
    ⚠ 闸门外的 NaN 要换成**负的大数**(不是 0!)⇒ 等值面不会在那里出现 ✓。
    """
    import pyvista as pv
    from skimage.measure import marching_cubes
    b = np.asarray(b_prim, dtype=float)
    f = np.asarray(crest, dtype=float)
    f = np.where(np.isfinite(f), f - e_f, -1.0e3)
    n1, n2, n3 = f.shape
    tiled = np.tile(f, (3, 3, 3))
    # 笛卡尔坐标: 分数 (x, y, z) -> x·b1 + y·b2 + z·b3
    # marching_cubes 给的是**数组下标**坐标 ⇒ 换算回分数坐标再映到笛卡尔
    verts, faces, _, _ = marching_cubes(tiled, level=level)
    # ⚠ 闸门外的 NaN 被换成了 -1e3 ⇒ marching cubes 会在**有效区与无效区的
    #   边界**上生成一层面(那不是费米面 ✗)⇒ 把沾到无效区的三角形删掉。
    # ⚠ 把无效区**膨胀一格**再屏蔽: 有效区与无效区的交界上 marching cubes
    #   会长出一层面(边界三角形 ✓)⇒ 不膨胀就留下一圈麻点 ✗
    from scipy.ndimage import binary_dilation
    valid_t = binary_dilation(np.tile(np.isfinite(f), (3, 3, 3)),
                              iterations=1)
    vi = np.clip(np.rint(verts).astype(int), 0,
                 np.array(valid_t.shape) - 1)
    v_ok = valid_t[vi[:, 0], vi[:, 1], vi[:, 2]]
    faces = faces[v_ok[faces].all(axis=1)]
    frac = (verts - np.array([n1, n2, n3], dtype=float)) / np.array(
        [n1, n2, n3], dtype=float)
    # 只留中间那一块(一个完整的费米面; 平铺后外面两圈是它的周期像)
    inside = np.all(np.abs(frac) <= 0.5 + 1e-6, axis=1)
    faces = faces[inside[faces].all(axis=1)]
    if not len(faces):
        return pv.PolyData()
    # 只保留用到的顶点(否则孤立点会被当成点云画出来 ✗)
    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=int)
    remap[used] = np.arange(len(used))
    surf = pv.PolyData((frac @ b)[used])
    surf.faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64),
                            remap[faces].astype(np.int64)]).ravel()
    return surf


def _inside_bz(points, b_prim):
    """点是否在第一 BZ(WS 胞)内 —— 用半空间判据(精确)。"""
    b = np.asarray(b_prim, dtype=float)
    groups = {}
    for i in range(-2, 3):
        for j in range(-2, 3):
            for k in range(-2, 3):
                if i == 0 and j == 0 and k == 0:
                    continue
                g = i * b[0] + j * b[1] + k * b[2]
                ln = float(np.linalg.norm(g))
                if ln < 1e-12:
                    continue
                key = tuple(np.round(g / ln, 6))
                if key not in groups or ln < groups[key][0]:
                    groups[key] = (ln, g)
    A = np.asarray([g for _, g in groups.values()], dtype=float)
    c = 0.5 * np.sum(A * A, axis=1)
    return np.all(np.asarray(points) @ A.T <= c[None, :] + 1e-9, axis=1)


def _clip_to_bz(curve, b_prim):
    """把一条曲线按"是否在 BZ 内"切成若干段(边界的点归内侧)。"""
    inside = _inside_bz(curve, b_prim)
    if inside.all():
        return [curve]
    if not inside.any():
        return []
    out, cur = [], []
    for pt, ok in zip(curve, inside):
        if ok:
            cur.append(pt)
        elif cur:
            out.append(np.asarray(cur))
            cur = []
    if cur:
        out.append(np.asarray(cur))
    return [seg for seg in out if len(seg) >= 2]


def _contours_nofold(field2d, fx, fy, b_prim, z_frac=0.0):
    """二维场的零等值线 -> 3D 笛卡尔曲线(**不折回** BZ)。

    3×3 平铺(否则边界处的等值线会被截断) -> matplotlib 等值线 -> 顶点按
    ``frac @ b_prim[:2] + z_frac·b_prim[2]`` 映到三维。

    ⚠ **必须带上该层的 z**: 分数坐标 (x, y) 只定切片平面内的位置, 面外那个
      分量(z_frac)才把点放到那个平面上 ⇒ 漏掉它会把所有层的曲线压到同一个
      平面里(看着像一条斜杠 ✗)。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tile = np.ma.masked_invalid(np.tile(np.asarray(field2d, dtype=float), (3, 3)))
    tx = np.concatenate([np.asarray(fx) - 1.0, np.asarray(fx),
                         np.asarray(fx) + 1.0])
    ty = np.concatenate([np.asarray(fy) - 1.0, np.asarray(fy),
                         np.asarray(fy) + 1.0])
    gx, gy = np.meshgrid(tx, ty, indexing="ij")
    fig, ax = plt.subplots()
    cs = ax.contour(gx, gy, tile, levels=[0.0])
    paths = cs.get_paths()
    plt.close(fig)
    b_map = np.asarray(b_prim)[:2]
    z_shift = float(z_frac) * np.asarray(b_prim)[2]
    out = []
    for path in paths:
        verts, codes = path.vertices, path.codes
        if codes is None:
            if len(verts) > 1:
                out.append(np.asarray(verts) @ b_map + z_shift)
            continue
        starts = list(np.nonzero(codes == 1)[0]) + [len(verts)]
        for s0, s1 in zip(starts[:-1], starts[1:]):
            if s1 - s0 > 1:
                out.append(np.asarray(verts[s0:s1]) @ b_map + z_shift)
    return out


def fs_curves_3d(crest, e_grid, e_f, sigma, fx, fy, b_prim, *, mask=0.25,
                  wmin=0.02, b3d=None, fold=False, weight=None, wref=None):
    """逐 kz 层提零等值线 -> 曲线的笛卡尔坐标 (n,3)。

    ``fold=False``(**默认**): 曲线留在它自己的 kz 平面里, 只把**落在第一 BZ
    之外**的部分切掉 ⇒ 画出来是"BZ 里的一叠等值线"(经典画法 ✓)。

    ``fold=True``: 在 3D 里折回第一 BZ(3D Wigner-Seitz)⇒ 得到**折叠后的**
    费米面(副本都搬进 BZ)。⚠ 折回会把跨边界的曲线**撕成碎片**(每个顶点
    独立选像)⇒ 画出来是一堆短段 ✗, 不如上面那种读得懂。
    """
    out = []
    b2d = np.asarray(b_prim)[:2, :2]
    for k3 in range(crest.shape[2]):
        c = crest[:, :, k3]
        # 闸门②(在 slice 上做, 与 2D 管线同口径)
        gate = np.where(np.abs(c - e_f) <= mask, c, np.nan)
        if weight is not None and wref is not None:
            # 闸门③要在**细网格**上再做一次: 插值会把"没有态"的邻域也抹上
            # 值 ⇒ 不重新闸门就会凭空长出费米面(磁性多数自旋就是这样)
            gate = np.where(weight[:, :, k3] >= wmin * wref, gate, np.nan)
        if fold:
            curves = crest_curves(gate - e_f, fx, fy, b2d,
                                 b_prim[0][:2], b_prim[1][:2],
                                 b3d=b3d, b_map=np.asarray(b_prim)[:2])
            out.extend(np.asarray(cu, dtype=float) for cu in curves)
        else:
            # 不折回: 等值线留在自己的平面里(3×3 平铺 -> 取等值线 -> 映到 3D)
            z_frac = float(k3) / crest.shape[2]
            for cart in _contours_nofold(gate - e_f, fx, fy, b_prim, z_frac):
                out.extend(_clip_to_bz(cart, b_prim))
    return out


# ------------------------------------------------------------------ BZ

def bz_wireframe(b_prim):
    """第一 BZ(倒格矢的 WS 胞)的**线框**: (顶点 (n,3), 边 (m,2))。

    半空间: 每个方向上最短的倒格矢 g 给出面 x·g = |g|²/2 ⇒ 胞 = 它们的交。
    顶点由半空间求交给出, 边由顶点的凸包三角化给出。
    """
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    b = np.asarray(b_prim, dtype=float)
    groups = {}
    for i in range(-2, 3):
        for j in range(-2, 3):
            for k in range(-2, 3):
                if i == 0 and j == 0 and k == 0:
                    continue
                g = i * b[0] + j * b[1] + k * b[2]
                ln = float(np.linalg.norm(g))
                if ln < 1e-12:
                    continue
                key = tuple(np.round(g / ln, 6))
                if key not in groups or ln < groups[key][0]:
                    groups[key] = (ln, g)
    A = np.asarray([g for _, g in groups.values()], dtype=float)
    c = -0.5 * np.sum(A * A, axis=1)
    hs = np.column_stack([A, c])
    inter = HalfspaceIntersection(hs, np.zeros(3))
    verts = np.asarray(inter.intersections, dtype=float)
    hull = ConvexHull(verts)
    # 凸包的**三角化**里有对角线(在同一平面内)⇒ 只留真正的棱:
    # 一条边若属于两个三角形而这两个三角形**共面**(二面角 ≈ 180°),
    # 那它只是某个面的对角线 ✗。
    tri = verts[hull.simplices]
    tri_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    edge_faces = {}
    for si, simplex in enumerate(hull.simplices):
        for a_i in range(3):
            e = tuple(sorted((int(simplex[a_i]),
                             int(simplex[(a_i + 1) % 3]))))
            edge_faces.setdefault(e, []).append(si)
    edges = []
    for e, faces in edge_faces.items():
        if len(faces) != 2:
            continue
        n1, n2 = tri_n[faces[0]], tri_n[faces[1]]
        denom = np.linalg.norm(n1) * np.linalg.norm(n2)
        if denom < 1e-12:
            continue
        if abs(float(n1 @ n2) / denom) < 0.999:
            edges.append(e)
    return verts, np.asarray(sorted(edges), dtype=int)


# ------------------------------------------------------------------ 渲染

def _polyline(points):
    """把一串点做成 VTK 的**折线**(cells = [2, i, i+1, ...])"""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    cells = np.hstack([np.full((n - 1, 1), 2, dtype=np.int64),
                       np.arange(n - 1)[:, None],
                       np.arange(1, n)[:, None]]).ravel()
    line = pv.PolyData(pts)
    line.lines = cells
    return line


def _tube(points, radius, nside=10):
    """把一条折线吹成管(VTK 的 tube filter)"""
    if len(points) < 2:
        return None
    return _polyline(points).tube(radius=radius, n_sides=nside, capping=False)


def render_panel(curves, wire_pts, wire_edges, out_png, *, color="#3b6fd4",
                 radius=0.035, size=(760, 700), direction=(0.05, -0.16, 0.99),
                 surface=None):
    """一个面板: BZ 线框(红)+ 费米面曲线(蓝)。VTK 没有中文字形 ⇒ 标题在
    matplotlib 里加。"""
    pv.OFF_SCREEN = True
    pl = Plotter(off_screen=True, window_size=list(size))
    pl.set_background("white")
    edges = pv.PolyData(wire_pts)
    # VTK 的 lines 是 [n, i0, i1, n, i0, i1, ...] 的**交错**布局
    edges.lines = np.hstack(
        [np.full((len(wire_edges), 1), 2, dtype=np.int64),
         wire_edges.astype(np.int64)]).ravel()
    pl.add_mesh(edges, color="crimson", line_width=3.0)
    if surface is not None and surface.n_points:
        pl.add_mesh(surface, color=color, smooth_shading=True, specular=0.25,
                    opacity=0.95)
    tubes = []
    for c in curves:
        t = _tube(c, radius)
        if t is not None:
            tubes.append(t)
    if tubes:
        merged = tubes[0]
        for t in tubes[1:]:
            merged = merged.merge(t)
        pl.add_mesh(merged, color=color, smooth_shading=True, specular=0.2)
    # 相机: 手动给(自动 reset 会把线框的包围盒当成主体)
    rmax = float(np.max(np.abs(wire_pts)))
    half = float(np.linalg.norm(np.max(np.abs(wire_pts), axis=0)))
    va = 30.0
    dist = 1.35 * half / np.tan(np.radians(va) / 2.0)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    # up 必须**垂直于**视线(否则相机的朝向是退化的 ⇒ 画面会歪)⇒ 取与视线
    # 最不平行的那个坐标轴。
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(up @ d)) > 0.9:
        up = np.array([0.0, 1.0, 0.0])
    pl.camera.focal_point = (0.0, 0.0, 0.0)
    pl.camera.position = tuple(d * dist)
    pl.camera.up = tuple(up)
    pl.camera.view_angle = va
    pl.camera.clipping_range = (0.01 * dist, 20.0 * dist)
    pl.screenshot(out_png)
    pl.close()
    return out_png


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prim", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--spins", default="0,1",
                    help="要画的通道: 0/1(自旋)或 total; 逗号分隔")
    ap.add_argument("--titles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--wmin", type=float, default=0.02)
    ap.add_argument("--blur", type=float, default=1.0)
    ap.add_argument("--refine", type=int, default=48,
                    help="每层的脊顶场用协变高斯插值重建到 N×N(0 = 不重建)")
    ap.add_argument("--sigma-cells", type=float, default=1.5)
    ap.add_argument("--radius", type=float, default=0.035)
    ap.add_argument("--no-sym", action="store_true",
                    help="不做点群轨道平均(磁性体系默认做: 保持磁化方向 + "
                         "保持切片平面的子群)")
    ap.add_argument("--blur3d", type=float, default=0.0,
                    help="三维脊顶场的笛卡尔等距模糊宽度(网格格); 画等值面时"
                         "需要(不模糊会碎成麻点)")
    ap.add_argument("--surface", action="store_true",
                    help="画**零等值面**(真正的费米面), 而不是一叠等值线")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--note", default="")
    ap.add_argument("--suptitle", default="")
    args = ap.parse_args()

    prim = read_poscar(args.prim)
    b_prim = np.asarray(reciprocal(prim.lattice))
    wire_pts, wire_edges = bz_wireframe(b_prim)
    import plot_fs as _P
    ops, _ = _P.get_ops(prim)
    with np.load(args.npz, allow_pickle=True) as _d:
        nspin_npz = 1 if "nspin" not in _d.files else int(
            np.asarray(_d["nspin"]).reshape(-1)[0])

    spin_specs = [s.strip() for s in args.spins.split(",") if s.strip()]
    titles = ([t.strip() for t in args.titles.split(",")]
              if args.titles else spin_specs)

    import tempfile
    tmp = tempfile.mkdtemp(prefix="fs3dbz_")
    pngs = []
    for i, spec in enumerate(spin_specs):
        spin = None if spec in ("total", "") else int(spec)
        a, e_grid, e_f, sigma, kf, n1, n2, n3 = load3d(args.npz, spin=spin)
        # 闸门③的参照: 自旋分辨时用**总谱**的最大值(见 crest3d 的说明)
        wref = None
        if spin is not None:
            a_tot, eg_tot, ef_tot, _, _, _, _, _ = load3d(args.npz, spin=None)
            i_ef = int(np.argmin(np.abs(eg_tot - ef_tot)))
            wref = float(np.nanmax(a_tot[:, :, :, i_ef]))
        crest = crest3d(a, e_grid, e_f, sigma,
                        min_weight_frac=args.wmin, blur_cells=args.blur,
                        b2d=np.asarray(b_prim)[:2, :2],
                        b3d=np.asarray(b_prim), wref=wref,
                        blur3d_cells=args.blur3d)
        if not args.no_sym and nspin_npz > 1:
            # 磁性体系: 只用"保持磁化方向且保持切片平面"的操作
            from unfoldfs.geometry import (ops_preserving_magnetization,
                                           ops_preserving_plane)
            from unfoldfs.geometry import SymmetryOps
            ops_all = SymmetryOps(np.asarray(ops), np.zeros((len(ops), 3)))
            mag_ops = ops_preserving_magnetization(
                ops_all, np.asarray(b_prim),
                (0.0, 0.0, 1.0), allow_sign_flip=(spin is None))
            plane_ops = ops_preserving_plane(ops_all, 2, 0.0)
            plane_set = {tuple(int(x) for x in np.asarray(r).ravel())
                         for r in np.asarray(plane_ops.rotations)}
            keep = [i for i, r in enumerate(np.asarray(mag_ops.rotations))
                    if tuple(int(x) for x in np.asarray(r).ravel())
                    in plane_set]
            sub = SymmetryOps(np.asarray(mag_ops.rotations)[keep],
                              np.asarray(mag_ops.translations)[keep])
            crest = symmetrize3d(crest, sub, b_prim)
        a_ef3d = a[:, :, :, int(np.argmin(np.abs(e_grid - e_f)))]
        if args.refine > 0:
            # 切片平面内的 2×2 基: 网格的分数坐标在**原胞基**里 ⇒ 必须用
            # b1、b2 在平面正交基上的分量(不能切 b_prim[:2,:2]: fcc 那个块是
            # **奇异**的 —— 倒格矢的 xy 分量互相平行)
            import plot_fs as _P
            b_plane = _P.slice_frame(np.asarray(b_prim))[3]
            crest, w_ref3d, f_ref = refine_slices(crest, a_ef3d, b_plane,
                                                   args.sigma_cells,
                                                   args.refine)
            fx = f_ref
            fy = f_ref
        else:
            w_ref3d = a_ef3d
        # 等值线要的是**唯一的轴坐标**(逐点重复的 k_frac 会被当成网格 ✗)
        if args.refine <= 0:
            fx = np.unique(np.round(kf[:, 0], 12))
            fy = np.unique(np.round(kf[:, 1], 12))
        curves = fs_curves_3d(crest, e_grid, e_f, sigma, fx, fy,
                              b_prim, mask=args.mask, wmin=args.wmin,
                              b3d=np.asarray(b_prim), weight=w_ref3d,
                              wref=wref)
        surf = fs_surface(crest, b_prim, e_f) if args.surface else None
        png = os.path.join(tmp, "p%d.png" % i)
        render_panel(curves, wire_pts, wire_edges, png, radius=args.radius,
                     surface=surf)
        pngs.append(png)
        print("%s: %d 段曲线" % (spec, len(curves)))

    fig = plt.figure(figsize=(4.8 * len(pngs), 5.2))
    for i, (png, title) in enumerate(zip(pngs, titles)):
        ax = fig.add_subplot(1, len(pngs), i + 1)
        ax.imshow(plt.imread(png))
        ax.set_axis_off()
        ax.set_title("(%s) %s" % (chr(ord("a") + i), title), fontsize=11)
    if args.suptitle:
        fig.suptitle(args.suptitle, fontsize=13, y=0.975)
    if args.note:
        fig.text(0.5, 0.03, args.note, ha="center", fontsize=9, color="0.35")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.06,
                        wspace=0.02)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
