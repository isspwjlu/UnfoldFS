from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
FIXTURE_POSCAR = DATA_DIR / "POSCAR"
FIXTURE_PRIMCELL = DATA_DIR / "PRIMCELL.vasp"
FIXTURE_TRANSMAT = DATA_DIR / "TRANSMAT.in"
FIXTURE_EIGENVAL = DATA_DIR / "EIGENVAL"
FIXTURE_DOSCAR = DATA_DIR / "DOSCAR"


# ---------------------------------------------------------------------------
# 开源版本**不含测试数据**(VASP 的 EIGENVAL/DOSCAR 输出与结构文件, 体量不小)。
# 缺了就把用到它们的测试跳过, 而不是让整个测试集报错。
# 需要本地跑完整测试时, 把 tests/data/ 补回来即可。
# (PROCAR 已随轨道投影路线一起移除: 平面波路线只读 EIGENVAL/DOSCAR/WAVECAR,
#  而 WAVECAR 一律用下面的合成写入器现造, 不依赖外部数据。)
# ---------------------------------------------------------------------------
import pytest  # noqa: E402

_FIXTURE_USERS = {
    "test_band.py": ("PRIMCELL.vasp",),
    "test_cli.py": ("EIGENVAL", "PRIMCELL.vasp"),
    "test_expand.py": ("POSCAR", "PRIMCELL.vasp", "TRANSMAT.in"),
    "test_fsout.py": ("DOSCAR", "EIGENVAL"),
    "test_geometry.py": ("POSCAR", "PRIMCELL.vasp", "TRANSMAT.in",
                          "EIGENVAL", "DOSCAR"),
    "test_unfold.py": ("POSCAR", "PRIMCELL.vasp", "TRANSMAT.in", "EIGENVAL"),
    "test_vaspio.py": ("DOSCAR", "EIGENVAL"),
}


def pytest_collection_modifyitems(config, items):
    missing = {}
    for item in items:
        module = item.nodeid.split("::")[0].split("/")[-1]
        for name in _FIXTURE_USERS.get(module, ()):
            path = DATA_DIR / name
            if not path.exists():
                missing.setdefault(str(path), []).append(item)
    for path, tests in missing.items():
        marker = pytest.mark.skip(reason=f"测试数据未包含在开源版本里: {path}")
        for test in tests:
            test.add_marker(marker)


# ---------------------------------------------------------------------------
# 合成 WAVECAR(tests/test_pwunfold.py 的 `_write_wavecar` 的多 k 推广,
# 供 unfold / cli / band 的测试用)。
#
# 三条**必须遵守**的约定(否则展开会报错):
#   * 写进 k 头记录的 k 是**分数坐标**(超胞晶体坐标), 与 EIGENVAL 逐点一致;
#   * 记录 1 的晶胞是**超胞晶格**(Å, 行向量), 与 POSCAR 一致;
#   * 每条带的系数**按带归一化**且集中到**单个候选等价类**(集中度由
#     ``band_class`` 给出), 否则单 G 主导度 ~1/det(M) < 0.5 会触发 CLI 的
#     主导度硬错。
# ---------------------------------------------------------------------------

def write_wavecar(path, cell, encut, k_fracs, coeffs_per_k,
                  precision="complex64"):
    """按 VASP 6.6 的记录布局写一个合成 WAVECAR(逐 k 的 nplw 可以不同)。

    cell        : (3,3) 超胞晶格(Å, 行向量)
    k_fracs     : (n_k, 3) 分数 k(超胞晶体坐标)
    coeffs_per_k: [(nbands, nplw_ik) 复数组, ...] 每个 k 一份系数
    """
    coeffs_per_k = [np.asarray(c) for c in coeffs_per_k]
    nbands = int(coeffs_per_k[0].shape[0])
    dt = np.complex64 if precision == "complex64" else np.complex128
    itemsize = 8 if precision == "complex64" else 16
    nplw_max = max(int(c.shape[1]) for c in coeffs_per_k)
    recl = max(8 * (4 + 3 * nbands), nplw_max * itemsize)
    k_fracs = np.atleast_2d(np.asarray(k_fracs, dtype=float))
    with open(path, "wb") as fh:
        fh.write(np.array([recl, 1, 45200 if precision == "complex64" else 45210],
                          dtype=np.float64).tobytes())
        fh.write(b"\0" * (recl - 24))
        head = np.zeros(12, dtype=np.float64)
        head[0] = k_fracs.shape[0]       # nkpts
        head[1] = nbands
        head[2] = encut
        head[3:] = np.asarray(cell, dtype=float).ravel()
        fh.write(head.tobytes())
        fh.write(b"\0" * (recl - 96))
        for ik, coeffs in enumerate(coeffs_per_k):
            nplw = int(coeffs.shape[1])
            # k 头记录: nplw, kvec(3, 分数坐标), [E, ?, occ] × nbands
            khead = np.zeros(4 + 3 * nbands, dtype=np.float64)
            khead[0] = nplw
            khead[1:4] = k_fracs[ik]
            for ib in range(nbands):
                khead[4 + 3 * ib] = -5.0 + ib
            fh.write(khead.tobytes())
            fh.write(b"\0" * (recl - khead.nbytes))
            for ib in range(nbands):
                fh.write(np.asarray(coeffs[ib], dtype=dt).tobytes())
                fh.write(b"\0" * (recl - nplw * itemsize))


def synthetic_wavecar_for_supercell(path, cell, encut, k_fracs, m_eff,
                                    band_class, rng, precision="complex64"):
    """造一个与超胞自洽的合成 WAVECAR: 系数按带集中到单个候选等价类上。

    band_class : (nbands,) 或 (n_k, nbands) 整数数组, 值 = 该带权重所在的
                 候选号(0..det(M)-1, 顺序 = ``candidate_g_for_k`` 的候选序);
                 **-1 = 该带的系数摊到所有类上**(单 G 主导度 ~1/det(M), 用于
                 测 "--min-dominance 放宽"路径)。

    返回 coeffs_per_k(与写进文件的系数一致, 供需要时核对)。
    """
    from unfoldfs.pwunfold import class_labels_for_candidates
    from unfoldfs.unfold import candidate_g_for_k
    from unfoldfs.wfc import _plane_waves_on_grid, minimum_fft_grid

    cell = np.asarray(cell, dtype=float)
    m_eff = np.asarray(m_eff, dtype=float)
    m_inv_T = np.linalg.inv(m_eff).T
    k_fracs = np.atleast_2d(np.asarray(k_fracs, dtype=float))
    n_k = int(k_fracs.shape[0])
    bc = np.asarray(band_class, dtype=int)
    if bc.ndim == 1:
        bc = np.tile(bc[None, :], (n_k, 1))
    nbands = int(bc.shape[1])
    coeffs_per_k = []
    for ik in range(n_k):
        k = k_fracs[ik]
        ngrid = minimum_fft_grid(cell, encut)
        gvec, _ke = _plane_waves_on_grid(ngrid, k, cell, encut)
        g_cand = candidate_g_for_k(k, m_eff, m_inv_T)
        labels = class_labels_for_candidates(gvec, m_inv_T, g_cand)
        coeffs = np.zeros((nbands, int(gvec.shape[0])), dtype=complex)
        for ib in range(nbands):
            sel = ((labels == bc[ik, ib]) if bc[ik, ib] >= 0
                   else np.ones(gvec.shape[0], dtype=bool))
            if not sel.any():
                raise AssertionError(
                    f"候选 {bc[ik, ib]} 在截断球内没有平面波 "
                    f"(k={k.tolist()}, nplw={gvec.shape[0]})")
            vals = (rng.normal(size=int(sel.sum()))
                    + 1j * rng.normal(size=int(sel.sum())))
            coeffs[ib, sel] = vals / np.linalg.norm(vals)
        coeffs_per_k.append(coeffs)
    write_wavecar(path, cell, encut, k_fracs, coeffs_per_k, precision)
    return coeffs_per_k
