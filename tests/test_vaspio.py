"""vaspio 模块测试: EIGENVAL / DOSCAR 解析(平面波路线只读这两个文件)。

PROCAR 的解析已随轨道投影路线一起移除 —— 权重的唯一来源是 WAVECAR 的
平面波系数(见 tests/test_pwunfold.py 与 conftest 的合成 WAVECAR 写入器)。
"""
import math

import numpy as np
import pytest

from unfoldfs.vaspio import read_doscar_fermi, read_eigenval
from tests.conftest import FIXTURE_DOSCAR, FIXTURE_EIGENVAL


# ----------------------------------------------------------------- EIGENVAL
def test_read_eigenval_shape():
    b = read_eigenval(str(FIXTURE_EIGENVAL))
    assert b.kpoints.shape == (2, 3)
    assert b.energies.shape == (2, 120)
    assert b.occupations.shape == (2, 120)
    assert np.allclose(b.kpoints[0], [0.0, 0.0, 0.0])
    assert np.allclose(b.kpoints[1], [0.1, 0.0, 0.0])


def test_read_eigenval_skips_blank_line_before_second_kpoint():
    """VASP 在每个 k 点块之间插空行; 不跳过就会把空行当 k 点读崩。"""
    b = read_eigenval(str(FIXTURE_EIGENVAL))
    assert np.allclose(b.kpoints[1], [0.1, 0.0, 0.0])
    # 带号/能量对必须对齐到正确的带(否则第 2 个 k 点的能量会串行)
    assert abs(b.energies[1, 0] - (-16.186923)) < 1e-6
    assert abs(b.energies[1, -1] - 4.246739) < 1e-6


def test_read_eigenval_values_match_raw_file():
    b = read_eigenval(str(FIXTURE_EIGENVAL))
    assert abs(b.energies[0, 0] - (-16.202533)) < 1e-6
    assert abs(b.energies[0, -1] - 4.189011) < 1e-6
    assert b.occupations[0, 0] == 1.0
    assert b.occupations[0, -1] == 0.0
    # 占据数沿带号单调(占据 -> 空), 中间存在分界
    occ = b.occupations[0]
    filled = int((occ > 0.5).sum())
    assert 0 < filled < 120
    assert np.all(occ[:filled] > 0.5) and np.all(occ[filled:] < 0.5)


def test_read_eigenval_efermi_is_nan():
    """EIGENVAL 不含费米能; E_F 由 DOSCAR 提供。"""
    b = read_eigenval(str(FIXTURE_EIGENVAL))
    assert math.isnan(b.efermi)


# ------------------------------------------------------------------- DOSCAR
def test_read_doscar_fermi_is_fourth_field_of_line6():
    ef = read_doscar_fermi(str(FIXTURE_DOSCAR))
    with open(str(FIXTURE_DOSCAR), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert abs(ef - float(lines[5].split()[3])) < 1e-12


def test_read_doscar_fermi_value_and_not_emax_emin():
    ef = read_doscar_fermi(str(FIXTURE_DOSCAR))
    assert abs(ef - (-1.84458790)) < 1e-8
    with open(str(FIXTURE_DOSCAR), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    fields = [float(x) for x in lines[5].split()]
    # 第 6 行 = EMAX EMIN NEDOS EFERMI ...; E_F 不是 EMAX/EMIN/NEDOS
    assert ef != fields[0] and ef != fields[1] and ef != fields[2]


# ------------------------------------------------------- EIGENVAL 错误路径
def _eigenval_with_ispin(tmp_path, ispin):
    """把真实 EIGENVAL 第 1 行的 ISPIN(第 3 个字段)改成指定值。"""
    lines = FIXTURE_EIGENVAL.read_text(encoding="utf-8").splitlines(keepends=True)
    head = lines[0].split()
    assert len(head) == 4 and head[2] == "1", head
    head[2] = str(ispin)
    lines[0] = "   " + "   ".join(head) + "\n"
    path = tmp_path / f"EIGENVAL_ISPIN{ispin}"
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_read_eigenval_ignores_the_ispin_header_field(tmp_path):
    """EIGENVAL 头里的 ISPIN **不可信**, 磁性一律按块结构判定。

    实测: VASP 6.6 的共线计算 (OUTCAR 明确写 ISPIN=2, LNONCOLLINEAR=F)
    的 EIGENVAL 第 1 行是 ``2 2 1 2`` —— 与"头 = NIONS NIONS ISPIN ISYM"
    的传闻不符。因此解析器不看头的第 3 个字段, 而是按每个 k 块的行数与
    每行字段数判定磁性。
    """
    # 把头的第 3 个字段改成 1(真实磁性文件就是这样), 带行保持非自旋的 3 字段
    path = _eigenval_with_ispin(tmp_path, 1)
    band = read_eigenval(str(path))
    assert band.nspin == 1                      # 3 字段 => 非自旋
    # 改成 2 也不改变判定(仍按块结构)
    path2 = _eigenval_with_ispin(tmp_path, 2)
    band2 = read_eigenval(str(path2))
    assert band2.nspin == 1
    assert band2.energies.shape == band.energies.shape


def test_read_eigenval_rejects_band_index_misalignment(tmp_path):
    """带行首字段是带号; 错位(丢行/多行)必须报错而不是静默产出垃圾。"""
    lines = FIXTURE_EIGENVAL.read_text(encoding="utf-8").splitlines(keepends=True)
    toks = lines[8].split()
    assert int(toks[0]) == 1, toks          # 第 1 个 k 点的第 1 条带
    toks[0] = "5"
    lines[8] = "  " + "  ".join(toks) + "\n"
    path = tmp_path / "EIGENVAL_BADBAND"
    path.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="带号"):
        read_eigenval(str(path))


def test_read_eigenval_nkpt_header_mismatch_raises(tmp_path):
    """头部第 2 个字段声明的 NKPT 必须等于文件里实际的 k 点块数。"""
    lines = FIXTURE_EIGENVAL.read_text(encoding="utf-8").splitlines(keepends=True)
    hdr = lines[5].split()
    assert len(hdr) == 3 and hdr[1] == "2", hdr   # NELECT NKPT NBANDS
    hdr[1] = "1"                                   # 实际有 2 个 k 点块
    lines[5] = "    " + "      ".join(hdr) + "\n"
    path = tmp_path / "EIGENVAL_BADNK"
    path.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="NKPT"):
        read_eigenval(str(path))


def test_read_eigenval_truncated_raises(tmp_path):
    """文件被截断(作业被 kill / 磁盘满)时必须报错, 不能补 0。"""
    lines = FIXTURE_EIGENVAL.read_text(encoding="utf-8").splitlines(keepends=True)
    path = tmp_path / "EIGENVAL_TRUNC"
    path.write_text("".join(lines[:150]), encoding="utf-8")   # 截在第 2 个 k 点中间
    with pytest.raises(ValueError, match="提前结束"):
        read_eigenval(str(path))
