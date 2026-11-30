"""VASP 输出解析: EIGENVAL / DOSCAR。

实测要点 (VASP 6.6.0):

- EIGENVAL 第 1 行 = ``NIONS NIONS ISPIN ISYM`` (ISPIN 是第 3 个字段)。
  **仅支持 ISPIN=1**: 自旋极化 (ISPIN=2) 的带行是 5 个字段
  (E↑ occ↑ E↓ occ↓), 按 3 字段解析会把自旋下半**静默丢掉**而数组看起来完整
  -> 显式报错。
- EIGENVAL 第 6 行 = ``NELECT NKPT NBANDS``。头字段一律用**位置索引**, 不用
  负索引 —— VASP 若加列, 负索引会静默取错列; 且 NKPT 必须与文件里实际的
  k 点块数一致(见 ``_count_kpoint_rows``)。
- EIGENVAL 第 7 行起是 k 点行 (只有 4 个数: kx ky kz weight), 每个 k 点块之前有
  一个空行 —— 解析必须跳过空行, 否则第 2 个 k 点起会整体错位。
  带行是 3 个字段 (带号 能量 占据), 带号必须从 1 起连续递增。
- EIGENVAL 的 k 点行是**分数坐标**(超胞倒空间基); 需要笛卡尔坐标时自行用
  ``unfoldfs.geometry.reciprocal`` 变换(倒空间用 M^-T)。
- DOSCAR 第 6 行 = ``EMAX EMIN NEDOS EFERMI ...``; **E_F 是第 4 个数**
  (不是第 2 个的 EMIN)。

⚠ 本模块不再解析 PROCAR —— 平面波路线(唯一路线)只读 EIGENVAL/DOSCAR/
  WAVECAR, 旧的 Bloch-character 投影路线已于 2026-11-29 移除。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BandData", "read_eigenval", "read_doscar_fermi"]


@dataclass(frozen=True)
class BandData:
    """EIGENVAL 的能带数据 (仅 ISPIN=1)。"""

    kpoints: np.ndarray      # (nk,3) 分数坐标(超胞倒空间基)
    energies: np.ndarray     # (nk, nb) eV
    occupations: np.ndarray  # (nk, nb)
    efermi: float            # EIGENVAL 不含 E_F -> NaN(用 read_doscar_fermi 取)


def _read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()


def _skip_blank(lines: list[str], idx: int) -> int:
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    return idx


def _eigenval_kpoint(line: str, path: str) -> list[float]:
    """k 点行: 3 个分数坐标(+ 可选权重)。"""
    try:
        return [float(x) for x in line.split()[:3]]
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"EIGENVAL k 点行无法解析: {line.strip()!r} ({path})") from exc


def _eigenval_ispin(lines: list[str], path: str) -> int:
    """EIGENVAL 第 1 行 = NIONS NIONS ISPIN ISYM -> ISPIN(第 3 个字段)。"""
    fields = lines[0].split()
    if len(fields) < 3:
        raise ValueError(
            f"EIGENVAL 第 1 行无法解析 ISPIN: {lines[0].strip()!r} ({path})")
    try:
        return int(fields[2])
    except ValueError as exc:
        raise ValueError(
            f"EIGENVAL 第 1 行无法解析 ISPIN: {lines[0].strip()!r} ({path})") from exc


def _eigenval_header(line: str, path: str) -> tuple[int, int, int]:
    """EIGENVAL 第 6 行 = NELECT NKPT NBANDS (3 个整数, 位置索引)。

    用位置索引而不是负索引: VASP 若在头部加列, ``hdr[-2]/hdr[-1]`` 会**静默**
    取错列, 而位置索引会立刻炸掉。
    """
    fields = line.split()
    if len(fields) < 3:
        raise ValueError(f"EIGENVAL 第 6 行无法解析: {line.strip()!r} ({path})")
    try:
        nelect = int(fields[0])   # NELECT: 电子数(仅作记录, 不参与解析)
        nkpt = int(fields[1])      # NKPT: 文件里实际的 k 点块数
        nbands = int(fields[2])    # NBANDS: 带数
    except ValueError as exc:
        raise ValueError(
            f"EIGENVAL 第 6 行无法解析: {line.strip()!r} ({path})") from exc
    return nelect, nkpt, nbands


def _count_kpoint_rows(lines: list[str]) -> int:
    """数出 EIGENVAL 里实际的 k 点块数(用于校验头部声明的 NKPT)。

    k 点行的结构特征: 恰好 4 个浮点字段 (kx ky kz weight); 带行是 3 个
    (带号 能量 占据), 头部行不是 4 个浮点。只从第 7 行(数据区)起数 —— 第 1 行的
    ``NIONS NIONS ISPIN ISYM`` 恰好也是 4 个整数。charge 段之后没有 k 点块。
    """
    n = 0
    for line in lines[6:]:
        s = line.strip()
        if s.startswith("charge"):
            break
        fields = s.split()
        if len(fields) != 4:
            continue
        try:
            [float(x) for x in fields]
        except ValueError:
            continue
        n += 1
    return n


def read_eigenval(path: str) -> BandData:
    """读 EIGENVAL -> 带数、能量(eV)、占据数与 k 点(分数坐标)。

    仅支持 ISPIN=1(自旋非极化); ISPIN=2 的文件显式报错。
    """
    lines = _read_lines(path)
    if len(lines) < 7:
        raise ValueError(f"EIGENVAL 行数不足, 无法解析: {path}")
    ispin = _eigenval_ispin(lines, path)
    if ispin != 1:
        raise ValueError(
            f"EIGENVAL 的 ISPIN={ispin}(自旋极化) —— 本工具的展开按自旋非极化设计, "
            f"仅支持 ISPIN=1; 自旋极化文件的带行是 5 个字段(E↑ occ↑ E↓ occ↓), "
            f"会被静默丢掉自旋下半: {path}")
    _nelect, nkpts, nbands = _eigenval_header(lines[5], path)
    n_kpt_rows = _count_kpoint_rows(lines)
    if n_kpt_rows != nkpts:
        raise ValueError(
            f"EIGENVAL 头部声明 NKPT={nkpts}, 但文件里实际有 {n_kpt_rows} 个 "
            f"k 点块(头部布局与文件不符): {path}")
    kpoints = np.zeros((nkpts, 3))
    energies = np.zeros((nkpts, nbands))
    occupations = np.zeros((nkpts, nbands))
    idx = 6
    for ik in range(nkpts):
        idx = _skip_blank(lines, idx)
        if idx >= len(lines):
            raise ValueError(f"EIGENVAL 在第 {ik + 1} 个 k 点处提前结束: {path}")
        kpoints[ik] = _eigenval_kpoint(lines[idx], path)
        idx += 1
        for ib in range(nbands):
            if idx >= len(lines):
                raise ValueError(
                    f"EIGENVAL 在 k={ik + 1} 的第 {ib + 1} 条带处提前结束: {path}")
            v = lines[idx].split()
            try:
                band_no = int(v[0])
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"EIGENVAL 带数据行无法解析: {lines[idx].strip()!r} "
                    f"({path})") from exc
            if band_no != ib + 1:
                raise ValueError(
                    f"EIGENVAL 带号错位: k={ik + 1} 处读到带 {band_no}, "
                    f"应为 {ib + 1}: {path}")
            try:
                energies[ik, ib] = float(v[1])
                occupations[ik, ib] = float(v[2])
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"EIGENVAL 带数据行无法解析: {lines[idx].strip()!r} "
                    f"({path})") from exc
            idx += 1
    return BandData(kpoints, energies, occupations, float("nan"))


def read_doscar_fermi(path: str) -> float:
    """DOSCAR 第 6 行: EMAX EMIN NEDOS EFERMI ... -> E_F (第 4 个数, eV)。"""
    lines = _read_lines(path)
    if len(lines) < 6:
        raise ValueError(f"DOSCAR 行数不足, 无法解析 E_F: {path}")
    fields = lines[5].split()
    if len(fields) < 4:
        raise ValueError(f"DOSCAR 第 6 行无法解析 E_F: {lines[5].strip()!r}")
    return float(fields[3])
