"""VASP 输出解析: EIGENVAL / DOSCAR。

实测要点 (VASP 6.6.0):

- EIGENVAL 第 1 行 = ``NIONS NIONS ISPIN ISYM`` (ISPIN 是第 3 个字段)。
- EIGENVAL 第 6 行 = ``NELECT NKPT NBANDS``。头字段一律用**位置索引**, 不用
  负索引 —— VASP 若加列, 负索引会静默取错列; 且 NKPT 必须与文件里实际的
  k 点块数一致(见 ``_count_kpoint_rows``)。
- EIGENVAL 第 7 行起是 k 点行 (只有 4 个数: kx ky kz weight), 每个 k 点块之前有
  一个空行 —— 解析必须跳过空行, 否则第 2 个 k 点起会整体错位。
  非自旋的带行是 3 个字段 (带号 能量 占据), 带号必须从 1 起连续递增。
- EIGENVAL 的 k 点行是**分数坐标**(超胞倒空间基); 需要笛卡尔坐标时自行用
  ``unfoldfs.geometry.reciprocal`` 变换(倒空间用 M^-T)。
- DOSCAR 第 6 行 = ``EMAX EMIN NEDOS EFERMI ...``; **E_F 是第 4 个数**
  (不是第 2 个的 EMIN)。

**磁性体系 (2026-12-05 支持)**:

两种磁性的文件布局不同, 而 **EIGENVAL 头里的 ISPIN 字段不足以区分**:

- **共线磁性** (ISPIN=2): 两个自旋分量各自有一套态。
- **非共线磁性** (LNONCOLLINEAR=.TRUE.): EIGENVAL 头里 **ISPIN 仍是 1**,
  但每个 k 点有 **2×NBANDS** 条带(两个自旋分量各 NBANDS 条)。

因此本模块**不看 ISPIN 字段, 而是按文件实际结构推断**: 读第一个 k 点块,
统计它的带行数与每行字段数, 得到 ``layout``:

===========  ==================================  ====================
layout        判据                                带轴顺序
===========  ==================================  ====================
``plain``     每块 NBANDS 行, 每行 3 字段            (k, band)
``split``     每块 2×NBANDS 行, 每行 1 字段         (k, spin, band)
``inline``    每块 NBANDS 行, 每行含两个自旋          (k, band, spin)
===========  ==================================  ====================

``split`` 与 ``inline`` 都给出**总带数**, 并用 ``band_spin`` /
``band_index_in_spin`` 描述每条带的自旋归属, 使 WAVECAR 侧能按
(自旋, 带) 精确对齐 —— EIGENVAL 与 WAVECAR 的自旋分段方式**不同**
(EIGENVAL 在每个 k 块内分段, WAVECAR 是全局按自旋分量排), 直接展平会错位。

⚠ 本模块不再解析 PROCAR —— 平面波路线(唯一路线)只读 EIGENVAL/DOSCAR/
  WAVECAR, 旧的 Bloch-character 投影路线已于 2026-11-29 移除。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

__all__ = ["BandData", "read_eigenval", "read_doscar_fermi",
           "SPIN_LAYOUT_PLAIN", "SPIN_LAYOUT_SPLIT", "SPIN_LAYOUT_PAIRED"]

SPIN_LAYOUT_PLAIN = "plain"    # 非自旋
SPIN_LAYOUT_SPLIT = "split"    # 上下两段(每行 1 个自旋的能量)
SPIN_LAYOUT_PAIRED = "paired"  # 每行含两个自旋的能量(VASP 6.6 实测)


@dataclass(frozen=True)
class BandData:
    """EIGENVAL 的能带数据。

    非磁性: energies (nk, nb), nb = 每个 k 的带数。
    磁性 (共线 ISPIN=2 或非共线 LNONCOLLINEAR): nb = **总带数**(两个自旋分量
    相加), 并给出每条带的自旋归属, 供 WAVECAR 侧对齐。
    """

    kpoints: np.ndarray      # (nk,3) 分数坐标(超胞倒空间基)
    energies: np.ndarray     # (nk, nb) eV
    occupations: np.ndarray  # (nk, nb)
    efermi: float            # EIGENVAL 不含 E_F -> NaN(用 read_doscar_fermi 取)
    nspin: int = 1                       # 自旋分量数 (1 或 2)
    band_spin: Optional[np.ndarray] = None          # (nk, nb) 每条带的自旋分量号
    band_index_in_spin: Optional[np.ndarray] = None  # (nk, nb) 在其自旋内的序号
    layout: str = SPIN_LAYOUT_PLAIN
    has_occupations: bool = True         # 文件里是否带占据数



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


def _is_kpoint_row(fields: list[str]) -> bool:
    """k 点行 = 恰好 4 个浮点字段(带行最多 5 个字段但首字段是整数带号)。"""
    if len(fields) != 4:
        return False
    try:
        [float(x) for x in fields]
    except ValueError:
        return False
    return True


def _scan_first_kblock(lines: list[str]) -> tuple[list[list[str]], int]:
    """读出第一个 k 点块的带行(不含 k 点行本身)与其后第一个 k 点行的行号。

    带行与 k 点行的区分: k 点行恰好 4 个浮点字段; 带行的首字段是整数带号
    (3 字段) 或含多个自旋的数值(4/5 字段, 首字段未必整数)。
    ⇒ 只把"4 个浮点字段且首字段不是整数带号"当作下一个 k 点行。
    """
    idx = _skip_blank(lines, 6)
    if idx >= len(lines):
        raise ValueError("EIGENVAL 数据区为空")
    idx += 1                      # 跳过 k 点行
    start = idx
    band_rows: list[list[str]] = []
    while idx < len(lines):
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        if s.startswith("charge"):
            break
        fields = s.split()
        if _is_kpoint_row(fields) and not _looks_like_band_no(fields):
            break
        band_rows.append(fields)
        idx += 1
    return band_rows, idx


def _looks_like_band_no(fields: list[str]) -> bool:
    """首字段是否是整数带号(1..N)。"""
    if not fields:
        return False
    try:
        v = int(fields[0])
    except ValueError:
        return False
    return 1 <= v <= 100000


def _detect_layout(band_rows: list[list[str]], nbands_hdr: int,
                   ispin: int, path: str) -> Tuple[str, int, int, bool]:
    """按第一个 k 块的实测结构推断自旋布局。

    返回 (layout, **每块的行数**, **总带数**, 是否带占据数)。

    ⚠ 行数与总带数在 INLINE 布局下**不同**: 每行含两个自旋 ⇒ 行数是每自旋
    的带数, 而总带数是它的两倍。
    """
    if not band_rows:
        raise ValueError(f"EIGENVAL 第一个 k 点块里没有带数据行: {path}")
    nf = len(band_rows[0])
    nl = len(band_rows)
    if any(len(r) != nf for r in band_rows):
        raise ValueError(
            f"EIGENVAL 第一个 k 点块内各带行的字段数不一致({nf} vs "
            f"{sorted(set(len(r) for r in band_rows))}) —— 布局不受支持: {path}")
    if nf in (2, 3) and _looks_like_band_no(band_rows[0]):
        # 带号 能量 [占据] —— 非自旋
        if nl != nbands_hdr:
            raise ValueError(
                f"EIGENVAL 第一个 k 块有 {nl} 条带, 头部声明 NBANDS={nbands_hdr}: {path}")
        return SPIN_LAYOUT_PLAIN, nl, nl, nf == 3
    if nf == 1:
        # 每行一个能量 —— 上下两段(部分 VASP 版本的磁性写法)
        if nl % 2 != 0:
            raise ValueError(
                f"EIGENVAL 第一个 k 块有 {nl} 行(每行 1 个能量), 不是偶数 —— "
                f"无法分成两个自旋分量: {path}")
        return SPIN_LAYOUT_SPLIT, nl, nl, False
    if nf == 5 and _looks_like_band_no(band_rows[0]):
        # **实测 VASP 6.6 的磁性格式**: 每行 = (带号, E↑, E↓, occ↑, occ↓)
        # —— 第 4/5 列是**占据数**(VASP 标准列; 含展宽残差, 如 1.000088 /
        # -0.000709)。两个自旋分量的能量在同一行, 带轴总长度 = 2×行数:
        # 前半是 E↑ 列(自旋 0), 后半是 E↓ 列(自旋 1)。
        return SPIN_LAYOUT_PAIRED, nl, 2 * nl, True
    # 4 字段: 不存在自洽的磁性布局(带号 + E↑ + E↓ 是 3 字段, 与 PLAIN 冲突;
    # 且没有任何真实/合成样本) ⇒ 不猜, 明确报错。
    raise ValueError(
        f"EIGENVAL 带行的字段数 {nf} 不受支持(支持 1/2/3/5) —— "
        f"布局无法判定: {path}")


def read_eigenval(path: str) -> BandData:
    """读 EIGENVAL -> 带数、能量(eV)、占据数与 k 点(分数坐标)。

    支持非自旋 (ISPIN=1)、共线磁性 (ISPIN=2) 与非共线磁性
    (LNONCOLLINEAR, 头里 ISPIN 仍为 1 但每 k 有 2×NBANDS 条带)。
    磁性体系下 energies/occupations 的带轴是**总带数**, 并给出每条带的
    自旋归属(``band_spin`` / ``band_index_in_spin``)。
    """
    lines = _read_lines(path)
    if len(lines) < 7:
        raise ValueError(f"EIGENVAL 行数不足, 无法解析: {path}")
    ispin = _eigenval_ispin(lines, path)
    _nelect, nkpts, nbands_hdr = _eigenval_header(lines[5], path)
    band_rows, _end = _scan_first_kblock(lines)
    layout, n_rows, n_total, has_occ = _detect_layout(band_rows, nbands_hdr,
                                                     ispin, path)
    n_kpt_rows = _count_kpoint_rows(lines)
    if n_kpt_rows != nkpts:
        raise ValueError(
            f"EIGENVAL 头部声明 NKPT={nkpts}, 但文件里实际有 {n_kpt_rows} 个 "
            f"k 点块(头部布局与文件不符): {path}")
    kpoints = np.zeros((nkpts, 3))
    energies = np.zeros((nkpts, n_total))
    occupations = np.zeros((nkpts, n_total))
    band_spin = np.zeros((nkpts, n_total), dtype=int)
    band_in_spin = np.zeros((nkpts, n_total), dtype=int)
    idx = 6
    for ik in range(nkpts):
        idx = _skip_blank(lines, idx)
        if idx >= len(lines):
            raise ValueError(f"EIGENVAL 在第 {ik + 1} 个 k 点处提前结束: {path}")
        kpoints[ik] = _eigenval_kpoint(lines[idx], path)
        idx += 1
        rows = _collect_band_rows(lines, idx, n_rows, path)
        idx += n_rows
        _fill_rows(rows, layout, n_total, ik, energies, occupations,
                   band_spin, band_in_spin, has_occ, path)
    nspin = 2 if layout != SPIN_LAYOUT_PLAIN else 1
    # ⚠ **不用 EIGENVAL 头里的 ISPIN 判断磁性**: 实测 VASP 6.6 的共线计算
    # (OUTCAR 明确写 ISPIN=2, LNONCOLLINEAR=F)的 EIGENVAL 第 1 行是
    # ``2 2 1 2`` —— 与"头 = NIONS NIONS ISPIN ISYM"的传闻**不符**。
    # ⇒ 磁性一律按**块结构**(行数 + 字段数)判定, 头字段只作参考。
    return BandData(kpoints, energies, occupations, float("nan"),
                     nspin=nspin, band_spin=band_spin,
                     band_index_in_spin=band_in_spin, layout=layout,
                     has_occupations=has_occ)


def _collect_band_rows(lines: list[str], idx: int, n_rows: int,
                       path: str) -> list[list[str]]:
    """从 idx 起读 n_rows 行带数据(跳过空行)。"""
    out: list[list[str]] = []
    while len(out) < n_rows:
        if idx >= len(lines):
            raise ValueError(f"EIGENVAL 带数据提前结束: {path}")
        s = lines[idx].strip()
        idx += 1
        if not s or s.startswith("charge"):
            raise ValueError(f"EIGENVAL 带数据提前结束: {path}")
        out.append(s.split())
    return out


def _fill_rows(rows, layout, n_total, ik, energies, occupations,
               band_spin, band_in_spin, has_occ, path) -> None:
    """把一个 k 块的带行按布局填进 energies/occupations 与自旋归属表。"""
    def _num(tok: str, what: str) -> float:
        try:
            return float(tok)
        except ValueError as exc:
            raise ValueError(
                f"EIGENVAL 带数据行的{what}无法解析: {tok!r} ({path})") from exc

    if layout == SPIN_LAYOUT_PLAIN:
        for ib, r in enumerate(rows):
            if len(r) < 2:
                raise ValueError(f"EIGENVAL 带行字段不足: {r} ({path})")
            # 带号必须从 1 起连续递增(错位会静默取错带)
            if _looks_like_band_no(r):
                band_no = int(r[0])
                if band_no != ib + 1:
                    raise ValueError(
                        f"EIGENVAL 带号错位: k={ik + 1} 处读到带 {band_no}, "
                        f"应为 {ib + 1}: {path}")
            energies[ik, ib] = _num(r[1], "能量")
            if has_occ and len(r) >= 3:
                occupations[ik, ib] = _num(r[2], "占据数")
            band_spin[ik, ib] = 0
            band_in_spin[ik, ib] = ib
        return
    if layout == SPIN_LAYOUT_SPLIT:
        # 前一半是自旋 0, 后一半是自旋 1(每个 k 块内分段)
        half = n_total // 2
        for ib, r in enumerate(rows):
            spin = 0 if ib < half else 1
            b = ib if ib < half else ib - half
            energies[ik, ib] = _num(r[0], "能量")
            if has_occ and len(r) >= 2:
                occupations[ik, ib] = _num(r[1], "占据数")
            band_spin[ik, ib] = spin
            band_in_spin[ik, ib] = b
        return
    # PAIRED: 每行 = (带号, E↑, E↓, occ↑, occ↓) —— 两个自旋的能量在同一行。
    # 带轴**分两段**: 前 nl 条是自旋 0(E↑ 列), 后 nl 条是自旋 1(E↓ 列)。
    # 第 4/5 列是**占据数**(occ↑/occ↓); 首字段一律是带号(检测条件
    # _looks_like_band_no 已保证) ⇒ base=1。
    half = n_total // 2
    for ib, r in enumerate(rows):
        if len(r) < 3:
            raise ValueError(f"EIGENVAL 带行字段不足: {r} ({path})")
        if _looks_like_band_no(r):
            band_no = int(r[0])
            if band_no != ib + 1:
                raise ValueError(
                    f"EIGENVAL 带号错位: k={ik + 1} 处读到带 {band_no}, "
                    f"应为 {ib + 1}: {path}")
        e0 = _num(r[1], "能量")
        e1 = _num(r[2], "能量")
        energies[ik, ib] = e0
        energies[ik, half + ib] = e1
        if has_occ and len(r) >= 5:
            occupations[ik, ib] = _num(r[3], "占据数")
            occupations[ik, half + ib] = _num(r[4], "占据数")
        band_spin[ik, ib] = 0
        band_in_spin[ik, ib] = ib
        band_spin[ik, half + ib] = 1
        band_in_spin[ik, half + ib] = ib


def read_doscar_fermi(path: str) -> float:
    """DOSCAR 第 6 行: EMAX EMIN NEDOS EFERMI ... -> E_F (第 4 个数, eV)。"""
    lines = _read_lines(path)
    if len(lines) < 6:
        raise ValueError(f"DOSCAR 行数不足, 无法解析 E_F: {path}")
    fields = lines[5].split()
    if len(fields) < 4:
        raise ValueError(f"DOSCAR 第 6 行无法解析 E_F: {lines[5].strip()!r}")
    return float(fields[3])
