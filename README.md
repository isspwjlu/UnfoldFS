# UnfoldFS — Supercell band unfolding → Fermi surfaces in the primitive BZ

**UnfoldFS** unfolds the result of a **supercell VASP calculation** back into the
**primitive first Brillouin zone** and turns it into a Fermi surface carrying the
spectral weight `A(k, E_F)`, written in formats that **VESTA / XCrySDen /
FermiSurfer** read (FermiSurfer chooses its reader by file extension: the
per-band `band.N` files hold `.frmsf` content and must be renamed to
`*.frmsf` before opening).

* Algorithm, conventions and every measured number → [`docs/algorithms.md`](docs/algorithms.md)
* Field-by-field specification of the output files → [`docs/formats.md`](docs/formats.md)

---

## 0. Repository and paper

* Code: **https://github.com/isspwjlu/UnfoldFS**
* Paper: *UnfoldFS: unfolded Fermi surfaces from supercell band calculations*
  (arXiv: to be announced)
* License: MIT (`LICENSE`)

The package unfolds with the **plane-wave construction** of Popescu and
Zunger: the projection is made on the plane-wave coefficients of `WAVECAR`,
and the weights are the *strict* spectral weights — exact, orthogonal and
complete, with no atomic correspondence needed. The weights satisfy a
**completeness identity** (Σ_j w_j = 1 for every state), which makes the
implementation testable without any reference calculation, and the
reconstructed spectrum reproduces the spectral weight of a direct
primitive-cell calculation to 0.5 %. See §2.2 and
[`docs/algorithms.md`](docs/algorithms.md) §17.

> An earlier version of this package also carried a *partial-wave* route
> (the Bloch-character projection of `PROCAR`). It has been removed: the
> partial-wave basis is neither orthogonal nor complete, so its weights are
> not spectral weights, and the route needed a phase convention and a
> replica average that introduce their own artefacts. The plane-wave route
> is the only one this tool ships.

The public version ships without the test data, the computed results and the
manuscript; the tests that depend on them are skipped automatically. Reproducing
the paper's examples means running VASP yourself (scripts in `scripts/cdw/` and
`scripts/figures/`).

## 1. Installation

```bash
pip install -e .
```

That gives you the `unfoldfs` command (the package is called `unfoldfs`; the
project is UnfoldFS). If you prefer not to install the package,
the module entry point is equivalent (`python -m unfoldfs.cli --help`).

| Dependency | Requirement | Notes |
|---|---|---|
| Python | ≥ 3.9 | |
| numpy / scipy | ≥ 1.20 / ≥ 1.6 | periodic KD-tree for grid-point matching |
| spglib | **≥ 2.0** | primitive-cell point group (the code uses the 2.x dict API) |
| matplotlib | **optional** | only needed for the PNG of `unfoldfs band` (`pip install 'unfoldfs[plot]'`) |
| VASP | 6.6.0 (tested) | only used to produce the inputs (`EIGENVAL` / `DOSCAR` / `WAVECAR`) |

## 2. The five subcommands

```bash
unfoldfs gen    --supercell POSCAR --primcell PRIMCELL.vasp --transmat TRANSMAT.in
                [--allow-lattice-mismatch] [--resolution R] [--grid P1 P2 P3]
                [--grid-type {gamma,mp}] [--outdir DIR] [--nbands N]
                [--encut E] [--kpar K]
unfoldfs unfold --dir DIR --wavecar WAVECAR
                [--allow-lattice-mismatch]
                [--ef {auto,vbm,doscar,value}] [--delta D] [--sigma S]
                [--min-dominance X] [--strict-dominance]
                [--symprec S] [--mag-dir DIR] [--no-symmetrize] [--outdir DIR]
                [--magnetic-symmetrization {coset,full}]
unfoldfs fs     --npz A(k,E).npz --prim PRIMCELL.vasp
                [--kz KZ] [--spin {total,up,down}] [--ef EF]
                [--mode {crest,spectral}] [--symprec S]
                [--mag-dir DIR] [--blur B] [--max-shift E] [--min-weight-frac F]
                [--no-symmetrize] [--no-covariance] [--verify OTHER.npz]
                [--magnetic-symmetrization {coset,full}]
                [--velocity] [--rays N] [--out OUT.npz]
unfoldfs band   --supercell … --primcell … --transmat … --kpath KPATH.in --outdir DIR
                [--allow-lattice-mismatch]
                # stage 2: unfoldfs band --dir DIR --outdir DIR2 [--e-min E] [--e-max E]
                #          [--wavecar WAVECAR] [--allow-lattice-mismatch]
                #          [--mirror] [--no-plot] [--no-symmetrize]
                #          [--symprec S] [--mag-dir DIR]
                #          [--magnetic-symmetrization {coset,full}]
unfoldfs info   --dir DIR [--grid-map GRID_MAP]
```

* **`gen`** — builds the folded grid and a `KPOINTS` file (already deduplicated;
  **VASP 6.6.0 crashes on an explicit list that repeats a k-point**), plus
  `grid_map.npz` (needed by `unfold`) and `INCAR.suggested` (with `ISYM = 0` and
  `LWAVE = .TRUE.`).
* **`unfold`** — unfolds and writes the Fermi-surface files. `--ef auto`
  decides E_F in four steps, in this order: ① a band crosses the occupation
  threshold 0.5 (`has_fermi_crossing`) → the DOSCAR E_F (metal); ② the gap
  `CBM − VBM ≤ 0.05 eV` → the DOSCAR E_F (zero-gap / semimetal); ③ the
  DOSCAR E_F lies inside the gap → `VBM + delta` (semiconductor);
  ④ otherwise → the DOSCAR E_F. `--ef vbm` gives `VBM + delta`,
  `--ef doscar` the DOSCAR E_F, and a number is taken as E_F directly
  (`auto` falls back to the DOSCAR E_F with a warning if the occupation
  numbers are unavailable). `--wavecar WAVECAR` points at the
  `WAVECAR` of the calculation (**required** — the weights are the plane-wave
  spectral weights of §2.2, and the INCAR must carry `LWAVE = .TRUE.`).
  `--min-dominance X` lowers the single-G dominance gate, which is needed
  for states that are not eigenstates of the primitive translations (a
  charge-density wave, a vacancy). `--allow-lattice-mismatch` (also accepted
  by `gen` and `band`) accepts a `TRANSMAT.in` that is not consistent with the
  supercell lattice of `POSCAR`: k points only are mapped, the lattice is not
  checked (the vaspkit convention), which is needed when the reference cell
  is a different structure.
* **`fs`** — the *last step*: extract the Fermi surface from the spectral
  function, diagnose it, and check it. See §2.1.
* **`band`** — unfolded bands along a k path, in two stages: read `KPATH.in` and
  write the VASP inputs, then read the VASP output and unfold.
* **`info`** — prints the grid specification, the number of irreducible points,
  which symmetry operations were kept or dropped and why, `det(M)`, and more.

### 2.1 `unfoldfs fs` — the Fermi surface, its diagnostics, and the check

```bash
unfoldfs fs --npz out/A(k,E).npz --prim PRIMCELL.vasp
```

This is the step that turns a spectral function into a Fermi surface, and the
step where most of the silent errors live:

* **the crest, not the isosurface** — `A(k,E)` at E_F is a Gaussian *ridge*;
  its crest (the band that crosses E_F) is the Fermi surface, while the
  isosurface `A(k,E_F) = const` gives the ridge's two **flanks**. `--mode crest`
  (default) tracks the crest through the dominant peak with three gates — a
  genuine local maximum, |E*(k) − E_F| < 0.25 eV, and `A(k,E_F) > 0.02·max A`
  — each of which prevents a specific artefact (a phantom loop where
  `A(k,E_F) = 0`). `--mode spectral` reproduces the customary isosurface, for
  comparison only.
* **band offset** — on the extracted curves, the command reports the offset
  `|E_b − E_F|` of the band nearest `E_F` (median and 90th percentile). It is
  a few meV on the crest and ~0.07 eV on the customary isosurface, which is
  the quantitative statement of the crest-versus-flank difference.
* **covariance diagnostic** — reports the relative dispersion δ(R) of
  `A(k,E_F)` under the twelve primitive point-group operations. δ ≫ 0 means
  the unfolded weights are not symmetric (see §6 and the paper). The command
  also prints, when `--verify` is given, a **floor** for δ(R): the value
  measured on a *direct* primitive-cell calculation, which is finite because
  of the DFT numerics alone. Comparing the two separates "the structure
  breaks the symmetry" (δ ≈ floor) from "the projection introduces the
  artefact" (δ ≫ floor) — only the excess is the unfolding's error.
  On the plane-wave route (ENCUT = 500 eV) the excess is at the level of the
  floor for the 3×1×1 supercell of 1H-NbSe₂ (5.1 × 10⁻⁴ against a floor of
  5.2 × 10⁻⁴). For 1T-TaS₂ it is localized: 2 × 10⁻² for the 3×1×1 supercell,
  from two grid points around a nearly degenerate pair 0.167 eV above E_F
  (floor 1.0 × 10⁻⁵), and 9.6 × 10⁻² for the √3×√3 supercell, where the
  supercell states are shared between two candidate momenta on 0.52% of the
  Fermi surface. The operations that the supercell breaks give δ ~ 10⁻¹ in
  every case; that is a property of the supercell, not of the unfolding.
* **verification protocol** — `--verify DIRECT.npz` compares the unfolded Fermi
  surface with a direct primitive-cell calculation: the fraction of the curve
  that coincides, plus the median/max point-to-segment distance in units of the
  mesh spacing. Unfolding redistributes weight but must not *move* the Fermi
  surface.
* **Fermi velocity** — `--velocity` follows the crest along rays from Γ and
  gives |v_F| at E_F (using the crest field, not the per-band index, which
  jumps between k points in an unfolded supercell).
* **options** — `--kz KZ` selects a kz slice (fractional coordinate; default
  the middle layer). `--ef EF` overrides the E_F stored in the npz (it must lie
  inside the `A(k,E)` energy window; to move E_F further, re-run `unfold` with
  `--ef`). `--spin {total,up,down}` and `--mag-dir DIR` select the total or one
  spin-resolved spectral function of a magnetic calculation (see `A_spin0` /
  `A_spin1` below). `--blur` is the width (in grid cells) of the Gaussian
  smoothing of the crest field; `--max-shift` (gate ②, default 0.25 eV) and
  `--min-weight-frac` (gate ③, default 0.02) set the amplitude gates;
  `--no-symmetrize` turns off the orbit average of the crest field,
  `--no-covariance` skips the δ(R) diagnostic, `--symprec` sets the spglib
  tolerance (default 1e-4; at 1e-5, e.g., 1H-NbSe₂ is reduced to 4 of its
  12 operations). `--magnetic-symmetrization {coset,full}` picks the
  operation set for the total spectrum of a magnetic calculation (default
  `coset`, the subgroup m' = ±m; `full` = the whole point group, kept for
  reproducing the old behaviour, and warned about).

Run any command with `--help` for the full parameter list.

### 2.2 The plane-wave construction

The unfolding assigns a supercell state to a primitive momentum by
projecting it on the plane waves of the supercell, which form an
orthonormal and complete basis; the weight of a candidate momentum
is the square of the state's projection onto the primitive Bloch states:
the strict construction of Popescu and Zunger (PRB **85**, 085201 (2012)).
Three things follow:

* the weights of **all** candidate momenta are available at once, so they
  satisfy the **completeness identity** Σ_j w_j = 1 for every state —
  an implementation test that needs no reference calculation (measured
  deviation < 2 × 10⁻⁷);
* **no atomic correspondence is needed**, which matters when the supercell
  contains a vacancy or an alloy;
* the candidates form a **partition** of the plane-wave basis, so no
  candidate can be missed or counted twice. (The common alternative — take
  the plane waves that belong to the primitive reciprocal lattice and
  translate the whole set by one vector — leaves part of the translated set
  outside the cutoff sphere; on the 3×1×1 supercell of 1T-TaS₂ about
  **26 %** of the candidates are affected that way.)

The route does **not** deliver orbital-resolved weights: the plane-wave
basis carries no atomic character. Obtaining orbital resolution from plane
waves requires a stricter, atom-centred projection (Quan et al., PRB **113**
(2026)), which this tool does not implement.

### One default behaviour of `unfold`

The unfolded spectral weight `A(k,E)` is **not covariant** under the crystal
point group — two symmetry-related k points can differ by O(1). Two causes
contribute: an operation that does not preserve the supercell lattice folds
symmetry-related momenta onto different sets of supercell momenta (this
affects every unfolding method), and the discrete assignment of a supercell
state to a candidate momentum, which is not equivariant where the state is
shared between two candidate momenta (localised on a small fraction of the
mesh: 0.26 % of the mesh for the √3×√3 supercell of 1T-TaS₂; §6 item 8).
The isosurface of a Fermi surface built from it is therefore
distorted with respect to the crystal symmetry. **By default `A(k,E)` is
orbit-averaged over the full primitive-cell point group** (a projection onto
the symmetry-invariant subspace), which makes the stored spectrum invariant
under those operations at machine precision. `--no-symmetrize`
turns this off. The per-band data
(`band.N`, `FS.bxsf`, `band_e`/`band_w` in the npz) is **not** symmetrised:
symmetry-related points simply do not have the same set of bands.

## 3. Typical workflow

```bash
# ① build the grid and KPOINTS
unfoldfs gen --supercell POSCAR --primcell PRIMCELL.vasp \
              --transmat TRANSMAT.in --grid 6 6 1 --outdir run/

# ② run VASP (ISYM = 0 and LWAVE = .TRUE. from INCAR.suggested must be kept)
cp run/INCAR.suggested run/INCAR
cp POTCAR run/POTCAR
cd run && mpirun -np 8 vasp_std

# ③ unfold (--wavecar is required: the weights come from the plane-wave
#    coefficients, so the INCAR must carry LWAVE = .TRUE.)
unfoldfs unfold --dir run/ --wavecar run/WAVECAR --outdir fs/ --ef vbm

# ④ open the Fermi surface
```

`WAVECAR` is large — 11 GB for the 3×1×1 supercell of 1T-TaS₂ on a
96 × 96 mesh (3072 k points) — and VASP does not write it by default. A
calculation made without it cannot be unfolded by this route afterwards.

| Tool | File to open | What you get |
|---|---|---|
| **XCrySDen** | `FS.bxsf` | Fermi surface from the per-band energy grid (**Γ grid only**) |
| **FermiSurfer** | `band.N` | per-band Fermi surfaces (energies relative to E_F). The content is FermiSurfer's `.frmsf` format, but the files are named `band.N`; FermiSurfer dispatches on the extension, so rename/copy them to `*.frmsf` first |
| **VESTA** | `FS.cube` | the `A(k, E_F)` **volumetric field** — ⚠ **not** the Fermi surface: its isosurface is the ridge's two flanks (see §6.4) |
| Python | `A(k,E).npz` | the full spectral function plus metadata, for your own analysis |

⚠ **For a supercell unfolding, prefer `unfoldfs fs`** (see §2.1): the per-band
files above are only a clean Fermi surface for the **primitive cell** — in an
unfolded supercell the band index jumps between k points (the same band
number is a different replica at different k), so per-band contours break into
fragments. `unfoldfs fs` tracks the crest of the ridge instead, with the three
gates that keep phantom loops out.

Unfolded bands follow a separate pipeline:

```bash
unfoldfs band --supercell POSCAR --primcell PRIMCELL.vasp \
              --transmat TRANSMAT.in --kpath KPATH.in --outdir run/
# ... run VASP (same as above) ...
unfoldfs band --dir run/ --outdir bandfs/
```

The files `ENERGY.grd` / `MOMENTUM.grd` / `WEIGHT.grd` / `KLABELS` in `bandfs/`
have **exactly the names and layout of the vaspkit ones**, so an existing MATLAB
plotting script works on them unchanged. For a magnetic calculation
(`nspin = 2`) the command also writes the spin-resolved files `ENERGY_UP.grd`,
`ENERGY_DW.grd`, `WEIGHT_UP.grd`, `WEIGHT_DW.grd` (same `.grd` layout;
`UP` = spin 0, `DW` = spin 1; `MOMENTUM.grd` and `KLABELS` are shared);
`ENERGY.grd` / `WEIGHT.grd` hold the total spectrum. The npz then also
contains `A_spin0` / `A_spin1` (and `nspin = 2`).

## 4. Output files

| File | Consumer | Content |
|---|---|---|
| `FS.cube` | VESTA / XCrySDen / VMD | Gaussian cube: the volume data is `A(k, E_F)`; the header gives E_F and the suggested isosurface level |
| `FS.bxsf` | XCrySDen / FermiSurfer | per-band energy grid (**Γ grid only**) |
| `band.N` | FermiSurfer | FermiSurfer `.frmsf` per-band files (one band each, energies relative to E_F); the file name has no `.frmsf` extension — **rename/copy to `*.frmsf` before opening** (FermiSurfer dispatches on the extension) |
| `A(k,E).npz` | yourself | spectral function volume data, grids, per-band energies/weights, metadata (magnetic runs add `A_spin0`/`A_spin1`, `nspin`) |
| `ENERGY/MOMENTUM/WEIGHT.grd`, `KLABELS` | vaspkit / MATLAB | the four unfolded-band files, same names and layout as vaspkit's |
| `ENERGY_UP/DW.grd`, `WEIGHT_UP/DW.grd` | vaspkit / MATLAB | spin-resolved unfolded-band `.grd` matrices, written only for magnetic calculations (`_UP` = spin 0, `_DW` = spin 1) |

> The numbering of `band.N` is by **ascending energy**: `band.1` is the lowest
> deep band, **not** the first band crossing E_F. The `band_e`/`band_w` arrays
> in the npz contain `+inf` padding slots — always mask them with `valid` when
> doing your own `argmin` or minimum.

## 5. Pitfalls that silently corrupt a Fermi surface

| Symptom | What to do |
|---|---|
| `error: VASP computed N k-points != grid_map records M` | `ISYM ≠ 0` in the INCAR makes VASP reduce the explicit k list to the IBZ ⇒ keep **`ISYM = 0`** |
| `warning: NBANDS may be too small` | check `NELECT` in OUTCAR and override with `gen --nbands N` |
| `error: Error reading KPOINTS file` | `ISMEAR ≤ -4` (tetrahedron method) expects VASP to build the grid itself ⇒ use `ISMEAR = 1` + `SIGMA = 0.2` |
| `error: single-G dominance 0.49 < 0.5` | the grid is too coarse, the supercell BZ is undersampled ⇒ refine the grid |
| `error: the selected E_F lies inside the gap …` | wrong E_F for a semiconductor ⇒ use `--ef vbm` or `--ef <value>` |
| `error: WAVECAR 不存在` | the plane-wave route needs `LWAVE = .TRUE.` in the INCAR and the file kept next to the calculation |
| the plane-wave weights do not sum to 1 | the candidate set is built by equivalence class, so this cannot happen; if the identity fails, the reconstruction of the plane-wave basis is wrong (see `docs/algorithms.md` §17) |

## 6. Known limitations (the short version)

1. **SOC has not been exercised.** The published examples use non-magnetic
   calculations (`ISPIN = 1`, no `LSORBIT`); gap values without SOC are a
   baseline only. Spin-orbit coupling requires the non-collinear layout in
   VASP, which the reader accepts (`LNONCOLLINEAR = .TRUE.`: the EIGENVAL
   header still says `ISPIN = 1`, but every k point carries 2×NBANDS bands,
   so the spin structure is inferred from the file layout rather than from
   the header field), but no SOC calculation is benchmarked.
2. **Magnetism** is implemented for both layouts — *collinear*
   (`ISPIN = 2` — two spin components in the WAVECAR) and *non-collinear*
   (`LNONCOLLINEAR = .TRUE.`, structure as in item 1) — and has been
   exercised on a real ferromagnetic fcc Ni calculation (12×12×12 Gamma
   grid; `docs/algorithms.md` §15.9) in addition to synthetic tests. The two
   files split their spin blocks differently (EIGENVAL per k point, WAVECAR
   globally), so the package maps them explicitly and cross-checks the
   eigenvalues against each other: a mismatch is reported instead of being
   silently mis-assigned. The magnetization is a pseudovector: spin-resolved
   spectra are symmetrised only under the subgroup that preserves it
   (`--mag-dir`), the total spectrum under the coset m' = ±m (operations
   that flip the magnetization swap ↑ and ↓ and leave the spin sum
   invariant; `--magnetic-symmetrization full` restores the old full
   point-group choice and warns). `unfold`/`band` write spin-resolved
   arrays (`A_spin0`/`A_spin1` in the npz; `ENERGY_UP/DW.grd`,
   `WEIGHT_UP/DW.grd`).
   The non-collinear layout (the one SOC uses) has so far been exercised on
   synthetic test data only.
3. The k sampling of a metallic path is still sparse, so a **quantitative
   Fermi-surface shape** needs a denser sampling of the supercell BZ; the
   energies, the connectivity of the bands, the topology (how many pockets) and
   the choice of E_F are reliable.
4. Per-band data is not symmetrised ⇒ per-band weights are not quantitative.
5. **The isosurface of `A(k,E_F)` is NOT the Fermi surface** — it gives the two
   **flanks** of the Gaussian ridge, not its crest. `FS.cube` *is* `A(k,E_F)`
   (as a volume), so isosurfacing it gives the flanks too. Draw the Fermi
   surface from `FS.bxsf` / `band.N` (per-band energies ⇒ E = E_F contour),
   or better use `unfoldfs fs`, which extracts the crest directly (§2.1).
6. The weights in `WEIGHT.grd` are the **strict spectral weights of the
   unfolding** (Σ_g |C(g+k'−K)|² per candidate), not the per-primitive-band
   |c(k)|² of vaspkit 282; the physics differs and the numbers are not
   comparable.
7. **The plane-wave route requires `WAVECAR`**, which VASP writes only when
   `LWAVE = .TRUE.` and which is large (11 GB for the 3×1×1 supercell of
   1T-TaS₂ on a 96 × 96 mesh). A calculation made without it cannot be
   unfolded by this route afterwards. The route also does not deliver
   orbital-resolved weights: obtaining them from plane waves requires a
   stricter, atom-centred projection (Quan et al., PRB **113** (2026)).
8. **A covariance residual remains on the plane-wave route.** Operations
   that do not preserve the supercell lattice break the folding itself
   (this happens in any unfolding method); on the mesh points where a
   supercell state is shared between two candidate momenta (0.26 % of the
   mesh for the √3×√3 supercell of 1T-TaS₂) the discrete assignment of a
   state to a candidate is not equivariant, which leaves a localised
   asymmetry that the point-group orbit averaging then removes from
   `A(k,E)`. See [`docs/algorithms.md`](docs/algorithms.md) §15 and §17.

The complete list and all measured numbers → [`docs/algorithms.md`](docs/algorithms.md) §14.

## 7. Placeholders in the documentation and scripts

The documentation and the server-side scripts refer to three directories
of the machine the calculations were run on. They are written as
environment variables rather than as absolute paths:

| variable | what it points to |
|---|---|
| `$WORKDIR` | the working directory of the calculations |
| `$TOOLSDIR` | where VASP, VASPKIT, XCrySDen and FermiSurfer are installed |
| `$PPDIR` | where the PAW pseudopotentials live |

Export them before running the scripts, e.g.

```bash
export WORKDIR=/path/to/work TOOLSDIR=/path/to/tools PPDIR=/path/to/pp
```

## 8. Repository layout

```
unfoldfs/            the tool itself (the installable UnfoldFS package)
  geometry.py        structure parsing / transform-convention detection / candidate G / common symmetry set
  grid.py            uniform grid / symmetric orbit decomposition / k-point dedup / KPOINTS writer
  vaspio.py          EIGENVAL / DOSCAR parsing
  wfc.py             WAVECAR reader + reconstruction of the plane-wave basis (FFT grid / ordering)
  pwunfold.py        the plane-wave (Popescu–Zunger) unfolding: equivalence classes, weights, completeness identity
  unfold.py          the unfolding driver: per-k candidate G / k matching / dominance gates / candidate recombination
  expand.py          symmetric expansion onto a uniform grid / spectral function A(k,E)
  fs.py              the Fermi surface: crest field, the three gates, covariance diagnostic, verification, velocity
  fsout.py           FS.cube / FS.bxsf / band.N / A(k,E).npz writer
  band.py            KPATH.in parsing / unfolded-band assembly / the four vaspkit files / plotting
  cli.py             gen / unfold / band / fs / info
docs/                algorithms.md (algorithm and measured numbers) / formats.md (file formats)
tests/                unit and integration tests
scripts/figures/      figure scripts (see its own README for the conventions)
scripts/analysis/     data-analysis scripts, no figures (see its own README)
scripts/cdw/          the CDW example (build the supercell / check the structure / compare unfolded results)
                     build_trimer_cdw.py = C3-covariant trimerisation (radial shrink); build_cdw_tas2.py has a non-C3-covariant F3m field, see its docstring
examples/             archive: exploration-stage prototypes and server job scripts (not part of the package)
```

The scripts under `scripts/` and `examples/` are not part of the UnfoldFS
package (they are not installed).
