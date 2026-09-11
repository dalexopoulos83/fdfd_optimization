# Physics: FDFD Mode Solver & Figures of Merit

This document describes the electromagnetic physics implemented in `fdfd_2D_solver.py` and
`fdfd_benchmark_simulation.py`, and how the raw solver outputs are turned into the physical
quantities used as optimization objectives.

## 1. Device Geometry

The default (and only currently implemented) structure type, `"rectangular"`, is a **hybrid
plasmonic waveguide**: a high-index dielectric ridge separated from a metal cap by a thin
low-index spacer. This geometry is chosen because the field discontinuity at a high-index /
low-index interface concentrates energy in the low-index gap, giving strong nonlinear
confinement without putting most of the mode directly against the lossy metal.

Cross-section (bottom to top), built in `simulation.get_solver_instance`:

| Region | Material | Refractive index | Optimized? |
| :--- | :--- | :--- | :--- |
| Cladding (background) | Air | $n_{air} = 1.0$ | fixed |
| Substrate ($y<0$) | SiO$_2$ | $n_{SiO_2} = 1.444$ | fixed |
| Core ($0 \le y < h_{si}$, $\lvert x\rvert \le w_{wg}/2$) | Silicon | $n_{Si} = 3.47$ | fixed index, `h_si`/`w_wg` optimized |
| Spacer ($h_{si} \le y < h_{si}+h_{spacer}$) | DDMEBT | $n_{DDMEBT} = 1.8$ | `h_spacer` optimized |
| Cap ($h_{si}+h_{spacer} \le y < h_{si}+h_{spacer}+h_{metal}$) | Metal | $n_3 = n_{3,real} + i\, n_{3,imag}$ | material choice + `h_metal` optimized |

The metal is selectable via the `material_selector` parameter (floored and clipped into
`simulation.materials_list`): Silver, Gold, Copper, or Aluminum, each with its own complex
refractive index at the operating wavelength. All refractive indices in the model are treated
as **non-dispersive** (constant vs. wavelength) — the solver does not model material dispersion;
only geometric/waveguide dispersion is captured (see §11, GVD).

The spacer material was changed from SiO$_2$ to **DDMEBT**, an organic electro-optic polymer
with a much larger Kerr coefficient ($n_{2,DDMEBT}=1.7\times10^{-17}\ m^2/W$, isotropic
$\rho_{DDMEBT}=1$ — vs. SiO$_2$'s negligible nonlinearity), so that the low-index gap is not just
where the field is enhanced but also where the dominant nonlinear interaction happens (see §9).
The substrate below $y<0$ is unchanged, still SiO$_2$. Both are set in
`simulation.n_ddmebt`/`n2_ddmebt`/`rho_ddmebt` in `fdfd_benchmark_config.json`.

Materials are painted in list order and later shapes overwrite earlier ones at overlapping
points (`calc_dist_e` in `fdfd_2D_solver.py`) — i.e. a simple painter's-algorithm z-order, not a
CSG/boolean geometry engine.

**Domain size:** for the rectangular structure type, $L_x, L_y$ are read from
`simulation.Lx`/`Ly` in `fdfd_benchmark_config.json` (falling back to $2.0\ \mu m$ if unset). The
shipped config uses $L_x=L_y=1.5\ \mu m$.

## 2. FDFD Formulation

The solver is a **full-vectorial, magnetic-field eigenmode solver** on a Yee-style staggered
grid, following the generalized-eigenvalue formulation for (possibly anisotropic) permittivity
used e.g. by Fallahkhair, Li & Murphy (*"Vector Finite Difference Modesolver for Anisotropic
Dielectric Waveguides"*, 2008).

* The grid stores $E_x, E_y, E_z, H_x, H_y, H_z$ on staggered half-cell offsets, implemented
  compactly by doubling the index range (`ie, je, im, jm` run `0..2N`) so every field's natural
  location is representable on one integer lattice (`x(i) = xmin + i*Dx/2`, etc — see
  `xEx/yEx`, `xHy/yHy`, ... in `yee_grid`).
* Discrete curl operators `Ux, Uy, Vx, Vy` (first-difference sparse matrices, built with
  `s_diags`) implement $\partial_x, \partial_y$ on the staggered grid.
* The tangential-field unknowns are stacked as $v = [H_x;\, H_y]$. The solver assembles a
  generalized eigenproblem

$$ Q\,v = \beta^2\, B_q\, v $$

  where $Q$ and $B_q$ (`calc_sQB`) are block matrices built from the curl operators and the
  material response tensor $F=\varepsilon^{-1}$ (components `fxx, fyy, fxy, fyx, fzz`, §3). The
  eigenvalue $\beta^2 = (\omega/c_0)^2\, n_{eff}^2$ directly gives the modal effective index.
* **Eigensolve:** `scipy.sparse.linalg.eigs(Q, nmodes, M=Bq, sigma=beta0**2)` — a shift-invert
  Arnoldi solve targeting the eigenvalue closest to $\beta_0 = (\omega/c_0)\, n_{target}$.
  Targeting near an expected effective index (rather than solving for the algebraically largest
  eigenvalues) avoids picking up unwanted substrate/radiation modes and resolves mode-order
  ambiguity. `n_target` is itself one of the optimizable parameters (bounds `[1.50, 3.00]`).
* **Field reconstruction** (`calc_fields`): given the $H_x, H_y$ eigenvector, $H_z$ is recovered
  from the discrete Ampère's-law relation, and $E_x, E_y, E_z$ from the discrete Faraday's-law
  relation combined with the $F$ tensor (the constitutive relation, applied directly in terms of
  $\varepsilon^{-1}$ rather than inverting $\varepsilon$ at solve time).

## 3. Subpixel (Interface) Tensor Averaging

Because the material boundaries (waveguide edges, layer interfaces) generally do not align with
grid lines, a naive "staircased" permittivity assignment introduces first-order discretization
error at every interface. The solver instead uses the **anisotropic effective-medium tensor**
of Kottke, Farjadpour & Johnson (2008) — the same subpixel-smoothing technique used in
MEEP/MPB — configurable via `averaging` (`SIM_CFG['averaging']`, default `'tensor'`):

$$ F = \varepsilon^{-1}_{\text{eff}} = \langle\varepsilon\rangle^{-1}\left(I - \hat n\hat n^{T}\right) + \langle\varepsilon^{-1}\rangle\, \hat n\hat n^{T} $$

implemented per-component as (`calc_tensor`):

$$ f_{yy} = \frac{1}{\bar\varepsilon} + n_y^2\left(\overline{\varepsilon^{-1}} - \frac{1}{\bar\varepsilon}\right), \qquad f_{yx} = n_x n_y\left(\overline{\varepsilon^{-1}} - \frac{1}{\bar\varepsilon}\right) $$

(and symmetric expressions for $f_{xx}, f_{xy}$), where $\bar\varepsilon$ is the local arithmetic
mean and $\overline{\varepsilon^{-1}}$ the harmonic mean of $\varepsilon$ over a small
sub-sampled patch around the field point, and $\hat n = (n_x, n_y)$ is the local unit normal to
the material interface.

* **Averaging window:** at each boundary grid cell, `calc_eavg`/`voxel_xy` samples a
  `voxel_xsize`$\times$`voxel_ysize`$= 100\times100$ point sub-grid spanning that cell to compute
  $\bar\varepsilon$ and $\overline{\varepsilon^{-1}}$. Only the **real part** of $\varepsilon$ is
  subpixel-averaged this way; the imaginary part (loss) is sampled once at the cell center — it
  is not sub-averaged across the interface.
* **Interface normal estimation:** at each boundary cell, `calc_orth_vectors` numerically
  integrates $\varepsilon(x,y)\cdot(x-x_0,\, y-y_0)$ around a probe circle of radius
  $r_0=\min(D_x,D_y)/2$ centered at the boundary point, sampled at 50 angles
  (`DPHI_ORTH_VECTORS`$=\pi/25$). This is a generic (shape-agnostic) numerical analogue of
  MEEP's closed-form geometric normal calculation, and is what lets this solver support
  arbitrary layered-rectangle geometries without per-shape analytic normal formulas.
* **Other `averaging` modes** (mainly for comparison/ablation): `'none'` — no averaging, plain
  staircased $1/\varepsilon$, zero tensor cross-terms; `'inverse'` — pure harmonic mean
  ($\overline{\varepsilon^{-1}}$) with no cross-terms; `'straight'` — pure arithmetic mean
  ($1/\bar\varepsilon$) with no cross-terms.

## 4. Boundary Conditions / PML

`yee_grid` terminates the simulation domain with a **perfectly matched layer (PML)**, implemented
as an anisotropic complex coordinate stretch (`calc_pml_tensor`, `_pml_stretch`, `calc_sG` in
`fdfd_2D_solver.py`). Each axis gets its own complex stretch factor

$$ S(u) = 1 - j\,\frac{-(m+1)\ln(R_0)}{2\,\delta_{PML}\,k_0}\,u^{m}, \qquad u = \text{normalized depth into the PML} \in [0,1] $$

graded over a layer of physical thickness $\delta_{PML}$ (`dPML` grid cells $\times\,D_x$) at
every domain edge, with polynomial order $m$ (`order`) and target reflection coefficient $R_0$.

**Only $f_{zz}$ and the permeability terms $iG_{xx}/iG_{yy}$ are stretched — $f_{xx}/f_{yy}$ are
left untouched.** This looks wrong at first glance next to the textbook continuum result (a
diagonal stretch $\Lambda=\mathrm{diag}(S_x,S_y,1)$ naively scales *every* diagonal tensor
component by $S_iS_j/\det\Lambda$), and an earlier version of this code did exactly that —
applying the continuum rule to all of $f_{xx},f_{yy},f_{zz}$. It was wrong: verified empirically
against a known-good, PML-free reference (a plain Si strip waveguide with an analytically
sensible fundamental mode), stretching $f_{xx}/f_{yy}$ by *any* sign/reciprocal variant corrupted
the eigensolver into returning a dense cluster of spurious near-degenerate modes with ~0 real
confinement, instead of the true guided mode — reproducible with as many as 30 requested
eigenvalues near the target. Leaving $f_{xx}/f_{yy}$ untouched and stretching only $f_{zz}$
(direct, i.e. multiplied) and $iG_{xx}/iG_{yy}$ (reciprocal, i.e. divided) reproduces the
PML-free reference to 5 decimal places in $n_{eff}$, and produces genuine, $R_0$-scaling
absorption once a mode's evanescent tail is pushed into the PML region.

The likely reason: $f_{zz}$ is *sandwiched* between derivative operators in `calc_sQB`
(`Uy*Fzz*Vy`, `Ux*Fzz*Vx`), forming a proper div-grad operator, so it transforms as a true tensor
component under the stretch. $f_{xx}/f_{yy}$ instead multiply an already-differentiated quantity
directly (`Fyy*Vx*Ux`, not `Vx*Fyy*Ux`) — a structurally different discretization that doesn't
carry the same continuum tensor-transform meaning, so stretching them on top double-counts/
misapplies the PML. See `CODE_ARCHITECTURE.md` §7 for the full debugging trail (including the
earlier, incorrect reciprocal-based fix this superseded).

Both `dPML`/`order`/`R0`/`sigma_max` are read from `simulation.dPML`/`order`/`R0`/`sigma_max` in
`fdfd_benchmark_config.json` (shipped default: `dPML=5` cells, `order=2`, `R0=1e-17` — i.e. PML is
**on by default**). Setting `dPML=0` disables it exactly (reduces to the plain open-boundary
truncation this solver used before).

**Eigensolver determinism.** `yee_grid.solve` now passes a fixed-seed `v0` and a widened `ncv`
(Krylov subspace size, `max(4*nmodes+1, 40)`) to `scipy.sparse.linalg.eigs`. Previously, with no
`v0` and the library default `ncv` (only `max(2*nmodes+1, 20)`), repeated solves of the *identical*
matrix could converge to different eigenpairs from run to run — confirmed directly: six repeated
solves of one fixed geometry returned three different eigenvalue pairs before this fix, all
identical after it. This matters beyond reproducibility: it means a design's cost as seen by an
optimizer mid-search and its cost as recomputed later (e.g. for the final report/field plots) can
no longer silently diverge for the same geometry.

## 5. Mode Selection & Validity

`yee_grid.solve` returns `nmodes` eigenpairs near the target index; `calculate_power_confinement`
(`fdfd_benchmark_simulation.py`) then scores each one and keeps the best.

* **Confinement** $\text{conf} = \dfrac{\iint_{\text{core}\,\cup\,\text{spacer}} |E|^2\, dx\, dy}{\iint_{\text{all}} |E|^2\, dx\, dy}$
  — fraction of total mode power inside the **waveguide as a whole**: the photonic Si core and
  the plasmonic spacer/gap **combined**, not the spacer alone. Gating on the spacer alone
  (an earlier version of this check) forces the optimizer to drain energy out of the low-loss Si
  core purely to satisfy the gate, collapsing the mode onto the lossy pure-SPP branch instead of
  a genuine hybrid mode — confirmed directly: a design selected under a spacer-only gate had
  62.6%/19.2% gap/core confinement and $L_{prop}=4.8\ \mu m$ (in line with a bare
  metal-dielectric plasmonic mode, not a hybrid one); the same search under the combined
  core+spacer gate found 37.5%/43.0% gap/core confinement and $L_{prop}=782\ \mu m$ instead —
  over 100$\times$ longer, with comparable $\gamma$. How the energy splits between core and gap
  is left for the cost function's own $L_{prop}$/$\gamma$ tradeoff (§9, §10) to discover, rather
  than being dictated by the validity gate.
* **Validity** — a mode is `is_valid` only if `conf` exceeds `min_confinement_margin` times the
  confined fraction elsewhere (metal + everywhere else): $\text{conf} > \text{margin} \cdot (1-\text{conf})$.
  The shipped default `min_confinement_margin=1.2` requires the waveguide to hold at least 20%
  more energy than everywhere else combined, i.e. $\text{conf} > 1.2/2.2 \approx 54.5\%$
  (solve the inequality for `conf` at equality to get this threshold for any margin value:
  $\text{margin}/(1+\text{margin})$). This replaced an earlier, much weaker check (`is_valid` iff
  peak intensity in the target region exceeds peak intensity in the core) that passed even when
  the target held a vanishing fraction — confirmed empirically to pass designs with <0.01% of
  total energy in the target region.
* **Smooth cost penalty vs. hard validity boolean.** `is_valid` above stays a hard boolean for
  reporting/plots. The optimizer's *cost*, however, uses `calc_confinement_penalty(conf)` — a
  sigmoid centered on the exact same threshold (`2000 * expit(-steepness * slack)`, where
  `slack = conf - margin*(1-conf)` and `steepness` is `confinement_penalty_steepness`, default
  `20.0`) — instead of a hard `+2000` step at the boundary. A hard step makes the finite-difference
  gradient that gradient-based local search (`L-BFGS-B`, used inside SciPy's `basinhopping`)
  relies on meaningless right at the boundary; confirmed in practice, Basin-Hopping went from
  100% of its evaluations stuck at the flat invalid-penalty plateau (never once finding a valid
  design) to actually climbing toward valid designs once the penalty was smoothed.
* **Selection score** $= \text{conf} + 10$ if valid else $\text{conf}$ — valid modes are always
  preferred over invalid ones regardless of raw confinement value; ties within a validity class
  are broken by confinement. (This scoring, used only to pick the best of the `nmodes` returned
  eigenpairs, still uses the hard `is_valid` boolean — only the cost function uses the smooth
  penalty.)
* **The winning mode's index (`best_mode`) is not physically meaningful and is expected to vary
  between runs/designs.** `eigs` (shift-invert Arnoldi, §2) does not return its `nmodes` eigenpairs
  in any guaranteed order (e.g. sorted by $n_{eff}$) — index `m` is just whichever slot a given
  eigenpair happened to converge into for *that* solve. `calculate_power_confinement` then picks
  whichever slot scores best by the rule above and reports that raw index as `best_mode` — this is
  the number that shows up as "Mode `N`" in the field-plot titles/filenames
  (`plotFields`/`FieldPlot_*_Profile*` in `fdfd_benchmark_plotting.py`) and as `ploting_mode` in
  `fdfd_benchmark_benchmark.py`. Two different solves — different designs (different `BestX`
  geometry), different grid resolution `N`, or even the same geometry re-solved with a different
  eigensolver seed/`ncv` — assemble a different eigenproblem each time, so the eigenpair that ends
  up in, say, slot 0 for one design can land in slot 1 for another; **`best_mode` differing across
  two results folders (e.g. `Mode 0` in one run's `FieldPlot_Profile` vs `Mode 1` in another's) is
  expected behavior, not a bug or a sign the physical mode changed character.** Only the selected
  eigenpair's own $n_{eff}$/confinement/field shape are meaningful and comparable across runs —
  never the raw index itself.

## 6. Effective Index ($n_{eff}$)

$$ n_{eff} = n_{real} + i \cdot n_{imag} $$

* **$n_{real}$**: phase velocity of the light ($\beta = k_0 n_{real}$).
* **$n_{imag}$**: attenuation (loss) of the signal as it propagates.

## 7. Confinement Loss ($\alpha$)

Loss is derived directly from the imaginary part of the effective index. It represents how much
light leaks out of the waveguide or is absorbed by materials (like metals).

**Formula:**
$$ \alpha [\text{dB/m}] = \frac{40 \pi}{\lambda [\text{m}] \cdot \ln(10)} \cdot n_{imag} $$

*   **Optimization Goal:** Minimize this value (or $n_{imag}$).

## 8. Propagation Length ($L_{prop}$)

The propagation length is defined as the distance over which the optical power decays to $1/e$ of
its initial value. It is the inverse of the power attenuation coefficient.

**Formula:**
$$ L_{prop} [\text{m}] = \frac{\lambda [\text{m}]}{4 \pi \cdot n_{imag}} $$

*   **Optimization Goal:** Maximize this value for long-distance transport.

## 9. Nonlinear Coefficient ($\gamma$)

The nonlinear parameter $\gamma$ quantifies the strength of the Kerr nonlinearity (Self-Phase
Modulation) in the waveguide. It depends on the material's nonlinear index ($n_2$) and the
confinement of the optical field within that material.

**Vectorial Formula** (`calculate_gamma_vectorial`, following Afshar & Monro's vectorial
nonlinear-coefficient formulation):

$$ \gamma = \frac{k_0 \epsilon_0}{\mu_0} \frac{\iint n^2(x,y) n_2(x,y) \left[ \rho\cdot\frac{2|E|^4 + |E\cdot E|^2}{3} + (1-\rho)\sum_j |E_j|^4 \right] dx\, dy}{ \left| \iint (E \times H^*) \cdot \hat{z} \, dx\, dy \right|^2 } $$

*   **$n_2$**: nonlinear refractive index, per region — Si core: `n2_si`, $\approx 4.5\times10^{-18}\ m^2/W$;
    spacer: `n2_ddmebt`, $\approx 1.7\times10^{-17}\ m^2/W$ (DDMEBT, §1 — about 4$\times$ Si's, and
    unlike the SiO$_2$ it replaced, DDMEBT is a deliberately nonlinear material, so the spacer is
    now a real contributor, not just a field-enhancement region); metal/cladding/substrate: $n_2=0$.
*   **$\rho$**: interpolates between an isotropic mixing of the field components ($\rho=1$) and the
    sum of individual quartic field-component terms ($\rho=0$), accounting for the crystal
    symmetry of the $\chi^{(3)}$ tensor of the nonlinear material. Si core uses `rho_si` (default
    $1.27$, Si's cubic-crystal anisotropy); spacer uses `rho_ddmebt` (default $1.0$ — DDMEBT is an
    amorphous organic, not a crystal, so its nonlinearity is isotropic).
*   **Optimization Goal:** Maximize this value for nonlinear applications (frequency combs, supercontinuum generation).
*   **Denominator normalization bug (fixed).** The denominator above is computed directly from
    the raw fields returned by `eigs`, which carry an *arbitrary* linear-algebra normalization
    (not physical V/m or A/m units) — so its magnitude can legitimately land anywhere from
    $10^{-70}$ to $10^{-90}$ depending on how `eigs` happened to scale that particular eigenvector,
    with no bearing on the design's actual quality (the full ratio is scale-invariant: numerator
    $\sim E^4$, denominator $\sim(E\cdot H)^2$, both scale identically — confirmed by rescaling all
    fields by $10^6$ and getting an identical $\gamma$). An earlier version of this code had
    `if denominator < 1e-60: return 0.0`, which silently zeroed `gamma` for nearly every design
    regardless of merit. The guard now only checks for an exact-zero or non-finite denominator
    (a genuinely degenerate, non-propagating mode), not a magnitude threshold.

## 10. Figure of Merit (FOM)

In nonlinear optics, there is often a trade-off between high nonlinearity (which requires tight
confinement, often near lossy metals or rough boundaries) and low loss. The Figure of Merit
combines these into a single metric representing the total nonlinear phase shift achievable over
one propagation length.

**Definition:**
$$ \text{FOM} [W^{-1}] = \gamma \times L_{prop} $$

*   **Interpretation:** A higher FOM means the waveguide can generate significant nonlinear effects before the signal is lost.
*   **Optimization Logic:** The `nonlinear` objective mode in this project attempts to maximize $w_p\log_{10}(L_{prop}) + w_g\log_{10}(\gamma)$; when $w_p = w_g$ this is mathematically equivalent to maximizing $\log_{10}(\text{FOM})$ (see `ALGORITHM_PARAMETERS.md` §Objective Modes for the exact cost formula and weights).

## 11. Group Velocity Dispersion (GVD)

Dispersion describes how the refractive index changes with wavelength, causing optical pulses to
broaden or compress over time. Since the material refractive indices in this model are
non-dispersive (§1), the GVD reported here is purely **waveguide (geometric) dispersion**.

**Calculation** (`calculate_gvd`): the mode is re-solved at three nearby wavelengths and
$n_{eff}(\lambda)$ is finite-differenced:

$$ D = -\frac{\lambda}{c} \frac{d^2 n_{eff}}{d \lambda^2} $$

*   **Units:** ps / (nm $\cdot$ km)
*   **Significance:**
    *   **Anomalous Dispersion ($D > 0$):** Required for soliton formation and many nonlinear processes.
    *   **Normal Dispersion ($D < 0$):** Pulse broadening.
*   **Reporting only, no plot.** The scalar value is still computed for the final report (§ Output
    Artifacts in `CODE_ARCHITECTURE.md`). The `plot_dispersion_curve` figure that used to accompany
    it (a 21-point wavelength sweep, i.e. 21 extra FDFD solves per run) has been removed — it was
    a significant, rarely-inspected chunk of every run's wall-clock time for a plot that wasn't
    part of the optimization loop.

## 12. Fabrication Yield Estimate

The benchmark includes a Monte Carlo tolerance study (`run_tolerance_study`), run once on the
winning design after the algorithm comparison completes:

1.  Take the optimized (normalized) geometry parameters $x_{opt}$.
2.  Generate $N=30$ samples by adding Gaussian noise ($\sigma = 0.02$ in normalized $[0,1]$ units, i.e. $\approx 2\%$ of each parameter's range).
3.  Simulate all samples (evaluated in parallel — see `CODE_ARCHITECTURE.md`).
4.  **Yield %** = (samples with $\text{Cost} < 1.25\times\text{Cost}_{opt}$) / 30.

This metric estimates how robust the design is to fabrication errors, not just how good the
nominal design is.
