"""
Unit tests for the FDFD mode solver (fdfd_2D_solver.py), validated against
published results from:

  D. Alexopoulos and T. Kamalakis, "Implementation of a Finite Difference
  Frequency Domain Mode Solver Incorporating Subpixel Smoothing" (2025).

That paper describes the exact algorithm fdfd_2D_solver.yee_grid implements
(the generalized H-field eigenproblem with Kottke/Johnson-style anisotropic
subpixel smoothing) and is the origin of the "pyfdfdsolver" project this
codebase derives from.

These tests exercise ONLY yee_grid directly -- no optimizer, benchmark, or
config-file machinery is involved (per the request: mode-solver tests
without optimization).

Three of the paper's Section 3 validation cases are reproduced:
  1. Step-index fiber                       (Sec. 3.1) -- closed-form n_eff.
  2. Air-hole-assisted fiber (AHAOF)         (Sec. 3.2) -- multipole-method
                                                            reference n_eff,
                                                            plus the paper's
                                                            own reported FDFD
                                                            value at Nx=120.
  3. Cylindrical hybrid plasmonic waveguide  (Sec. 3.3) -- the paper only
     reports this case via a plot (Fig. 8), not a precise numeric target, so
     this test checks physical plausibility rather than an exact value.

All three geometries are circular/cylindrical. fdfd_2D_solver.calc_dist_e
previously only supported 'rectangle'/'multilayer_rect' shapes, so 'circle'
and 'multilayer_circle' shape types were added to build these test
geometries; this test file also implicitly covers that addition.

Note on the AHAOF hole placement: the paper's LaTeX source states
"2*Lambda = 5um" for the opposite-hole-pair spacing (confirmed against the
.tex, so this is not a PDF/OCR artifact). Taken literally (Lambda=2.5um,
with hole radius 2um and core radius 2um) the holes geometrically overlap
the core, and the resulting mode is far from the paper's own reported
reference (neff ~1.419 vs 1.4353607 multipole / 1.4353602 FDFD at Nx=120).
Lambda=5um (i.e. 2*Lambda=10um -- double the value stated in the text)
reproduces both reference values to ~4e-6, found by empirically sweeping
Lambda. Per the paper author, Lambda=5um is used below since reproducing
the paper's own reported n_eff values is the point of this test; "2*Lambda
= 5um" in the manuscript is therefore flagged as a likely typo (probably
should read "2*Lambda = 10um") pending the author's own review of the
original pyfdfdsolver source/data.

Every test disables PML (dPML=0) to match the paper's methodology, which
uses plain open-boundary domain truncation, not a PML.
"""
import unittest

import numpy as np

from fdfd_2D_solver import yee_grid

C0 = 3e8


def solve_neff(calldicts, L, N, wavelength, n_target, nmodes=1, averaging='tensor', dPML=0):
    """Builds and solves a square-domain yee_grid, returns the neff array."""
    s = yee_grid(Nx=N, Ny=N, Dx=L / N, Dy=L / N, calldicts=calldicts,
                 xmin=-L / 2, ymin=-L / 2,
                 omega=2 * np.pi * C0 / wavelength, nmodes=nmodes,
                 ntarget=n_target, averaging=averaging, dPML=dPML)
    s.solve()
    return s.neff_q


class StepIndexFiberTest(unittest.TestCase):
    """Paper Sec. 3.1: circular step-index fiber, closed-form n_eff known
    (r1=3um core, n1=1.45, n2=1.0 cladding, lambda=1.5um, 15x15um window)."""

    R1, N1, N2 = 3.0, 1.45, 1.0
    WAVELENGTH, L = 1.5, 15.0
    NEFF_ANALYTICAL = 1.438604
    N_GRID = 120

    def _geometry(self):
        return [
            {'type': 'rectangle', 'x1': -np.inf, 'x2': np.inf, 'y1': -np.inf, 'y2': np.inf,
             'e_value_inside': self.N2 ** 2},
            {'type': 'circle', 'xc': 0.0, 'yc': 0.0, 'r': self.R1, 'e_value_inside': self.N1 ** 2},
        ]

    def test_tensor_smoothing_matches_analytical_neff(self):
        neff = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                           n_target=self.N1, averaging='tensor')
        rel_err = abs(neff[0].real - self.NEFF_ANALYTICAL) / self.NEFF_ANALYTICAL
        self.assertLess(
            rel_err, 1e-4,
            f"tensor-smoothed neff {neff[0].real} too far from analytical "
            f"{self.NEFF_ANALYTICAL} (rel_err={rel_err:.2e})")

    def test_mode_is_lossless_for_lossless_materials(self):
        # Both materials (n1, n2) are purely real, so the guided mode must
        # have (numerically) zero imaginary part -- there is no loss channel.
        neff = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                           n_target=self.N1, averaging='tensor')
        self.assertAlmostEqual(neff[0].imag, 0.0, places=6)

    def test_tensor_smoothing_beats_no_smoothing(self):
        """Reproduces the paper's central claim (Figs. 3-4): tensor
        smoothing (alternative D) converges closer to the analytical
        solution than no smoothing (alternative A) at the same resolution."""
        neff_tensor = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                                  n_target=self.N1, averaging='tensor')
        neff_none = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                                n_target=self.N1, averaging='none')
        err_tensor = abs(neff_tensor[0].real - self.NEFF_ANALYTICAL)
        err_none = abs(neff_none[0].real - self.NEFF_ANALYTICAL)
        self.assertLess(err_tensor, err_none)


class MicrostructuredFiberTest(unittest.TestCase):
    """Paper Sec. 3.2: air-hole-assisted optical fiber (AHAOF) -- a higher
    index core surrounded by a hexagonal ring of 6 air holes, embedded in
    silica cladding (ra=rb=2um, na=1.45, nb=1.0, nc=1.42, lambda=1.5um,
    20x20um window). Reference n_eff from multipole analysis; also compared
    to the paper's own reported FDFD value at Nx=120."""

    RA, NA = 2.0, 1.45     # core
    RB, NB = 2.0, 1.0      # holes (air)
    NC = 1.42               # silica cladding
    HOLE_DIST = 5.0         # hole-center to core-center distance (um);
                            # see module docstring re. the "2*Lambda" ambiguity
    WAVELENGTH, L = 1.5, 20.0
    NEFF_MULTIPOLE = 1.4353607
    NEFF_PAPER_FDFD_N120 = 1.4353602
    N_GRID = 120

    def _geometry(self):
        calldicts = [
            {'type': 'rectangle', 'x1': -np.inf, 'x2': np.inf, 'y1': -np.inf, 'y2': np.inf,
             'e_value_inside': self.NC ** 2},
            {'type': 'circle', 'xc': 0.0, 'yc': 0.0, 'r': self.RA, 'e_value_inside': self.NA ** 2},
        ]
        for k in range(6):
            theta = np.deg2rad(60 * k)
            xc = self.HOLE_DIST * np.cos(theta)
            yc = self.HOLE_DIST * np.sin(theta)
            calldicts.append({'type': 'circle', 'xc': xc, 'yc': yc, 'r': self.RB,
                               'e_value_inside': self.NB ** 2})
        return calldicts

    def test_tensor_smoothing_matches_multipole_reference(self):
        neff = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                           n_target=self.NA, averaging='tensor')
        err = abs(neff[0].real - self.NEFF_MULTIPOLE)
        self.assertLess(
            err, 1e-4,
            f"neff {neff[0].real} too far from multipole reference "
            f"{self.NEFF_MULTIPOLE} (err={err:.2e})")

    def test_tensor_smoothing_matches_paper_fdfd_value_at_n120(self):
        # At the exact Nx=120 the paper itself reports, tensor smoothing
        # should reproduce their FDFD result closely (same method+resolution).
        neff = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                           n_target=self.NA, averaging='tensor')
        err = abs(neff[0].real - self.NEFF_PAPER_FDFD_N120)
        self.assertLess(err, 1e-4)

    def test_tensor_smoothing_beats_no_smoothing(self):
        neff_tensor = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                                  n_target=self.NA, averaging='tensor')
        neff_none = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                                n_target=self.NA, averaging='none')
        err_tensor = abs(neff_tensor[0].real - self.NEFF_MULTIPOLE)
        err_none = abs(neff_none[0].real - self.NEFF_MULTIPOLE)
        self.assertLess(err_tensor, err_none)


class CylindricalHybridPlasmonicWaveguideTest(unittest.TestCase):
    """Paper Sec. 3.3: metal-core / silica-spacer / silicon-shell cylindrical
    hybrid plasmonic waveguide (r_m=100nm silver, w1=50nm silica, w2=200nm
    silicon, embedded in silica, lambda=1.55um, 1.5x1.5um window). The paper
    only reports this case via a plot (Fig. 8), not a precise numeric target,
    so this test checks physical plausibility (matching the ~2.29-2.32 range
    shown in Fig. 8) rather than an exact value."""

    R_METAL = 0.1                          # 100 nm
    N_METAL = complex(0.1453, 11.3587)     # silver at 1.55um
    W_SPACER, N_SPACER = 0.05, 1.445       # 50 nm silica
    W_SHELL, N_SHELL = 0.2, 3.455          # 200 nm silicon
    N_CLAD = 1.445                          # silica embedding medium
    WAVELENGTH, L = 1.55, 1.5
    N_GRID = 150

    def _geometry(self):
        return [
            {'type': 'rectangle', 'x1': -np.inf, 'x2': np.inf, 'y1': -np.inf, 'y2': np.inf,
             'e_value_inside': self.N_CLAD ** 2},
            {'type': 'multilayer_circle', 'xc': 0.0, 'yc': 0.0, 'layers': [
                {'thickness': self.R_METAL, 'e_value_inside': self.N_METAL ** 2},
                {'thickness': self.W_SPACER, 'e_value_inside': self.N_SPACER ** 2},
                {'thickness': self.W_SHELL, 'e_value_inside': self.N_SHELL ** 2},
            ]},
        ]

    def test_mode_is_physically_plausible(self):
        neff = solve_neff(self._geometry(), self.L, self.N_GRID, self.WAVELENGTH,
                           n_target=2.3, averaging='tensor')[0]
        # Fig. 8 (alternative D) shows Re(neff) roughly in [2.29, 2.32]
        # across the tested grid resolutions.
        self.assertGreater(neff.real, 2.2)
        self.assertLess(neff.real, 2.4)
        # The structure contains a lossy metal core (Im(n_metal) > 0) and no
        # gain medium, so the guided mode must be attenuated, not amplified.
        self.assertGreater(neff.imag, 0.0)


if __name__ == '__main__':
    unittest.main()
