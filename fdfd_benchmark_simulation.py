import numpy as np
from scipy.special import expit
import fdfd_benchmark_config as config

try:
    from fdfd_2D_solver import yee_grid
except ImportError:
    raise ImportError("The 'fdfd_2D_solver' library is missing. Please ensure it is in your Python path.")

def denormalize(x_norm):
    """Converts a normalized parameter vector to physical units."""
    return np.array([config.RAW_BOUNDS[i][0] + val * (config.RAW_BOUNDS[i][1] - config.RAW_BOUNDS[i][0]) for i, val in enumerate(x_norm)])

def get_solver_instance(x_norm, wavelength=None):
    """
    Creates and configures an FDFD solver instance for a given set of
    normalized physical parameters.
    """
    x_phys = denormalize(np.array(x_norm))
    params = dict(zip(config.PARAM_NAMES, x_phys))

    # Common Material Logic
    n3_real = config.SIM_CFG.get('n3_real', 0.1453)
    n3_imag = config.SIM_CFG.get('n3_imag', 11.3587)
    if 'material_selector' in params and 'materials_list' in config.SIM_CFG:
        idx = int(np.floor(params['material_selector']))
        idx = np.clip(idx, 0, len(config.SIM_CFG['materials_list']) - 1)
        material = config.SIM_CFG['materials_list'][idx]
        n3_real, n3_imag = material['real'], material['imag']
    n3_complex = complex(n3_real, n3_imag)

    if config.STRUCT_TYPE == 'rectangular':
        w_wg = float(params.get('w_wg', 0.500))
        h_si = float(params.get('h_si', 0.300))
        h_spacer = float(params.get('h_spacer', 0.050))
        h_metal = float(params.get('h_metal', 0.100))
        nt = float(params.get('n_target', 2.5))

        n_si = 3.47
        n_sio2 = 1.444
        n_ddmebt = config.SIM_CFG.get('n_ddmebt', 1.8)
        n_air = 1.0
        Lx = config.SIM_CFG.get('Lx', 2.0)
        Ly = config.SIM_CFG.get('Ly', 2.0)

        f_dict = [
            {'type': 'rectangle', 'x1': -np.inf, 'x2': +np.inf, 'y1': -np.inf, 'y2': +np.inf, 'e_value_inside': n_air**2},
            {'type': 'rectangle', 'x1': -np.inf, 'x2': +np.inf, 'y1': -np.inf, 'y2': 0.0, 'e_value_inside': n_sio2**2},
            {'type': 'multilayer_rect', 'x0': 0.0, 'y0': 0.0, 'width': w_wg, 'layers': [
                 {'height': h_si, 'e_value_inside': n_si**2},
                 {'height': h_spacer, 'e_value_inside': n_ddmebt**2},
                 {'height': h_metal, 'e_value_inside': n3_complex**2}
            ]}
        ]
        geom_params = (w_wg, h_si, h_spacer, h_metal)

    wl = wavelength if wavelength is not None else config.SIM_CFG.get('wavelength', 1.55)
    N = config.SIM_CFG.get('N', 100)

    s = yee_grid(Nx=N, Ny=N, Dx=Lx/N, Dy=Ly/N,
                 calldicts=f_dict, xmin=-Lx/2, ymin=-Ly/2,
                 omega=2*np.pi*config.C0/wl, nmodes=config.SIM_CFG.get('nmodes', 3), ntarget=nt,
                 dPML=config.SIM_CFG.get('dPML', 5), order=config.SIM_CFG.get('order', 2),
                 R0=config.SIM_CFG.get('R0', 1e-17), sigma_max=config.SIM_CFG.get('sigma_max', 1.0),
                 eig_solver=config.SIM_CFG.get('eig_solver', 'superlu'))

    return s, geom_params

def calculate_power_confinement(Y_solver, *geom_params):
    """
    Analyzes the fields from a solved instance to find the best mode and
    calculate confinement, validity, and other metrics.
    """
    best_idx = 0
    best_metric = -1.0
    best_res = (0.0, 0.0, False, 0.5) # conf, metric, is_valid, gap_share

    Dx, Dy = Y_solver.Dx, Y_solver.Dy
    x = np.linspace(Y_solver.xmin, Y_solver.xmin + Y_solver.Nx * Dx, Y_solver.Nx)
    y = np.linspace(Y_solver.ymin, Y_solver.ymin + Y_solver.Ny * Dy, Y_solver.Ny)

    if config.STRUCT_TYPE == 'rectangular':
        w_wg, h_si, h_spacer, h_metal = geom_params
        X, Y = np.meshgrid(x, y, indexing='ij')
        
        y_s_min = 0.0 + h_si
        y_s_max = y_s_min + h_spacer
        x_min = -w_wg / 2.0
        x_max = w_wg / 2.0
        
        mask_target = (X >= x_min) & (X <= x_max) & (Y >= y_s_min) & (Y <= y_s_max)
        mask_core = (X >= x_min) & (X <= x_max) & (Y >= 0) & (Y <= h_si)
        mask_clad = (Y < 0)
        mask_edge = (Y > (h_si + h_spacer + h_metal + 0.2))
        # The confinement test spans BOTH waveguides -- the photonic one
        # (Si core, mask_core) and the plasmonic one (spacer/gap,
        # mask_target) -- not the gap alone. Gating validity on the gap
        # alone forced the optimizer to drain energy out of the Si core to
        # satisfy it, which collapses the mode onto the pure-SPP branch
        # (confirmed: a design with 62.6% gap/19.2% core confinement had
        # Lp=4.8um, on par with a bare metal-dielectric plasmonic mode, not
        # a hybrid one). A genuine hybrid mode should keep most of its
        # energy somewhere in the guiding stack (core+gap combined) rather
        # than leaking into the cladding/substrate/background.
        #
        # UPDATE (mode-balance-validity-gate branch): the combined gate
        # above stops the mode from draining into the cladding, but it does
        # NOT stop it from draining almost entirely into the core instead --
        # confirmed directly against a completed 11-algorithm sweep
        # (Fiber_Opt_20260929_175740): 5 of 11 algorithms' lowest-Cost round
        # converged to a mode with only 2.7%-8.1% of the waveguide's energy
        # in the gap (the rest in the core), essentially a near-pure
        # photonic mode that clears this gate cheaply without needing the
        # plasmonic gap at all. min_gap_share/max_gap_share below now gate
        # on that split too, instead of leaving it fully to the cost
        # function's Lp/gamma tradeoff to discover on its own.
        mask_waveguide = mask_target | mask_core

    # A mode only counts as "valid" if the waveguide (core+gap combined)
    # field is genuinely stronger than the rest of the structure (metal +
    # everywhere else), not merely if its peak pixel edges out the core's
    # peak (the old `I_target_max > I_core_max` check passed even when the
    # spacer held a vanishing fraction of the total field) and not merely if
    # it clears a low floor (a low floor let the optimizer chase Lp/gamma
    # with a field that barely touches the waveguide at all).
    # min_confinement_margin=1.2 requires the waveguide to hold at least 20%
    # more energy than everywhere else combined (conf > ~54.5% of total).
    min_confinement_margin = config.SIM_CFG.get('min_confinement_margin', 1.2)

    # Balance gate (see the UPDATE comment above): gap_share = fraction of
    # the *confined* (core+gap) energy that's in the gap rather than the
    # core. 0.5 is a perfectly even split; a mode only counts as valid if
    # gap_share falls inside [min_gap_share, max_gap_share] -- i.e. neither
    # side holds essentially all the energy. Defaults (0.2, 0.8) were
    # picked directly off the observed split in that sweep: the 5
    # degenerate rounds clustered at 2.7%-8.1% and the balanced ones at
    # 45%-66%, a wide gap with nothing near the boundary either way.
    min_gap_share = config.SIM_CFG.get('min_gap_share', 0.2)
    max_gap_share = config.SIM_CFG.get('max_gap_share', 0.8)

    # Near-cutoff gate: the two gates above bound how the *confined*
    # (core+gap) energy is split, but say nothing about where the
    # remaining fraction goes. Confirmed directly against a completed
    # 11-algorithm sweep (Fiber_Opt_20261024_145509): 3 of 11 algorithms'
    # winning rounds (Bayesian-GP, Bayesian-RF, Dual-Anneal) cleared both
    # gates above yet showed a visibly different field profile -- a
    # second, comparable-height peak deep in the SiO2 substrate instead of
    # a short decaying tail, i.e. a weakly-guided mode sitting close to
    # its cutoff rather than a tightly-bound hybrid mode. The raw
    # substrate-energy fraction doesn't separate the two groups cleanly
    # (6.5%-12.3% in both, since a fixed-size simulation box truncates the
    # long evanescent tail of a near-cutoff mode and understates it), but
    # Re(neff) does: the 3 bad rounds sat at 1.91-2.13, the other 8 at
    # 2.37-2.64, a clean gap. This is the standard normalized-frequency
    # cutoff criterion for a dielectric waveguide (neff -> n_clad at
    # cutoff, -> n_core for a tightly-bound mode) -- and unlike the energy
    # fraction, it doesn't depend on how big the simulation box is.
    # min_neff_above_clad_margin=1.5 sets the threshold at 1.5*n_sio2 =
    # 2.166, which falls in the gap between the two groups above.
    n_sio2_cutoff = 1.444
    min_neff_above_clad_margin = config.SIM_CFG.get('min_neff_above_clad_margin', 1.5)
    min_neff_real = n_sio2_cutoff * min_neff_above_clad_margin

    # Iterate over all modes to find the best one
    for m in range(Y_solver.nmodes):
        try:
            E_sq = np.abs(Y_solver.norm_e_calc[m, :, :])**2
            P_tot = np.sum(E_sq) * Dx * Dy
            if P_tot == 0 or np.isnan(P_tot): continue

            conf = np.sum(E_sq[mask_waveguide]) * Dx * Dy / P_tot
            conf_core_m = np.sum(E_sq[mask_core]) * Dx * Dy / P_tot
            conf_gap_m = np.sum(E_sq[mask_target]) * Dx * Dy / P_tot
            balance_denom = conf_core_m + conf_gap_m
            gap_share = conf_gap_m / balance_denom if balance_denom > 1e-12 else 0.5

            if True: # Rectangular Logic
                conf_rest = 1.0 - conf
                # This structure is built entirely from passive lossy
                # materials (Ag/Au/Cu/Al metal, lossless dielectrics -- see
                # get_solver_instance) and no gain medium anywhere, so it can
                # only support net *loss*, never net gain: a negative
                # Im(neff_q) is always a numerical artifact, not physics.
                # In practice this shows up at unresolved near-degenerate
                # mode crossings, where `eigs` can return a spurious
                # eigenpair -- confirmed directly: a design with conf=0.60%
                # (i.e. already failing the confinement gate below) and
                # Im(neff)=-2.1e-4 was, before this check existed, still
                # reachable as a reported "valid" result via a different
                # near-degenerate round, producing an FOM ~20x anything else
                # in the whole study. Reject it outright here rather than
                # letting downstream code silently report np.abs() of it as
                # if it were ordinary loss.
                is_physical = np.imag(Y_solver.neff_q[m]) >= 0
                is_balanced = min_gap_share < gap_share < max_gap_share
                is_above_cutoff = np.real(Y_solver.neff_q[m]) > min_neff_real
                is_valid = is_physical and (conf > min_confinement_margin * conf_rest) and is_balanced and is_above_cutoff
                metric = conf
                selection_score = conf + (10.0 if is_valid else 0.0)
                if not is_physical:
                    # Keep this from winning mode selection even as a last
                    # resort when nothing else clears the confinement gate --
                    # an invalid-but-physical mode is still a better answer
                    # than an unphysical one.
                    selection_score -= 100.0

            if selection_score > best_metric:
                best_metric = selection_score
                best_idx = m
                best_res = (conf, metric, is_valid, gap_share)
        except: continue

    return best_res[0], best_res[1], best_res[2], best_res[3], best_idx

def calculate_core_gap_balance(Y_solver, best_mode, *geom_params):
    """
    Diagnostic-only: how a mode's confined power actually splits between the
    photonic Si core and the plasmonic spacer/gap, as opposed to the combined
    core+gap number calculate_power_confinement reports and gates on. See its
    docstring/PHYSICS_METRICS.md Sec 5 -- the combined gate deliberately
    leaves this split unconstrained, since gating on the gap alone once
    collapsed the mode onto the pure-SPP branch (62.6%/19.2% gap/core,
    Lp=4.8um) instead of a genuine hybrid one (37.5%/43.0%, Lp=782um).

    This standalone function itself is still not called by the optimizer's
    cost function or validity gate -- it exists for reporting a finished
    design's split after the fact (Best_Designs_Matrix.csv, the overall
    winner's summary). On the mode-balance-validity-gate branch,
    calculate_power_confinement now gates on an equivalent split computed
    inline (not via this function, to avoid recomputing E_sq per mode), so
    the split this reports and the split that gate enforces are the same
    quantity, just computed in two places for two different purposes.

    Returns (conf_core, conf_gap, gap_share) -- the first two as fractions
    of total mode power (same convention as calculate_power_confinement's
    `conf`, and as already used in PHYSICS_METRICS.md); gap_share =
    conf_gap / (conf_core + conf_gap) is 0.5 for a perfectly even split,
    and near 0 or 1 when the waveguide's confined energy is overwhelmingly
    in the core or the gap respectively.
    """
    Dx, Dy = Y_solver.Dx, Y_solver.Dy
    x = np.linspace(Y_solver.xmin, Y_solver.xmin + Y_solver.Nx * Dx, Y_solver.Nx)
    y = np.linspace(Y_solver.ymin, Y_solver.ymin + Y_solver.Ny * Dy, Y_solver.Ny)

    if config.STRUCT_TYPE != 'rectangular':
        return 0.0, 0.0, 0.5

    w_wg, h_si, h_spacer, h_metal = geom_params
    X, Y = np.meshgrid(x, y, indexing='ij')

    y_s_min = 0.0 + h_si
    y_s_max = y_s_min + h_spacer
    x_min = -w_wg / 2.0
    x_max = w_wg / 2.0

    mask_target = (X >= x_min) & (X <= x_max) & (Y >= y_s_min) & (Y <= y_s_max)
    mask_core = (X >= x_min) & (X <= x_max) & (Y >= 0) & (Y <= h_si)

    E_sq = np.abs(Y_solver.norm_e_calc[best_mode, :, :]) ** 2
    P_tot = np.sum(E_sq) * Dx * Dy
    if P_tot == 0 or np.isnan(P_tot):
        return 0.0, 0.0, 0.5

    conf_core = np.sum(E_sq[mask_core]) * Dx * Dy / P_tot
    conf_gap = np.sum(E_sq[mask_target]) * Dx * Dy / P_tot
    denom = conf_core + conf_gap
    gap_share = conf_gap / denom if denom > 1e-12 else 0.5
    return conf_core, conf_gap, gap_share

def calc_confinement_penalty(conf, gap_share=None, neff_real=None):
    """
    Smooth (sigmoid) stand-in for the hard `if not is_valid: cost += 2000`
    step, for use in the optimizer's cost function only (the `is_valid`
    boolean from calculate_power_confinement, used for reporting/plots,
    still applies the exact same hard threshold).

    A hard step makes the finite-difference gradient that L-BFGS-B (and any
    other local/gradient-based search) relies on meaningless right at the
    validity boundary -- a design at 54.4% confinement and one at 54.6% are
    physically almost identical, but differ in cost by ~2000. This ramps
    smoothly through the exact same threshold (conf > margin*(1-conf))
    instead, via a sigmoid centered on that boundary, so local search can
    follow a slope toward validity rather than hitting a wall.

    gap_share (mode-balance-validity-gate branch): same smooth-ramp
    treatment for calculate_power_confinement's balance gate
    (min_gap_share < gap_share < max_gap_share). Two independent sigmoids,
    one per boundary, so there's a slope pushing back toward the balanced
    zone from either side; take the max rather than summing them since at
    most one boundary is ever actually being violated at once. Pass None
    (the default) to skip this entirely -- e.g. for a caller that hasn't
    computed gap_share, or to isolate the confinement gate's own effect.

    neff_real (near-cutoff-mode-gate branch): same smooth-ramp treatment
    for calculate_power_confinement's near-cutoff gate (neff_real >
    min_neff_above_clad_margin * n_sio2). See that gate's comment for why
    it exists -- it rejects weakly-guided modes that clear the two gates
    above by sitting close to cutoff instead of being tightly bound. Pass
    None (the default) to skip this entirely.

    Steepness must be high enough that the penalty is ~0 well inside the
    valid region, otherwise its sigmoid tail leaks into the cost of every
    valid design. The original steepness of 20 left ~5 cost units of
    balance penalty even at the ideal gap_share = 0.5 (2000*expit(-20*0.3)),
    rising to ~13 at 0.45 -- an order of magnitude more than the
    -0.5*log10(Lp) - 0.5*log10(gamma) FOM term varies across good designs.
    The optimizers were therefore effectively maximizing balance (every
    winner of Fiber_Opt_20261011_113927 sat at gap_share 49.9-50.2%) rather
    than FOM, the cost was positive, and the cost ranking disagreed with the
    FOM ranking. At 100 the penalty is < 1e-9 at 0.3 from a boundary and
    < 0.1 at 0.1 from it, while still ramping over ~0.02 rather than a step.
    """
    margin = config.SIM_CFG.get('min_confinement_margin', 1.2)
    steepness = config.SIM_CFG.get('confinement_penalty_steepness', 100.0)
    slack = conf - margin * (1.0 - conf)
    gate = expit(-steepness * slack)
    penalty = 2000.0 * gate

    if gap_share is not None:
        min_gap_share = config.SIM_CFG.get('min_gap_share', 0.2)
        max_gap_share = config.SIM_CFG.get('max_gap_share', 0.8)
        balance_steepness = config.SIM_CFG.get('balance_penalty_steepness', 100.0)
        low_slack = gap_share - min_gap_share
        high_slack = max_gap_share - gap_share
        low_gate = expit(-balance_steepness * low_slack)
        high_gate = expit(-balance_steepness * high_slack)
        penalty += 2000.0 * max(low_gate, high_gate)

    if neff_real is not None:
        n_sio2_cutoff = 1.444
        min_neff_above_clad_margin = config.SIM_CFG.get('min_neff_above_clad_margin', 1.5)
        cutoff_steepness = config.SIM_CFG.get('cutoff_penalty_steepness', 100.0)
        cutoff_slack = neff_real - n_sio2_cutoff * min_neff_above_clad_margin
        penalty += 2000.0 * expit(-cutoff_steepness * cutoff_slack)

    return penalty

def calculate_gvd(x_norm, center_lambda_um):
    """Calculates Group Velocity Dispersion (GVD) in ps/(nm*km)."""
    delta_um = 0.001 # 1 nm step
    lambdas = [center_lambda_um - delta_um, center_lambda_um, center_lambda_um + delta_um]
    neffs = []
    
    for l in lambdas:
        s, radii = get_solver_instance(x_norm, wavelength=l)
        if s is None: return 0.0
        try:
            s.solve()
            # Use the robust mode selector to track the correct mode
            *_, best_mode = calculate_power_confinement(s, *radii)
            neffs.append(np.real(s.neff_q[best_mode]))
        except:
            return 0.0
            
    if len(neffs) < 3: return 0.0

    delta_m = delta_um * 1e-6
    d2n_dl2 = (neffs[2] - 2*neffs[1] + neffs[0]) / (delta_m**2)
    
    l_m = center_lambda_um * 1e-6
    D_si = -(l_m / config.C0) * d2n_dl2
    
    return D_si * 1e6 # Convert s/m^2 to ps/(nm*km)

def calculate_gamma_vectorial(Y_solver, mode_idx, geom_params, wavelength_um):
    """
    Calculates the vectorial nonlinear coefficient gamma.
    """
    w_m = wavelength_um * 1e-6
    k0 = 2 * np.pi / w_m
    mu0 = 4 * np.pi * 1e-7
    eps0 = 8.8541878128e-12
    eps0_div_mu0 = eps0 / mu0

    Dx_m, Dy_m = Y_solver.Dx * 1e-6, Y_solver.Dy * 1e-6
    x = np.linspace(Y_solver.xmin, Y_solver.xmin + Y_solver.Nx * Y_solver.Dx, Y_solver.Nx)
    y = np.linspace(Y_solver.ymin, Y_solver.ymin + Y_solver.Ny * Y_solver.Dy, Y_solver.Ny)
    X, Y_grid = np.meshgrid(x, y, indexing='ij')

    # Reconstruct n(x,y) and n2(x,y) grids
    n_real_grid = np.ones_like(X) * 1.0
    n2_grid = np.zeros_like(X)
    rho_grid = np.ones_like(X) * 1.0

    if True:
        w_wg, h_si, h_spacer, h_metal = geom_params
        n_si = 3.47
        n_sio2 = 1.444
        n_ddmebt = config.SIM_CFG.get('n_ddmebt', 1.8)
        n_metal_real = config.SIM_CFG.get('n3_real', 0.1453)

        n_real_grid[Y_grid < 0] = n_sio2
        mask_si = (X >= -w_wg/2) & (X <= w_wg/2) & (Y_grid >= 0) & (Y_grid < h_si)
        n_real_grid[mask_si] = n_si
        n2_grid[mask_si] = config.SIM_CFG.get('n2_si', 4.5e-18)
        rho_grid[mask_si] = config.SIM_CFG.get('rho_si', 1.27)
        mask_spacer = (X >= -w_wg/2) & (X <= w_wg/2) & (Y_grid >= h_si) & (Y_grid < h_si + h_spacer)
        n_real_grid[mask_spacer] = n_ddmebt
        n2_grid[mask_spacer] = config.SIM_CFG.get('n2_ddmebt', 1.7e-17)
        rho_grid[mask_spacer] = config.SIM_CFG.get('rho_ddmebt', 1.0)
        mask_metal = (X >= -w_wg/2) & (X <= w_wg/2) & (Y_grid >= h_si + h_spacer) & (Y_grid < h_si + h_spacer + h_metal)
        n_real_grid[mask_metal] = n_metal_real
    
    n_sq_grid = n_real_grid**2

    # Get Fields
    Ex, Ey, Ez = Y_solver.ex_calc[mode_idx], Y_solver.ey_calc[mode_idx], Y_solver.ez_calc[mode_idx]
    Hx, Hy = Y_solver.hx[mode_idx], Y_solver.hy[mode_idx]

    # Denominator
    # gamma = k0 * eps0_div_mu0 * numerator / denominator is scale-invariant:
    # eigs() returns eigenvectors with an arbitrary (non-physical) norm, so E
    # and H here can be many orders of magnitude smaller than "real" V/m or
    # A/m fields -- but numerator ~ |E|^4 and denominator ~ (E*H)^2 both scale
    # as (arbitrary factor)^4, so the ratio is unaffected regardless of that
    # scale. A magnitude-based cutoff like `denominator < 1e-60` is therefore
    # wrong here: it silently zeroed out gamma for essentially every design,
    # since these fields routinely land in the 1e-70 to 1e-90 range. The only
    # real failure mode is an exact/degenerate zero (no net power flow) or a
    # non-finite result, which is what this guards against instead.
    Sz_complex = Ex * np.conj(Hy) - Ey * np.conj(Hx)
    integral_Sz_complex = np.sum(Sz_complex) * Dx_m * Dy_m
    denominator = np.abs(integral_Sz_complex)**2
    if denominator == 0 or not np.isfinite(denominator): return 0.0

    # Numerator
    E_sq_abs = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
    E_fourth_abs = E_sq_abs**2
    E_dot_E = Ex**2 + Ey**2 + Ez**2
    E_dot_E_term = np.real(E_dot_E * np.conj(E_dot_E))
    sum_E_j_fourth = np.abs(Ex)**4 + np.abs(Ey)**4 + np.abs(Ez)**4

    integrand_num = n_sq_grid * n2_grid * (rho_grid * (2*E_fourth_abs + E_dot_E_term)/3.0 + (1-rho_grid)*sum_E_j_fourth)
    numerator = np.sum(integrand_num) * Dx_m * Dy_m

    gamma = k0 * eps0_div_mu0 * numerator / denominator
    return gamma

def calculate_effective_mode_area(Y_solver, mode_idx):
    """
    Nonlinear effective mode area, A_eff = (integral |E|^2 dA)^2 / integral |E|^4 dA
    -- the standard scalar definition (e.g. Agrawal) paired with the vectorial
    gamma above. Like gamma, this ratio is invariant to the arbitrary
    normalization `eigs()` gives the eigenvector (numerator ~ |E|^4, denominator
    ~ |E|^4, both scale identically), so no field re-normalization is needed.
    Returned in um^2 since Y_solver.Dx/Dy are already in um.
    """
    Ex, Ey, Ez = Y_solver.ex_calc[mode_idx], Y_solver.ey_calc[mode_idx], Y_solver.ez_calc[mode_idx]
    E_sq = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
    dA = Y_solver.Dx * Y_solver.Dy
    numerator = (np.sum(E_sq) * dA) ** 2
    denominator = np.sum(E_sq ** 2) * dA
    if denominator == 0 or not np.isfinite(denominator):
        return 0.0
    return numerator / denominator