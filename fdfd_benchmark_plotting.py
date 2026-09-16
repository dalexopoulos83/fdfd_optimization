import os
import numpy as np
import matplotlib.pyplot as plt

def draw_structure_boundaries(Y, ax=None):
    """
    Draws the boundaries of the simulated structure on a matplotlib axes.
    """
    if ax is None:
        ax = plt.gca()
        
    if not hasattr(Y, 'calldicts'):
        return
        
    for d in Y.calldicts:
        if d['type'] == 'rectangle':
            x1 = d.get('x1', -np.inf)
            x2 = d.get('x2', np.inf)
            y1 = d.get('y1', -np.inf)
            y2 = d.get('y2', np.inf)
            
            if x1 > -np.inf:
                ix1 = (x1 - Y.xmin) / Y.Dx
                ax.plot([ix1, ix1], [0, Y.Ny], 'w-', linewidth=1)
            if x2 < np.inf:
                ix2 = (x2 - Y.xmin) / Y.Dx
                ax.plot([ix2, ix2], [0, Y.Ny], 'w-', linewidth=1)
            if y1 > -np.inf:
                iy1 = (y1 - Y.ymin) / Y.Dy
                ax.plot([0, Y.Nx], [iy1, iy1], 'w-', linewidth=1)
            if y2 < np.inf:
                iy2 = (y2 - Y.ymin) / Y.Dy
                ax.plot([0, Y.Nx], [iy2, iy2], 'w-', linewidth=1)

        elif d['type'] == 'multilayer_rect':
             xc = d['x0']
             w = d['width']
             y_cursor = d['y0']
             
             ix_left = (xc - w/2 - Y.xmin) / Y.Dx
             ix_right = (xc + w/2 - Y.xmin) / Y.Dx
             iy_start = (y_cursor - Y.ymin) / Y.Dy
             
             current_y = y_cursor
             for layer in d['layers']:
                 h = layer['height']
                 current_y += h
             
             iy_end = (current_y - Y.ymin) / Y.Dy
             
             # Draw Box
             ax.plot([ix_left, ix_left], [iy_start, iy_end], 'w-', linewidth=1, alpha=0.8)
             ax.plot([ix_right, ix_right], [iy_start, iy_end], 'w-', linewidth=1, alpha=0.8)
             ax.plot([ix_left, ix_right], [iy_start, iy_start], 'w-', linewidth=1, alpha=0.8)
             ax.plot([ix_left, ix_right], [iy_end, iy_end], 'w-', linewidth=1, alpha=0.8)
             
             # Draw Layers
             current_y = y_cursor
             for layer in d['layers'][:-1]:
                 h = layer['height']
                 current_y += h
                 iy = (current_y - Y.ymin) / Y.Dy
                 ax.plot([ix_left, ix_right], [iy, iy], 'w--', linewidth=1, alpha=0.8)

def plotFields(Y, NN, nmodes, ploting_mode, Nx, Ny, Lx, Ly, i, title, file_name, saveFile, radii=None):
    """
    Visualizes the electromagnetic fields, profile, and refractive index structure.
    """
    Hx, Hy, Hz = [np.zeros([NN.size, nmodes, Nx, Ny], dtype=complex) for _ in range(3)]
    Ex, Ey, Ez, E_norm = [np.zeros([NN.size, nmodes, Nx, Ny], dtype=complex) for _ in range(4)]

    Hx[i, :, :, :], Hy[i, :, :, :], Hz[i, :, :, :] = Y.hx, Y.hy, Y.hz
    Ex[i, :, :, :], Ey[i, :, :, :], Ez[i, :, :, :] = Y.ex_calc, Y.ey_calc, Y.ez_calc
    E_norm[i, :, :, :] = Y.norm_e_calc
    
    field_types = [(Hx, 'Hx'), (Hy, 'Hy'), (Hz, 'Hz'), (Ex, 'Ex'), (Ey, 'Ey'), (Ez, 'Ez'), (E_norm, 'Normalized_E')]

    for idx, (data, label) in enumerate(field_types):
        plt.figure()
        ax = plt.gca()
        plt.title(rf'{label} | $n_{{eff}}$: {Y.neff_q[ploting_mode]:.4f}')
        plt.pcolor(np.abs(data[i, ploting_mode].T))
        plt.colorbar()
        draw_structure_boundaries(Y, ax=ax)
        if saveFile:
            plt.savefig(f"{file_name}_{label}.pdf", format='pdf')
            plt.savefig(f"{file_name}_{label}.jpg", format='jpg', dpi=300)
        plt.show()
        plt.close()

    # Profile Plot
    plt.figure()
    # Deliberately omits the raw eigenmode slot index (`ploting_mode`): it's an
    # arbitrary `eigs` return-order artifact, not physically meaningful or
    # comparable across runs/designs (see PHYSICS_METRICS.md §5).
    plt.title(f'Profile {title}')
    # Plotting a cut through the center of the waveguide (x=0)
    center_x_idx = int(Nx/2)
    plt.plot(np.linspace(Y.ymin, Y.ymax, Ny), np.abs(E_norm[i, ploting_mode, center_x_idx, :]))
    plt.xlabel(r'Y ($\mu m$)')
    plt.ylabel('|E|')
    
    if radii is not None:
        import fdfd_benchmark_config as config # Local import to avoid circular dependency at top level
        if config.STRUCT_TYPE == 'rectangular' and len(radii) == 4:
            w_wg, h_si, h_spacer, h_metal = radii
            # Draw horizontal lines for layers (y=0 is substrate top)
            y_levels = [0, h_si, h_si+h_spacer, h_si+h_spacer+h_metal]
            labels = ['Substrate', 'Si', 'Spacer', 'Metal']
            colors = ['k', 'r', 'b', 'g']
            # Plot vertical lines on the y-profile plot
            for y_lev, col, lbl in zip(y_levels, colors, labels):
                plt.axvline(x=y_lev, color=col, linestyle='--', label=lbl, alpha=0.6)
            plt.legend()
            
    if saveFile:
        plt.savefig(f"{file_name}_Profile.pdf", format='pdf')
        plt.savefig(f"{file_name}_Profile.jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

    # Structure Plot
    plt.figure()
    ax = plt.gca()
    plt.title(f'Simulated Structure (Real Part of Permittivity)')
    plt.pcolor(np.real(Y.eavg[0::2, 1::2].T))
    plt.colorbar(label="Re(ε)")
    draw_structure_boundaries(Y, ax=ax)
    if saveFile:
        plt.savefig(f"{file_name}_Structure.pdf", format='pdf')
        plt.savefig(f"{file_name}_Structure.jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

    # Imaginary part of Structure
    plt.figure()
    ax = plt.gca()
    plt.title(f'Simulated Structure (Imaginary Part of Permittivity)')
    plt.pcolor(np.imag(Y.eavg[0::2, 1::2].T))
    plt.colorbar(label="Im(ε)")
    draw_structure_boundaries(Y, ax=ax)
    if saveFile:
        plt.savefig(f"{file_name}_Structure_Imag.pdf", format='pdf')
        plt.savefig(f"{file_name}_Structure_Imag.jpg", format='jpg', dpi=300)
    plt.show()
    plt.close()

def plot_combined_normalized_fields(entries, out_dir, filename="Combined_NormalizedE_Fields", max_cols=3):
    """
    Multi-panel comparison of the normalized |E| field map for each
    algorithm's winning design, one subplot per algorithm, wrapped into a
    grid of at most `max_cols` panels per row instead of a single wide row.

    `entries` is a list of dicts: {'name': str, 'solver': yee_grid, 'mode': int}.
    """
    n = len(entries)
    if n == 0:
        return

    n_cols = min(n, max_cols)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), squeeze=False)
    flat_axes = axes.flatten()

    for ax, entry in zip(flat_axes, entries):
        Y = entry['solver']
        mode = entry['mode']
        e_norm = np.abs(Y.norm_e_calc[mode])
        im = ax.pcolor(e_norm.T)
        ax.set_title(f"{entry['name']}\n" + rf"$n_{{eff}}$: {Y.neff_q[mode]:.4f}")
        draw_structure_boundaries(Y, ax=ax)
        fig.colorbar(im, ax=ax)

    for ax in flat_axes[n:]:
        ax.axis('off')

    plt.tight_layout()
    base_path = os.path.join(out_dir, filename)
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close(fig)

def plot_combined_profiles(entries, out_dir, filename="Combined_Profiles", max_cols=3):
    """
    Multi-panel comparison of the |E| profile cut (through x=0) for each
    algorithm's winning design, one subplot per algorithm, wrapped into a
    grid of at most `max_cols` panels per row instead of a single wide row.

    `entries` is a list of dicts: {'name': str, 'solver': yee_grid, 'mode': int, 'radii': tuple}.
    """
    import fdfd_benchmark_config as config  # Local import to avoid circular dependency at top level

    n = len(entries)
    if n == 0:
        return

    n_cols = min(n, max_cols)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows), squeeze=False)
    flat_axes = axes.flatten()

    for ax, entry in zip(flat_axes, entries):
        Y = entry['solver']
        mode = entry['mode']
        radii = entry.get('radii')
        center_x_idx = int(Y.Nx / 2)
        e_norm = np.abs(Y.norm_e_calc[mode])

        ax.plot(np.linspace(Y.ymin, Y.ymax, Y.Ny), e_norm[center_x_idx, :])
        ax.set_title(entry['name'])
        ax.set_xlabel(r'Y ($\mu m$)')
        ax.set_ylabel('|E|')

        if radii is not None and config.STRUCT_TYPE == 'rectangular' and len(radii) == 4:
            w_wg, h_si, h_spacer, h_metal = radii
            y_levels = [0, h_si, h_si + h_spacer, h_si + h_spacer + h_metal]
            labels = ['Substrate', 'Si', 'Spacer', 'Metal']
            colors = ['k', 'r', 'b', 'g']
            for y_lev, col, lbl in zip(y_levels, colors, labels):
                ax.axvline(x=y_lev, color=col, linestyle='--', label=lbl, alpha=0.6)
            ax.legend(fontsize=8)

    for ax in flat_axes[n:]:
        ax.axis('off')

    plt.tight_layout()
    base_path = os.path.join(out_dir, filename)
    plt.savefig(base_path + ".pdf", format='pdf')
    plt.savefig(base_path + ".jpg", format='jpg', dpi=300)
    plt.show()
    plt.close(fig)