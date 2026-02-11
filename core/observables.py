"""Observables computation module for pyrochlore lattice gauge mean-field theory (GMFT).

This module is the main observables computation layer, providing:

- **Static Spin Structure Factor (SSSF)**: equal-time correlations in momentum space,
  including local, global, transverse, and neutron scattering function (NSF) channels.
- **Dynamic Spin Structure Factor (DSSF)**: frequency-resolved spin correlations
  along high-symmetry k-paths through the Brillouin zone.
- **Two-spinon continuum**: upper/lower edges and density of states via convolution.
- **Quantum Fisher Information**: multipartite entanglement witness integrated
  over momentum space.

Supported HKL scattering planes: hhl, hk0, hhknk, hkk, hh2k, hnhl.

Heavy q-point loops are parallelised with MPI (mpi4py) using a scatter–gather
pattern: each rank computes a slice of the q-point grid and results are
collected on rank 0 for I/O and plotting.
"""
import numpy as np

from core.misc_helper import *
import matplotlib.pyplot as plt
from matplotlib import cm
import core.pyrochlore_gmft as pycon
from mpi4py import MPI
import os
import pathlib
import netCDF4 as nc


# Lookup dictionaries for HKL coordinate conversions and graph functions
# These map hkl plane names to their respective conversion/graphing functions
HKL_TO_K_FUNCS = {
    "hk0": hkztoK,
    "hnhl": hnhltoK,
    "hhl": hhltoK,
    "hhknk": hhknktoK,
    "hh2k": hnhkkn2ktoK,  # default fallback
    "hkk": hhknktoK,  # hkk uses same as hhknk
}

HKL_GRAPH_FUNCS = {
    "hk0": None,  # Will be set after function definitions
    "hnhl": None,
    "hhl": None,
    "hhknk": None,
    "hh2k": None,
    "hkk": None,
}


def hkl_to_K(hkl, A, B, K_offset=0):
    """
    Convert HKL plane coordinates to K-space vectors.
    
    Args:
        hkl: String specifying the plane type ("hk0", "hnhl", "hhl", "hhknk", "hkk", "hh2k")
        A, B: Meshgrid arrays of coordinates
        K_offset: Offset value for the third coordinate (default 0)
    
    Returns:
        K-space vectors reshaped to (nK*nK, 3)
    """
    nK = A.shape[0]
    convert_func = HKL_TO_K_FUNCS.get(hkl, hnhkkn2ktoK)  # default fallback
    return convert_func(A, B, K_offset).reshape((nK * nK, 3))


def get_hkl_graph_func(hkl):
    """
    Get the appropriate graph function for the given HKL plane type.
    
    Args:
        hkl: String specifying the plane type
    
    Returns:
        The corresponding SSSFGraph function
    """
    return HKL_GRAPH_FUNCS.get(hkl, HKL_GRAPH_FUNCS.get("hkk"))  # default to hkk


def SSSF_plot_from_file(folder, hkl, Hr=4, Lr=4, vmin=np.nan, vmax=np.nan, cmap='jet', 
                         components=None, interpolation='lanczos', output_suffix=''):
    """
    Plot SSSF data from previously saved text files without recalculation.
    
    Args:
        folder: Path to folder containing SSSF output files (e.g., 'SSSF_hhl')
        hkl: String specifying the plane type ("hk0", "hnhl", "hhl", "hhknk", "hkk", "hh2k")
        Hr: Horizontal range extent (default 4)
        Lr: Vertical range extent (default 4) 
        vmin: Minimum value for colormap (default np.nan for auto)
        vmax: Maximum value for colormap (default np.nan for auto)
        cmap: Colormap name (default 'viridis')
        components: List of components to plot. Options: 'Szz', 'Szzglobal', 'SzzNSF', 
                    'Sxx', 'Sxxglobal', 'SxxNSF'. Default None plots all available.
        interpolation: Interpolation method for imshow (default 'lanczos')
        output_suffix: Suffix to append to output filenames (default '')
    
    Example:
        SSSF_plot_from_file('SSSF_hhl', 'hhl', Hr=4, Lr=4, vmin=0, vmax=1, cmap='inferno')
    """
    # Default components if not specified
    if components is None:
        components = ['Szz', 'Szzglobal', 'SzzNSF', 'Sxx', 'Sxxglobal', 'SxxNSF']
    
    graph_func = get_hkl_graph_func(hkl)
    
    for comp in components:
        filepath = os.path.join(folder, comp + '.txt')
        if os.path.exists(filepath):
            data = np.loadtxt(filepath)
            # Use the custom plotting helper with additional options
            _SSSF_plot_helper(data, folder + '/' + comp + output_suffix, hkl, Hr, Lr, 
                             vmin, vmax, cmap, interpolation)
            print(f"Plotted {comp} from {filepath}")
        else:
            print(f"File not found: {filepath}")


def _SSSF_plot_helper(d1, filename, hkl, Hr, Lr, vmin, vmax, cmap, interpolation):
    """
    Helper function for plotting SSSF data with custom colormap settings.
    """
    # Plot the data
    if np.isnan(vmin) or np.isnan(vmax):
        plt.imshow(d1, interpolation=interpolation, origin='lower', 
                   extent=[-Hr, Hr, -Lr, Lr], aspect='auto', cmap=cmap)
    else:
        plt.imshow(d1, interpolation=interpolation, origin='lower', 
                   extent=[-Hr, Hr, -Lr, Lr], aspect='auto', cmap=cmap,
                   vmin=vmin, vmax=vmax)
    plt.colorbar()
    
    # Add HKL-specific BZ boundaries and labels
    if hkl == "hhl":
        Gamms = np.array([[0,0],[1,1],[-1,1],[1,-1],[-1,-1],[2,0],[0,2],[-2,0],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
        Ls = np.array([[0.5,0.5]])
        Xs = np.array([[0,1]])
        Us = np.array([[0.25,1]])
        Ks = np.array([[0.75,0]])
        Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])
        plot_BZ_hhl(Gamms[0], Boundary, 'w--')
        plt.scatter(Gamms[0,0], Gamms[0,1], zorder=6)
        plt.scatter(Ls[:,0], Ls[:,1], zorder=6)
        plt.scatter(Xs[:, 0], Xs[:, 1], zorder=6)
        plt.scatter(Ks[:, 0], Ks[:, 1], zorder=6)
        plt.scatter(Us[:, 0], Us[:, 1], zorder=6)
        plot_text(Gamms, r'$\Gamma$')
        plot_text(Ls, r'$L$')
        plot_text(Xs, r'$X$')
        plot_text(Us, r'$U$')
        plot_text(Ks, r'$K$')
        plt.ylabel(r'$(0,0,L)$')
        plt.xlabel(r'$(H,-H,0)$')
    elif hkl == "hhknk":
        Gamms = np.array([[0,0],[1,1],[1,-1],[-1,1],[-1,-1],[2,0],[-2,0],[0,2],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
        Xs = np.array([[0.5,0.5]])
        Ws = np.array([[0.75,-0.25]])
        Ks = np.array([[0.75,0]])
        Boundary = np.array([[0.75, -0.25],[0.25,-0.75],[-0.25,-0.75],[-0.75,-0.25],[-0.75,0.25],[-0.25,0.75],[0.25,0.75],[0.75,0.25]])
        plt.scatter(Gamms[0,0], Gamms[0,1], zorder=6)
        plt.scatter(Xs[:,0], Xs[:,1], zorder=6)
        plt.scatter(Ks[:,0], Ks[:,1], zorder=6)
        plt.scatter(Ws[:, 0], Ws[:, 1], zorder=6)
        plot_BZ_hkk(Gamms[0], Boundary, 'w--')
        plot_text(Gamms, r'$\Gamma$')
        plot_text(Xs, r'$X$')
        plot_text(Ws, r'$W$')
        plot_text(Ks, r'$K$')
        plt.ylabel(r'$(K,-K,0)$')
        plt.xlabel(r'$(H,H,0)$')
    elif hkl == "hkk":
        Gamms = np.array([[0,0],[1,1],[1,-1],[-1,1],[-1,-1],[2,0],[-2,0],[0,2],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
        Xs = np.array([[0.5,0.5]])
        Ws = np.array([[0.75,-0.25]])
        Ks = np.array([[0.75,0]])
        Boundary = np.array([[0.75, -0.25],[0.25,-0.75],[-0.25,-0.75],[-0.75,-0.25],[-0.75,0.25],[-0.25,0.75],[0.25,0.75],[0.75,0.25]])
        plt.scatter(Gamms[0,0], Gamms[0,1], zorder=6)
        plt.scatter(Xs[:,0], Xs[:,1], zorder=6)
        plt.scatter(Ks[:,0], Ks[:,1], zorder=6)
        plt.scatter(Ws[:, 0], Ws[:, 1], zorder=6)
        plot_BZ_hkk(Gamms[0], Boundary, 'w--')
        plot_text(Gamms, r'$\Gamma$')
        plot_text(Xs, r'$X$')
        plot_text(Ws, r'$W$')
        plot_text(Ks, r'$K$')
        plt.ylabel(r'$(K,-K,0)$')
        plt.xlabel(r'$(H,H,0)$')
    elif hkl == "hk0":
        Gamms = np.array([[0,0],[2,0],[0,2],[-2,0],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
        Xs = np.array([[1, 0]])
        Ks = np.array([[1,1]])*0.375/0.5
        Ws = np.array([[1,0.5]])
        Boundary = np.array([[1, 0.5], [0.5,1], [-0.5,1], [-1,0.5],[-1,-0.5],[-0.5,-1],[0.5,-1],[1,-0.5]])
        plot_BZ(Gamms[0], Boundary, 'w--')
        plt.ylabel(r'$(0,K,0)$')
        plt.xlabel(r'$(H,0,0)$')
    elif hkl == "hh2k":
        Gamms = np.array([[0,0]])
        Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])
        plot_BZ(Gamms[0], Boundary, 'w--')
        plt.ylabel(r'$(K,K,-2K)$')
        plt.xlabel(r'$(H,-H,0)$')
    elif hkl == "hnhl":
        Gamms = np.array([[0,0]])
        Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])
        plot_BZ(Gamms[0], Boundary, 'w--')
        plt.ylabel(r'$(0,0, L)$')
        plt.xlabel(r'$(H,-H,0)$')
    
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()


def quantum_fisher_information(temp, filename, tosave):
    """Compute quantum Fisher information from saved DSSF data.

    Loads a DSSF file, applies the thermal spectral weight function,
    integrates over frequency, and plots the result.

    Args:
        temp: Temperature (0 for zero-T, >0 for finite-T).
        filename: Path to saved DSSF data file.
        tosave: Output filename for the result.
    """
    D = np.loadtxt(filename)
    size = int(np.sqrt(D.shape[0]))
    omega = np.linspace(0, 10, D.shape[1])
    if not temp == 0:
        beta = 1/(temp)
        print(beta)
        factor1 = 4*np.tanh(omega*beta/2)
        factor2 = 1-np.exp(-beta*omega)
        toint = contract('w, w, kw->kw',factor1, factor2, D)/(2*np.pi)/3
        results = np.trapezoid(toint, omega,axis=1)

        results = results.reshape((size, size))
        np.savetxt(tosave, results)
    else:
        results = np.trapezoid(D, omega,axis=1)
        results = 4 * results.reshape((size,size))/(2*np.pi)/3
    plt.imshow(results, extent=[-2.5,2.5,-2.5,2.5], origin='lower')
    plt.colorbar()
    plt.show()


def quantum_fisher_information_K(D, temp):
    size = int(np.sqrt(D.shape[0]))
    omega = np.linspace(0, 20, D.shape[1])
    if not temp == 0:
        beta = 1/(temp)
        # Handle large beta values to avoid overflow
        beta_omega = beta * omega
        
        # Use numerically stable computation for tanh
        # For large x, tanh(x) ≈ 1, so we clip the values
        tanh_arg = np.clip(omega * beta / 2, -20, 20)
        factor1 = 4 * np.tanh(tanh_arg)
        
        # For large beta*omega, exp(-beta*omega) ≈ 0, so 1-exp(-beta*omega) ≈ 1
        # Use expm1 for better numerical stability: expm1(x) = exp(x) - 1
        exp_arg = np.clip(-beta_omega, -700, 0)  # Prevent underflow/overflow
        factor2 = -np.expm1(exp_arg)  # This is 1 - exp(-beta*omega)
        
        toint = contract('w, w, kw->kw',factor1, factor2, D)/(2*np.pi)
        results = np.trapezoid(toint, omega,axis=1)
    else:
        results = np.trapezoid(D, omega,axis=1)
        results = 4 * results.reshape((size,size))/(2*np.pi)
    return results



def deltas_beta(Ek, Eq, omega, beta, tol):
    """Bose-factor-weighted spectral function for finite-temperature DSSF.

    Computes the four thermal occupation channels (particle–particle,
    particle–hole, hole–particle, hole–hole) broadened by Lorentzian
    (Cauchy) peaks of width *tol*.

    Args:
        Ek: Spinon energies at K-points, shape (nK, nBands).
        Eq: Spinon energies at Q-points, shape (nK, nBands).
        omega: Frequency grid, 1-D array.
        beta: Inverse temperature 1/T.
        tol: Lorentzian broadening half-width.

    Returns:
        ndarray of shape (nK, nOmega, nBands, nBands) with the
        thermally weighted spectral weight.
    """
    size = Ek.shape[1]
    omsize = len(omega)
    Ekenlarged = contract('ik,j,w->iwkj', Ek, np.ones(size),np.ones(omsize))
    Eqenlarged = contract('ik,j,w->iwjk', Eq, np.ones(size),np.ones(omsize))
    omegaenlarged = contract('i, w, j, k->iwjk', np.ones(len(Ek)), omega, np.ones(size), np.ones(size))
    A = contract('ia, ib, iwab->iwab', 1 + bose(beta, Ek), 1 + bose(beta, Eq),
                 cauchy(omegaenlarged - Ekenlarged - Eqenlarged, tol))
    B = contract('ia, ib, iwab->iwab', 1 + bose(beta, Ek), bose(beta, Eq), cauchy(omegaenlarged - Ekenlarged + Eqenlarged, tol))
    C = contract('ia, ib, iwab->iwab', bose(beta, Ek), 1 + bose(beta, Eq), cauchy(omegaenlarged + Ekenlarged - Eqenlarged, tol))
    D = contract('ia, ib, iwab->iwab', bose(beta, Ek), bose(beta, Eq), cauchy(omegaenlarged + Ekenlarged + Eqenlarged, tol))
    return A + B + C + D

def SSSF_finite_temp_factor(Ek, Eq, beta):
    """Finite-temperature Bose occupation factors for equal-time (SSSF) correlators.

    Sums the four thermal channels without frequency dependence, giving
    the static (equal-time) thermal weight matrix.

    Args:
        Ek: Spinon energies at K-points, shape (nK, nBands).
        Eq: Spinon energies at Q-points, shape (nK, nBands).
        beta: Inverse temperature 1/T.

    Returns:
        ndarray of shape (nK, nBands, nBands).
    """
    size = Ek.shape[1]
    A = contract('ia, ib->iab', 1 + bose(beta, Ek), 1 + bose(beta, Eq))
    B = contract('ia, ib->iab', 1 + bose(beta, Ek), bose(beta, Eq))
    C = contract('ia, ib->iab', bose(beta, Ek), 1 + bose(beta, Eq))
    D = contract('ia, ib->iab', bose(beta, Ek), bose(beta, Eq))
    return A + B + C + D

def deltas(Ek, Eq, omega, tol):
    """Zero-temperature spectral delta functions (Lorentzian broadened).

    Returns δ(ω − E_k − E_q) broadened into a Cauchy/Lorentzian of
    half-width *tol*, capturing the two-spinon creation channel at T = 0.

    Args:
        Ek: Spinon energies at K-points, shape (nK, nBands).
        Eq: Spinon energies at Q-points, shape (nK, nBands).
        omega: Frequency grid, 1-D array.
        tol: Lorentzian broadening half-width.

    Returns:
        ndarray of shape (nK, nOmega, nBands, nBands).
    """
    size = Ek.shape[1]
    omsize = len(omega)
    Ekenlarged = contract('ik,j,w->iwkj', Ek, np.ones(size),np.ones(omsize))
    Eqenlarged = contract('ik,j,w->iwjk', Eq, np.ones(size),np.ones(omsize))
    omegaenlarged = contract('i, w, j, k->iwjk', np.ones(len(Ek)), omega, np.ones(size), np.ones(size))
    A = cauchy(omegaenlarged-Ekenlarged-Eqenlarged, tol)
    return A

def deltas_pairing(Ek, omega, tol):
    """Pairing-channel spectral function.

    Computes δ(ω − 2E_k), the spectral weight for pair creation at
    twice the single-spinon energy, broadened by a Lorentzian.

    Args:
        Ek: Spinon energies, shape (nK, nBands).
        omega: Frequency grid, 1-D array.
        tol: Lorentzian broadening half-width.

    Returns:
        ndarray of shape (nK, nOmega, nBands).
    """
    size = Ek.shape[1]
    omsize = len(omega)
    Ekenlarged = contract('ik,w->iwk', 2*Ek, np.ones(omsize))
    omegaenlarged = contract('i, w, k->iwk', np.ones(len(Ek)), omega, np.ones(size))
    A = cauchy(omegaenlarged-Ekenlarged, tol)
    return A

# region DSSF

def Spm_Spp_omega(Ks, Qs, q, omega, tol, pyp0, beta=0):
    """Compute S+-(q,ω) and S++(q,ω) dynamic correlators.

    Evaluates the transverse spin–spin correlators in the frequency domain
    using the spinon Green's functions and sublattice form factors.
    Supports both zero- and finite-temperature via *beta*.

    Args:
        Ks: K-point array, shape (nK, 3).
        Qs: Q-point array (Ks − q), shape (nK, 3).
        q: Scattering wavevector, shape (3,).
        omega: Frequency grid, 1-D array.
        tol: Lorentzian broadening half-width.
        pyp0: Solved piFluxSolver instance.
        beta: Inverse temperature (0 for T = 0, default 0).

    Returns:
        (Spm, Spp): Each of shape (nOmega, nK, 4, 4).
    """
    greenpK, tempE, A_pi_rs_rsp_here, A_pi_rs_rsp_pp_here, unitcell = pyp0.green_pi_branch_reduced(Ks, True)
    greenpQ, tempQ, A_pi_rs_rsp_here, A_pi_rs_rsp_pp_here, unitcell = pyp0.green_pi_branch_reduced(Qs, True)

    if pyp0.Jpmpm ==0:
        size = int(tempE.shape[1]/2)
    else:
        size = int(tempE.shape[1]/4)

    Kreal = Ks-q/2
    if beta == 0:
        deltapm = deltas(tempE, tempQ, omega, tol)
    else:
        deltapm = deltas_beta(tempE, tempQ, omega, 1/beta, tol)

    ffact = contract('ik, jlk->ijl', Kreal, NNminus)
    ffactpm = np.exp(1j * ffact)
    ffact = contract('ik, jlk->ijl', Kreal, NNplus)
    ffactpp = np.exp(1j * ffact)
    Spm = contract('ioab, ipyx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, 0:size], greenpQ[:, :, size:2*size, size:2*size],
                   deltapm, A_pi_rs_rsp_here, unitcell, unitcell,
                   ffactpm) / size**2 / 4

    Spp = contract('ioay, ipbx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, size:2*size], greenpQ[:, :, 0:size, size:2*size],
                   deltapm, A_pi_rs_rsp_pp_here, unitcell, unitcell,
                   ffactpp) / size**2 / 4
    if not pyp0.Jpmpm == 0:
        SppA = contract('ioab, ipyx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, 2*size:3*size],
                       greenpQ[:, :, 3*size:4*size, size:2*size],
                       deltapm, A_pi_rs_rsp_pp_here, unitcell, unitcell,
                       ffactpm) / size**2 / 4
        Spp = Spp + SppA
    return Spm, Spp

def DSSF_core(q, omega, pyp0, tol):
    """Compute the Dynamic Spin Structure Factor at a single q-point.

    Returns local and global (polarisation-projected) Szz and Sxx
    channels as functions of frequency.

    Args:
        q: Scattering wavevector, shape (3,).
        omega: Frequency grid, 1-D array.
        pyp0: Solved piFluxSolver instance.
        tol: Lorentzian broadening half-width.

    Returns:
        (Szz, Sglobalzz, Sxx, Sglobalxx): Each 1-D arrays over omega.
    """
    Ks = pyp0.pts
    Qs = Ks - q
    Spm, Spp = Spm_Spp_omega(Ks, Qs, q, omega, tol, pyp0)

    Szz = (np.real(Spm) + np.real(Spp)) / 2
    Sxx = (np.real(Spm) - np.real(Spp)) / 2

    Sglobalzz = contract('wijk,jk, i->w', Szz, g(q), pyp0.weights)
    Szz = contract('wijk, i->w', Szz, pyp0.weights)

    Sglobalxx = contract('wijk,jk, i->w', Sxx, g(q), pyp0.weights)
    Sxx = contract('wijk, i->w', Sxx, pyp0.weights)
    return Szz, Sglobalzz, Sxx, Sglobalxx

def DSSF_int(qs, omega, pyp0, tol, dV=None):
    """
    Integrate Dynamic Structure Factor over q-points.
    
    Parameters:
    -----------
    qs : ndarray
        q-points with shape (H, K, L, 3) where the last dimension contains the coordinates
    omega : ndarray
        Frequency points
    pyp0 : object
        Pyrochlore solver object
    tol : float
        Tolerance for calculations
    dV : float or ndarray, optional
        Volume element for integration, can be scalar or array matching qs shape
        
    Returns:
    --------
    Szz_int, Sglobalzz_int, Sxx_int, Sglobalxx_int : ndarray
        Integrated structure factors as functions of omega
    """
    # Reshape qs to a 2D array for processing
    original_shape = qs.shape[:-1]
    n_points = np.prod(original_shape)
    qs_flat = qs.reshape(n_points, 3)
    
    # Initialize results for integration
    Szz_int = np.zeros(len(omega), dtype=np.float64)
    Sglobalzz_int = np.zeros(len(omega), dtype=np.float64)
    Sxx_int = np.zeros(len(omega), dtype=np.float64)
    Sglobalxx_int = np.zeros(len(omega), dtype=np.float64)
    
        
    # Calculate and integrate DSF over all q-points
    print(f"Starting integration over {n_points} q-points")
    
    # Calculate progress reporting intervals
    report_interval = max(1, n_points // 10)
    
    for i in range(n_points):
        Szz, Sglobalzz, Sxx, Sglobalxx = DSSF_core(qs_flat[i], omega, pyp0, tol)
        Szz_int += Szz * dV
        Sglobalzz_int += Sglobalzz * dV
        Sxx_int += Sxx * dV
        Sglobalxx_int += Sglobalxx * dV
        
        # Print progress periodically
        if i % report_interval == 0 or i == n_points - 1:
            progress = (i + 1) / n_points * 100
            print(f"Integration progress: {progress:.1f}% ({i+1}/{n_points})")
    return Szz_int, Sglobalzz_int, Sxx_int, Sglobalxx_int

def graph_DSSF(pyp0, E, K, tol, rank, size):
    """MPI-parallel DSSF computation over a k-path.

    Distributes q-points in *K* across MPI ranks, computes DSSF_core
    at each point, and gathers results on rank 0.

    Args:
        pyp0: Solved piFluxSolver instance.
        E: Frequency grid (omega), 1-D array.
        K: Array of q-points along the k-path, shape (nQ, 3).
        tol: Lorentzian broadening half-width.
        rank: MPI rank of the current process.
        size: Total number of MPI processes.

    Returns:
        (Szz, Sglobalzz, Sxx, Sglobalxx): Each shape (nQ, nOmega) on
        rank 0, None on other ranks.
    """
    comm = MPI.COMM_WORLD
    n = len(K) / size

    left = int(rank * n)
    right = int((rank + 1) * n)

    currsize = right - left

    sendtemp = np.zeros((currsize, len(E)), dtype=np.float64)
    sendtemp1 = np.zeros((currsize, len(E)), dtype=np.float64)
    sendtemp2 = np.zeros((currsize, len(E)), dtype=np.float64)
    sendtemp3 = np.zeros((currsize, len(E)), dtype=np.float64)

    currK = K[left:right]

    rectemp = None
    rectemp1 = None
    rectemp2 = None
    rectemp3 = None

    if rank == 0:
        rectemp = np.zeros((len(K), len(E)), dtype=np.float64)
        rectemp1 = np.zeros((len(K), len(E)), dtype=np.float64)
        rectemp2 = np.zeros((len(K), len(E)), dtype=np.float64)
        rectemp3 = np.zeros((len(K), len(E)), dtype=np.float64)

    for i in range(currsize):
        sendtemp[i], sendtemp1[i], sendtemp2[i], sendtemp3[i] = DSSF_core(currK[i], E, pyp0, tol)

    sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
    sendcounts1 = np.array(comm.gather(sendtemp1.shape[0] * sendtemp1.shape[1], 0))
    sendcounts2 = np.array(comm.gather(sendtemp2.shape[0] * sendtemp2.shape[1], 0))
    sendcounts3 = np.array(comm.gather(sendtemp3.shape[0] * sendtemp3.shape[1], 0))

    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    comm.Gatherv(sendbuf=sendtemp1, recvbuf=(rectemp1, sendcounts1), root=0)
    comm.Gatherv(sendbuf=sendtemp2, recvbuf=(rectemp2, sendcounts2), root=0)
    comm.Gatherv(sendbuf=sendtemp3, recvbuf=(rectemp3, sendcounts3), root=0)

    return rectemp, rectemp1, rectemp2, rectemp3

def TWOSPINON_core_dumb(E, Jpm, h, hn, flux, BZres, tol, Jpmpm=0):
    """Two-spinon density of states via self-convolution.

    Constructs a piFluxSolver for the given parameters, computes the
    single-spinon DOS as broadened delta functions, then convolves it
    with itself to obtain the two-spinon joint DOS.

    Args:
        E: Energy grid, 1-D array.
        Jpm: Transverse exchange coupling.
        h: Magnetic field magnitude.
        hn: Field direction unit vector.
        flux: Gauge flux configuration, array of length 4.
        BZres: Brillouin-zone resolution.
        tol: Lorentzian broadening half-width.
        Jpmpm: Bond-dependent exchange (default 0).

    Returns:
        Normalised self-convolved DOS, 1-D array of length 2*len(E)−1.
    """
    pyp0 = pycon.piFluxSolver(-2*Jpm-2*Jpmpm,1,-2*Jpm+2*Jpmpm,h=h,n=hn,flux=flux,BZres=BZres)
    pyp0.solvemeanfield()
    Ks = pyp0.pts
    Ek = pyp0.E_pi_reduced(Ks)
    size = Ek.shape[1]
    omsize = len(E)
    Ekenlarged = contract('ik,w->iwk', Ek, np.ones(omsize))
    omegaenlarged = contract('i, w, k->iwk', np.ones(len(Ek)), E, np.ones(size))
    A = contract('iwk->w',cauchy(omegaenlarged-Ekenlarged, tol))
    A = np.convolve(A, A)
    A = A/np.linalg.norm(A)
    return A
def graph_2S_rho_dumb(E, Jpm, h, hn, flux, BZres, tol, rank, size):
    """MPI-parallel two-spinon DOS over a parameter scan.

    Scans over either *Jpm* or *h* (whichever is an array) and
    gathers the two-spinon DOS results on rank 0.

    Args:
        E: Energy grid, 1-D array.
        Jpm: Transverse exchange; scalar or 1-D array for scanning.
        h: Field magnitudes; scalar or 1-D array for scanning.
        hn: Field direction unit vector.
        flux: Gauge flux configuration.
        BZres: Brillouin-zone resolution.
        tol: Lorentzian broadening half-width.
        rank: MPI rank.
        size: Total MPI processes.

    Returns:
        2-D array of DOS on rank 0, None on other ranks.
    """
    comm = MPI.COMM_WORLD
    if isinstance(Jpm, np.ndarray):
        n = len(Jpm) / size

        left = int(rank * n)
        right = int((rank + 1) * n)

        currsize = right - left
        sendtemp = np.zeros((currsize, len(E)), dtype=np.float64)
        currK = Jpm[left:right]
        rectemp = None
        if rank == 0:
            rectemp = np.zeros((len(Jpm), len(E)), dtype=np.float64)
        for i in range(currsize):
            print(currK[i])
            sendtemp[i] = TWOSPINON_core_dumb(E, currK[i], h, hn, flux, BZres, tol)
        sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
        comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
        return rectemp
    else:
        n = len(h) / size

        left = int(rank * n)
        right = int((rank + 1) * n)

        currsize = right - left
        sendtemp = np.zeros((currsize, len(E)), dtype=np.float64)
        currK = h[left:right]
        rectemp = None
        if rank == 0:
            rectemp = np.zeros((len(h), len(E)), dtype=np.float64)
        for i in range(currsize):
            print(currK[i])
            sendtemp[i] = TWOSPINON_core_dumb(E, Jpm, currK[i], hn, flux, BZres, tol)
        sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
        comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
        return rectemp


def graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol, Jpmpm=0):
    """MPI-parallel two-spinon DOS with automatic flux switching.

    Scans over field values *h*, choosing π-flux or 0-flux depending
    on the coupling Jpm and a direction-dependent crossover threshold.

    Args:
        E: Energy grid, 1-D array.
        Jpm: Transverse exchange coupling.
        h: Array of field magnitudes to scan.
        hn: Field direction unit vector.
        BZres: Brillouin-zone resolution.
        rank: MPI rank.
        size: Total MPI processes.
        tol: Lorentzian broadening half-width.
        Jpmpm: Bond-dependent exchange (default 0).

    Returns:
        2-D array (nH, 2*len(E)−1) on rank 0, None on other ranks.
    """
    comm = MPI.COMM_WORLD
    n = len(h) / size

    if Jpm == -0.03:
        if (hn==h111).all():
            change = 0.33
        elif (hn==h001).all():
            change = 0.17
        else:
            change = 0.2
    else:
        change = 0

    left = int(rank * n)
    right = int((rank + 1) * n)

    currsize = right - left
    sendtemp = np.zeros((currsize, 2*len(E)-1), dtype=np.float64)
    currK = h[left:right]
    rectemp = None
    if rank == 0:
        rectemp = np.zeros((len(h), 2*len(E)-1), dtype=np.float64)
    for i in range(currsize):
        flux = np.ones(4) * np.pi
        sendtemp[i] = TWOSPINON_core_dumb(E, Jpm, currK[i], hn, flux, BZres, tol, Jpmpm)
    sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    return rectemp


def graph_2S_rho_111_a(E, Jpm, h, hn, BZres, rank, size, tol):
    """MPI-parallel two-spinon DOS variant for [111] Jpm scanning.

    Scans over Jpm values with a crossover at Jpm = −0.02 between
    zero-flux and π-flux ansätze.

    Args:
        E: Energy grid, 1-D array.
        Jpm: Array of Jpm values to scan.
        h: Field magnitude (scalar).
        hn: Field direction unit vector.
        BZres: Brillouin-zone resolution.
        rank: MPI rank.
        size: Total MPI processes.
        tol: Lorentzian broadening half-width.

    Returns:
        2-D array (nJpm, len(E)) on rank 0, None on other ranks.
    """
    comm = MPI.COMM_WORLD
    n = len(Jpm) / size

    left = int(rank * n)
    right = int((rank + 1) * n)

    currsize = right - left
    sendtemp = np.zeros((currsize, len(E)), dtype=np.float64)
    currK = Jpm[left:right]
    rectemp = None
    if rank == 0:
        rectemp = np.zeros((len(Jpm), len(E)), dtype=np.float64)
    for i in range(currsize):
        if currK[i] > -0.02:
            flux = np.zeros(4)
        else:
            flux = np.ones(4) * np.pi
        sendtemp[i] = TWOSPINON_core_dumb(E, currK[i], h, hn, flux, BZres, tol)
    sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    return rectemp

def DSSF_core_pedantic(q, omega, pyp0, tol, beta=0):
    """Compute DSSF at a single q-point with sublattice-resolved output.

    Unlike DSSF_core, this returns the full 4×4 sublattice matrix
    for each frequency, enabling sublattice-decomposed analysis.

    Args:
        q: Scattering wavevector, shape (3,).
        omega: Frequency grid, 1-D array.
        pyp0: Solved piFluxSolver instance.
        tol: Lorentzian broadening half-width.
        beta: Inverse temperature (0 for T = 0, default 0).

    Returns:
        (Szz, Sglobalzz, Sxx, Sglobalxx): Each of shape
        (nOmega, 4, 4).
    """
    Ks = pyp0.pts
    Ks = contract('ia,ak->ik', Ks, BasisBZA)
    Qs = Ks - q
    Spm, Spp = Spm_Spp_omega(Ks, Qs, q, omega, tol, pyp0, beta)

    Szz = (np.real(Spm) + np.real(Spp))
    Sxx = (np.real(Spm) - np.real(Spp))

    Sglobalzz = contract('wijk,jk, i->wjk', Szz, g(q), pyp0.weights)
    Szz = contract('wijk, i->wjk', Szz, pyp0.weights)

    Sglobalxx = contract('wijk,jk, i->wjk', Sxx, gx(q), pyp0.weights)
    Sxx = contract('wijk, i->wjk', Sxx, pyp0.weights)
    return Szz, Sglobalzz, Sxx, Sglobalxx

def graph_DSSF_pedantic(pyp0, E, K, tol, rank, size, beta=0):
    """MPI-parallel sublattice-resolved DSSF computation.

    Same scatter–gather pattern as graph_DSSF but retains the 4×4
    sublattice structure in each output array.

    Args:
        pyp0: Solved piFluxSolver instance.
        E: Frequency grid (omega), 1-D array.
        K: Array of q-points, shape (nQ, 3).
        tol: Lorentzian broadening half-width.
        rank: MPI rank.
        size: Total MPI processes.
        beta: Inverse temperature (default 0).

    Returns:
        (Szz, Sglobalzz, Sxx, Sglobalxx): Each shape
        (nQ, nOmega, 4, 4) on rank 0, None on other ranks.
    """
    comm = MPI.COMM_WORLD
    n = len(K) / size

    left = int(rank * n)
    right = int((rank + 1) * n)

    currsize = right - left

    sendtemp = np.zeros((currsize, len(E), 4 ,4), dtype=np.float64)
    sendtemp1 = np.zeros((currsize, len(E), 4 ,4), dtype=np.float64)
    sendtemp2 = np.zeros((currsize, len(E), 4 ,4), dtype=np.float64)
    sendtemp3 = np.zeros((currsize, len(E), 4 ,4), dtype=np.float64)

    currK = K[left:right]

    rectemp = None
    rectemp1 = None
    rectemp2 = None
    rectemp3 = None

    if rank == 0:
        rectemp = np.zeros((len(K), len(E), 4 ,4), dtype=np.float64)
        rectemp1 = np.zeros((len(K), len(E), 4 ,4), dtype=np.float64)
        rectemp2 = np.zeros((len(K), len(E), 4 ,4), dtype=np.float64)
        rectemp3 = np.zeros((len(K), len(E), 4 ,4), dtype=np.float64)

    for i in range(currsize):
        sendtemp[i], sendtemp1[i], sendtemp2[i], sendtemp3[i] = DSSF_core_pedantic(currK[i], E, pyp0, tol, beta)

    sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1]*16, 0))
    sendcounts1 = np.array(comm.gather(sendtemp1.shape[0] * sendtemp1.shape[1]*16, 0))
    sendcounts2 = np.array(comm.gather(sendtemp2.shape[0] * sendtemp2.shape[1]*16, 0))
    sendcounts3 = np.array(comm.gather(sendtemp3.shape[0] * sendtemp3.shape[1]*16, 0))

    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    comm.Gatherv(sendbuf=sendtemp1, recvbuf=(rectemp1, sendcounts1), root=0)
    comm.Gatherv(sendbuf=sendtemp2, recvbuf=(rectemp2, sendcounts2), root=0)
    comm.Gatherv(sendbuf=sendtemp3, recvbuf=(rectemp3, sendcounts3), root=0)

    return rectemp, rectemp1, rectemp2, rectemp3


# endregion

# region SSSF

def SpmSpp(K, Q, q, pyp0, beta=0):
    """Dispatcher for zero- or finite-temperature S+- and S++ correlators.

    Args:
        K: K-point array, shape (nK, 3).
        Q: Q-point array, shape (nK, 3).
        q: Scattering wavevector, shape (3,).
        pyp0: Solved piFluxSolver instance.
        beta: Inverse temperature (0 → zero-T, default 0).

    Returns:
        (Spm, Spp) from the appropriate temperature routine.
    """
    if beta == 0:
        return SpmSpp_zerotemp(K,Q,q,pyp0)
    else:
        return SpmSpp_finite_temp(K,Q,q,pyp0, beta)

def SpmSpp_zerotemp(K, Q, q, pyp0):
    """Zero-temperature S+- and S++ equal-time correlators.

    Uses the single-particle Green's functions and sublattice form
    factors to compute the two transverse spin channels.

    Args:
        K: K-point array, shape (nK, 3).
        Q: Q-point array, shape (nK, 3).
        q: Scattering wavevector, shape (3,).
        pyp0: Solved piFluxSolver instance.

    Returns:
        (Spm, Spp): Each of shape (nK, 4, 4).
    """
    greenpK = pyp0.green_pi(K)
    greenpQ = pyp0.green_pi(Q)
    Kreal = contract('ij,jk->ik',K-q/2, BasisBZA)

    if pyp0.Jpmpm ==0:
        size = int(greenpK.shape[1]/2)
    else:
        size = int(greenpK.shape[1]/4)

    ffactpm = np.exp(1j * contract('ik, jlk->ijl', Kreal, NNminus))
    ffactpp = np.exp(1j * contract('ik, jlk->ijl', Kreal, NNplus))

    Spm = contract('iab, iyx, abjk, jax, kby, ijk->ijk', greenpK[:, 0:size, 0:size], greenpQ[:, size:2*size, size:2*size], pyp0.A_pi_rs_rsp_here,
                   piunitcell, piunitcell,
                   ffactpm)/size**2

    Spp = contract('iay, ibx, abjk, jax, kby, ijk->ijk', greenpK[:, 0:size, size:2*size], greenpQ[:, 0:size, size:2*size], pyp0.A_pi_rs_rsp_pp_here,
                   piunitcell, piunitcell,
                   ffactpp)/size**2
    if not pyp0.Jpmpm == 0:
        SppA = contract('iab, iyx, abjk, jax, kby, ijk->ijk', greenpK[:, 0:size, 2*size:3*size], greenpQ[:, 3*size:4*size, size:2*size], pyp0.A_pi_rs_rsp_pp_here,
                   piunitcell, piunitcell,
                   ffactpm)/size**2
        Spp = Spp + SppA
    return Spm, Spp

def SpmSpp_finite_temp(K, Q, q, pyp0, beta):
    """Finite-temperature S+- and S++ equal-time correlators.

    Includes Bose occupation factors at inverse temperature *beta*.

    Args:
        K: K-point array, shape (nK, 3).
        Q: Q-point array, shape (nK, 3).
        q: Scattering wavevector, shape (3,).
        pyp0: Solved piFluxSolver instance.
        beta: Inverse temperature 1/T.

    Returns:
        (Spm, Spp): Each of shape (nK, 4, 4), divided by 2π.
    """
    greenpK, tempE, A_pi_rs_rsp_here, A_pi_rs_rsp_pp_here, unitcell = pyp0.green_pi_branch_reduced(K, True)
    greenpQ, tempQ, A_pi_rs_rsp_here, A_pi_rs_rsp_pp_here, unitcell = pyp0.green_pi_branch_reduced(Q, True)

    if pyp0.Jpmpm ==0:
        size = int(tempE.shape[1]/2)
    else:
        size = int(tempE.shape[1]/4)

    Kreal = K-q/2
    deltapm = SSSF_finite_temp_factor(tempE, tempQ, beta)

    ffact = contract('ik, jlk->ijl', Kreal, NNminus)
    ffactpm = np.exp(1j * ffact)
    ffact = contract('ik, jlk->ijl', Kreal, NNplus)
    ffactpp = np.exp(1j * ffact)
    Spm = contract('ioab, ipyx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, 0:size], greenpQ[:, :, size:2*size, size:2*size],
                   deltapm, A_pi_rs_rsp_here, unitcell, unitcell,
                   ffactpm) / size**2

    Spp = contract('ioay, ipbx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, size:2*size], greenpQ[:, :, 0:size, size:2*size],
                   deltapm, A_pi_rs_rsp_pp_here, unitcell, unitcell,
                   ffactpp) / size**2
    if not pyp0.Jpmpm == 0:
        Spm = contract('ioab, ipyx, iwop, abjk, jax, kby, ijk->wijk', greenpK[:, :, 0:size, 2*size:3*size],
                       greenpQ[:, :, 3*size:4*size, size:2*size],
                       deltapm, A_pi_rs_rsp_pp_here, unitcell, unitcell,
                       ffactpm) / size**2
    return Spm/(2*np.pi), Spp/(2*np.pi)


def SSSF_core_pedantic(q, v, pyp0):
    """Compute SSSF at a single q-point with sublattice resolution.

    Returns full 4×4 sublattice matrices for local, global, and NSF
    channels of both Szz and Sxx.

    Args:
        q: Scattering wavevector in BZ coordinates, shape (3,).
        v: Neutron polarisation vector, shape (3,) or (nK, 3).
        pyp0: Solved piFluxSolver instance.

    Returns:
        (Szz, Szzglobal, SNSFzz, Sxx, Sxxglobal, SNSFxx):
        Sublattice matrices (4×4) and NSF scalars.
    """
    Ks = pyp0.pts
    Qs = Ks - q

    Spm, Spp = SpmSpp(Ks, Qs, q, pyp0)

    if pyp0.dominant == 0:
        Sxx = (np.real(Spm) + np.real(Spp)) / 2 / np.pi
        Szz = (np.real(Spm) - np.real(Spp)) / 2 / np.pi
    else:
        Szz = (np.real(Spm) + np.real(Spp)) / 2 / np.pi
        Sxx = (np.real(Spm) - np.real(Spp)) / 2 / np.pi

    qreal = contract('j,jk->k',q, BasisBZA)

    Szzglobal = contract('ijk, jk,i->jk', Szz, g(qreal), pyp0.weights)
    Sxxglobal = contract('ijk, jk,i->jk', Sxx, gx(qreal), pyp0.weights)
    SNSFzz= contract('ijk,jk,i->', Szz, gNSF(qreal, v), pyp0.weights)
    SNSFxx = contract('ijk,jk,i->', Sxx, gNSFx(qreal, v), pyp0.weights)
    Szz = contract('ijk,i->jk', Szz, pyp0.weights)
    Sxx = contract('ijk,i->jk', Sxx, pyp0.weights)

    return Szz, Szzglobal, SNSFzz, Sxx, Sxxglobal, SNSFxx

def graph_SSSF_pedantic(pyp0, K, v, rank, size):
    """MPI-parallel sublattice-resolved SSSF computation.

    Distributes q-points across MPI ranks, calls SSSF_core_pedantic,
    and gathers the 4×4 sublattice results on rank 0.

    Args:
        pyp0: Solved piFluxSolver instance.
        K: Array of q-points, shape (nQ, 3).
        v: Neutron polarisation direction.
        rank: MPI rank.
        size: Total MPI processes.

    Returns:
        Tuple of arrays on rank 0 (None on other ranks):
        (Szz, Szzglobal, SNSFzz, Sxx, Sxxglobal, SNSFxx).
    """
    comm = MPI.COMM_WORLD
    nK = len(K)
    nb = nK / size

    leftK = int(rank * nb)
    rightK = int((rank + 1) * nb)
    currsizeK = rightK - leftK

    currK = K[leftK:rightK, :]

    sendtemp = np.zeros((currsizeK,4,4), dtype=np.float64)
    sendtemp1 = np.zeros((currsizeK,4,4), dtype=np.float64)
    sendtemp2 = np.zeros((currsizeK,4,4), dtype=np.float64)
    sendtemp3 = np.zeros((currsizeK,4,4), dtype=np.float64)
    sendtemp4 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp5 = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    rectemp1 = None
    rectemp2 = None
    rectemp3 = None
    rectemp4 = None
    rectemp5 = None

    if rank == 0:
        rectemp = np.zeros((len(K),4,4), dtype=np.float64)
        rectemp1 = np.zeros((len(K),4,4), dtype=np.float64)
        rectemp2 = np.zeros((len(K),4,4), dtype=np.float64)
        rectemp3 = np.zeros((len(K),4,4), dtype=np.float64)
        rectemp4 = np.zeros(len(K), dtype=np.float64)
        rectemp5 = np.zeros(len(K), dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i], sendtemp1[i], sendtemp4[i], sendtemp2[i], sendtemp3[i],sendtemp5[i] = SSSF_core_pedantic(currK[i], v, pyp0)

    sendcounts = np.array(comm.gather(len(sendtemp)*16, 0))
    sendcounts1 = np.array(comm.gather(len(sendtemp1)*16, 0))
    sendcounts2 = np.array(comm.gather(len(sendtemp2)*16, 0))
    sendcounts3 = np.array(comm.gather(len(sendtemp3)*16, 0))
    sendcounts4 = np.array(comm.gather(len(sendtemp4), 0))
    sendcounts5 = np.array(comm.gather(len(sendtemp5), 0))

    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    comm.Gatherv(sendbuf=sendtemp1, recvbuf=(rectemp1, sendcounts1), root=0)
    comm.Gatherv(sendbuf=sendtemp2, recvbuf=(rectemp2, sendcounts2), root=0)
    comm.Gatherv(sendbuf=sendtemp3, recvbuf=(rectemp3, sendcounts3), root=0)
    comm.Gatherv(sendbuf=sendtemp4, recvbuf=(rectemp4, sendcounts4), root=0)
    comm.Gatherv(sendbuf=sendtemp5, recvbuf=(rectemp5, sendcounts5), root=0)

    return rectemp, rectemp1, rectemp4, rectemp2, rectemp3, rectemp5


def SSSF_core(q, v, pyp0):
    """Compute the Static Spin Structure Factor at a single q-point.

    Returns local, global (transverse-projected), longitudinal,
    and NSF channels for both Szz and Sxx.

    Args:
        q: Scattering wavevector in BZ coordinates, shape (3,).
        v: Neutron polarisation direction, shape (3,).
        pyp0: Solved piFluxSolver instance.

    Returns:
        (Szz, Sglobalzz, SglobalzzT, SNSFzz,
         Sxx, Sglobalxx, SglobalxxT, SNSFxx): Scalars.
    """
    Ks = pyp0.pts
    Qs = Ks - q

    if (v==0).all():
        v = np.array([-1,1,0])/np.sqrt(2)
    else:
        v = v/np.linalg.norm(v)

    Spm, Spp = SpmSpp(Ks, Qs, q, pyp0)

    print('Spm', contract('ijk,i->', Spm, pyp0.weights))

    if pyp0.dominant == 0:
        Sxx = (np.real(Spm) + np.real(Spp)) / 2
        Szz = (np.real(Spm) - np.real(Spp)) / 2
    else:
        Szz = (np.real(Spm) + np.real(Spp)) / 2
        Sxx = (np.real(Spm) - np.real(Spp)) / 2

    qreal = contract('j,jk->k',q, BasisBZA)
    G, TV = gTransverse(qreal)
    Sglobalzz = contract('ijk,jk,i->', Szz, G, pyp0.weights)
    SglobalzzT = contract('ijk,jk,i->', Szz, TV, pyp0.weights)
    SNSFzz = contract('ijk,jk,i->', Szz, gNSF(qreal, v), pyp0.weights)
    Szz = contract('ijk,i->', Szz, pyp0.weights)
    Sglobalxx = contract('ijk,jk,i->', Sxx, G, pyp0.weights)
    SglobalxxT = contract('ijk,jk,i->', Sxx, TV, pyp0.weights)
    SNSFxx = contract('ijk,jk,i->', Sxx, gNSF(qreal, v), pyp0.weights)
    Sxx = contract('ijk,i->', Sxx, pyp0.weights)
    return Szz, Sglobalzz, SglobalzzT, SNSFzz, Sxx, Sglobalxx, SglobalxxT, SNSFxx

def graph_SSSF(pyp0, K, V, rank, size):
    """MPI-parallel SSSF computation over a q-point grid.

    Distributes q-points across MPI ranks, calls SSSF_core at each,
    and gathers scalar results on rank 0.

    Args:
        pyp0: Solved piFluxSolver instance.
        K: Array of q-points, shape (nQ, 3).
        V: Neutron polarisation direction.
        rank: MPI rank.
        size: Total MPI processes.

    Returns:
        Tuple of 8 arrays on rank 0 (None on other ranks):
        (Szz, Sglobalzz, SglobalzzT, SNSFzz,
         Sxx, Sglobalxx, SglobalxxT, SNSFxx).
    """
    comm = MPI.COMM_WORLD
    nK = len(K)
    nb = nK / size

    leftK = int(rank * nb)
    rightK = int((rank + 1) * nb)
    currsizeK = rightK - leftK

    currK = K[leftK:rightK, :]

    sendtemp = np.zeros(currsizeK, dtype=np.float64)
    sendtemp1 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp2 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp3 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp4 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp5 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp6 = np.zeros(currsizeK, dtype=np.float64)
    sendtemp7 = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    rectemp1 = None
    rectemp2 = None
    rectemp3 = None
    rectemp4 = None
    rectemp5 = None
    rectemp6 = None
    rectemp7 = None

    if rank == 0:
        rectemp = np.zeros(len(K), dtype=np.float64)
        rectemp1 = np.zeros(len(K), dtype=np.float64)
        rectemp2 = np.zeros(len(K), dtype=np.float64)
        rectemp3 = np.zeros(len(K), dtype=np.float64)
        rectemp4 = np.zeros(len(K), dtype=np.float64)
        rectemp5 = np.zeros(len(K), dtype=np.float64)
        rectemp6 = np.zeros(len(K), dtype=np.float64)
        rectemp7 = np.zeros(len(K), dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i], sendtemp1[i], sendtemp2[i], sendtemp3[i], sendtemp4[i], sendtemp5[i], sendtemp6[i], sendtemp7[i] = SSSF_core(currK[i], V, pyp0)

    sendcounts = np.array(comm.gather(len(sendtemp), 0))
    sendcounts1 = np.array(comm.gather(len(sendtemp1), 0))
    sendcounts2 = np.array(comm.gather(len(sendtemp2), 0))
    sendcounts3 = np.array(comm.gather(len(sendtemp3), 0))
    sendcounts4 = np.array(comm.gather(len(sendtemp4), 0))
    sendcounts5 = np.array(comm.gather(len(sendtemp5), 0))
    sendcounts6 = np.array(comm.gather(len(sendtemp6), 0))
    sendcounts7 = np.array(comm.gather(len(sendtemp7), 0))

    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    comm.Gatherv(sendbuf=sendtemp1, recvbuf=(rectemp1, sendcounts1), root=0)
    comm.Gatherv(sendbuf=sendtemp2, recvbuf=(rectemp2, sendcounts2), root=0)
    comm.Gatherv(sendbuf=sendtemp3, recvbuf=(rectemp3, sendcounts3), root=0)
    comm.Gatherv(sendbuf=sendtemp4, recvbuf=(rectemp4, sendcounts4), root=0)
    comm.Gatherv(sendbuf=sendtemp5, recvbuf=(rectemp5, sendcounts5), root=0)
    comm.Gatherv(sendbuf=sendtemp6, recvbuf=(rectemp6, sendcounts6), root=0)
    comm.Gatherv(sendbuf=sendtemp7, recvbuf=(rectemp7, sendcounts7), root=0)

    return rectemp, rectemp1, rectemp2, rectemp3, rectemp4, rectemp5, rectemp6, rectemp7


# endregion

# region Graphing
def DSSFgraph(D, filename, A, B):
    """Plot DSSF as a colour-mapped image and save to PDF.

    Args:
        D: 2-D DSSF data array.
        filename: Output filename (without extension).
        A: Meshgrid for horizontal axis (k-path or Qx).
        B: Meshgrid for vertical axis (omega).
    """
    plt.imshow(D.T, interpolation="lanczos",origin='lower',extent =[A.min(), A.max(), B.min(), B.max()], aspect='auto')
    plt.ylabel(r'$\omega/J_{yy}$')
    plt.savefig(filename + ".pdf")
    plt.clf()

def DSSFgraph_pedantic(D, filename, A, B, lowedge, upedge):
    """Plot DSSF with two-spinon continuum boundaries and BZ labels.

    Overlays lower and upper continuum edges and marks high-symmetry
    points (Γ, X, W, K, L, U) with vertical dashed lines.

    Args:
        D: 2-D DSSF data array.
        filename: Output filename (without extension).
        A: k-path coordinate array.
        B: Frequency array.
        lowedge: Lower two-spinon continuum edge.
        upedge: Upper two-spinon continuum edge.
    """
    plt.imshow(D.T, interpolation="lanczos",origin='lower',extent =[A.min(), A.max(), B.min(), B.max()], aspect='auto')


    plt.plot(A, lowedge, 'b',zorder=8)
    plt.plot(A, upedge, 'b',zorder=8)

    plt.axvline(x=gGamma1, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gX, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gW, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gK, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gGamma2, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gL, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gU, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gW1, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gX1, color='w', label='axvline - full height', linestyle='dashed')
    plt.axvline(x=gGamma3, color='w', label='axvline - full height', linestyle='dashed')

    xlabpos = [gGamma1, gX, gW, gK, gGamma2, gL, gU, gW1, gX1, gGamma3]
    labels = [r'$\Gamma$', r'$X$', r'$W$', r'$K$', r'$\Gamma$', r'$L$', r'$U$', r'$W^\prime$', r'$X^\prime$', r'$\Gamma$']
    plt.xticks(xlabpos, labels)
    plt.xlim([0,gGamma3])

    plt.ylabel(r'$\omega/J_{yy}$')
    plt.savefig(filename + ".pdf")
    plt.clf()

def plot_line(A, B, color):
    """Plot a line segment between two 2-D points.

    Args:
        A: Start point, shape (2,).
        B: End point, shape (2,).
        color: Matplotlib colour/linestyle string.
    """
    temp = np.array([A,B]).T
    plt.plot(temp[0], temp[1], color,zorder=5)

def plot_text(A, text):
    r"""Annotate high-symmetry points on the current axes.

    Args:
        A: Array of point positions, shape (n, 2).
        text: Label string (e.g. r'$\Gamma$').
    """
    temp = A + 0.05*np.array([1,-1])
    plt.text(temp[0,0],temp[0,1],text)

def plot_BZ(offset, boundary, color='w--'):
    """Plot Brillouin zone boundary as a closed polygon with dashed lines.
    
    Args:
        offset: 2D offset to apply to the boundary vertices
        boundary: Nx2 array of boundary vertices
        color: matplotlib color/linestyle string (default 'w--' for white dashed)
    """
    B = boundary + offset
    n_vertices = len(B)
    for i in range(n_vertices):
        plot_line(B[i], B[(i + 1) % n_vertices], color)

def plot_BZ_hhl(offset, boundary, color):
    """Plot the HHL-plane Brillouin zone boundary (6-sided polygon).

    Args:
        offset: 2-D offset applied to boundary vertices.
        boundary: 6×2 array of boundary vertices.
        color: Matplotlib colour/linestyle string.
    """
    B = boundary+offset
    plot_line(B[0],B[1],color)
    plot_line(B[1],B[2],color)
    plot_line(B[2],B[3],color)
    plot_line(B[3],B[4],color)
    plot_line(B[4],B[5],color)
    plot_line(B[5],B[0],color)

def plot_BZ_hkk(offset, boundary, color):
    """Plot the HKK-plane Brillouin zone boundary (8-sided polygon).

    Args:
        offset: 2-D offset applied to boundary vertices.
        boundary: 8×2 array of boundary vertices.
        color: Matplotlib colour/linestyle string.
    """
    B = boundary+offset
    plot_line(B[0],B[1],color)
    plot_line(B[1],B[2],color)
    plot_line(B[2],B[3],color)
    plot_line(B[3],B[4],color)
    plot_line(B[4], B[5], color)
    plot_line(B[5], B[6], color)
    plot_line(B[6], B[7], color)
    plot_line(B[7], B[0], color)


def SSSFGraph_helper(d1, Hr, Lr, vmin, vmax):
    """Common SSSF imshow setup with optional colour limits.

    Displays a 2-D array as a Lanczos-interpolated image with a
    colour bar.  Called by all SSSFGraph* functions.

    Args:
        d1: 2-D data array.
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin: Minimum colour value (NaN for auto).
        vmax: Maximum colour value (NaN for auto).
    """
    if np.isnan(vmin) or np.isnan(vmax):
        plt.imshow(d1, interpolation="lanczos", origin='lower', extent=[-Hr, Hr, -Lr, Lr], aspect='auto')
    else:
        plt.imshow(d1, interpolation="lanczos", origin='lower', extent=[-Hr, Hr, -Lr, Lr], aspect='auto', vmin=vmin,
                   vmax=vmax)
    plt.colorbar()

def SSSFGraphHKK(d1, filename, Hr, Lr, vmin=np.nan, vmax=np.nan):
    """Plot SSSF in the HKK (or HH-KnK) plane with BZ annotations.

    Args:
        d1: 2-D SSSF data array.
        filename: Output filename (without extension).
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin, vmax: Colour limits (NaN for auto).
    """
    SSSFGraph_helper(d1, Hr, Lr, vmin, vmax)

    Gamms = np.array([[0,0],[1,1],[1,-1],[-1,1],[-1,-1],[2,0],[-2,0],[0,2],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])

    Xs = np.array([[0.5,0.5]])
    Ws = np.array([[0.75,-0.25]])
    Ks = np.array([[0.75,0]])

    plot_text(Gamms,r'$\Gamma$')
    plot_text(Xs,r'$X$')
    plot_text(Ws,r'$W$')
    plot_text(Ks,r'$K$')



    Boundary = np.array([[0.75, -0.25],[0.25,-0.75],[-0.25,-0.75],[-0.75,-0.25],[-0.75,0.25],[-0.25,0.75],[0.25,0.75],[0.75,0.25]])
    plt.scatter(Gamms[0,0],Gamms[0,1],zorder=6)
    plt.scatter(Xs[:,0], Xs[:,1],zorder=6)
    plt.scatter(Ks[:,0], Ks[:,1],zorder=6)
    plt.scatter(Ws[:, 0], Ws[:, 1],zorder=6)

    plot_BZ_hkk(Gamms[0], Boundary, 'w--')


    plt.ylabel(r'$(K,-K,0)$')
    plt.xlabel(r'$(H,H,0)$')
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()

def SSSFGraphHHL(d1, filename, Hr, Lr, vmin=np.nan, vmax=np.nan):
    """Plot SSSF in the HHL plane with BZ annotations.

    Args:
        d1: 2-D SSSF data array.
        filename: Output filename (without extension).
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin, vmax: Colour limits (NaN for auto).
    """
    SSSFGraph_helper(d1, Hr, Lr, vmin, vmax)

    Gamms = np.array([[0,0],[1,1],[-1,1],[1,-1],[-1,-1],[2,0],[0,2],[-2,0],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
    Ls = np.array([[0.5,0.5]])
    Xs = np.array([[0,1]])
    Us = np.array([[0.25,1]])
    Ks = np.array([[0.75,0]])


    Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])



    plot_BZ_hhl(Gamms[0], Boundary, 'w--')

    plt.scatter(Gamms[0,0], Gamms[0,1],zorder=6)
    plt.scatter(Ls[:,0], Ls[:,1],zorder=6)
    plt.scatter(Xs[:, 0], Xs[:, 1],zorder=6)
    plt.scatter(Ks[:, 0], Ks[:, 1],zorder=6)
    plt.scatter(Us[:, 0], Us[:, 1],zorder=6)
    plot_text(Gamms,r'$\Gamma$')
    plot_text(Ls,r'$L$')
    plot_text(Xs,r'$X$')
    plot_text(Us,r'$U$')
    plot_text(Ks,r'$K$')

    plt.ylabel(r'$(0,0,L)$')
    plt.xlabel(r'$(H,-H,0)$')
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()

def SSSFGraphHK0(d1, filename, Hr, Lr, vmin=np.nan, vmax=np.nan):
    """Plot SSSF in the HK0 plane with BZ annotations.

    Args:
        d1: 2-D SSSF data array.
        filename: Output filename (without extension).
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin, vmax: Colour limits (NaN for auto).
    """
    SSSFGraph_helper(d1, Hr, Lr, vmin, vmax)

    # High symmetry points for HK0 plane
    Gamms = np.array([[0,0],[2,0],[0,2],[-2,0],[0,-2],[2,2],[-2,2],[2,-2],[-2,-2]])
    Xs = np.array([[1, 0]])
    Ks = np.array([[1,1]])*0.375/0.5
    Ws = np.array([[1,0.5]])

    # BZ boundary for HK0 plane
    Boundary = np.array([[1, 0.5], [0.5,1], [-0.5,1], [-1,0.5],[-1,-0.5],[-0.5,-1],[0.5,-1],[1,-0.5]])

    # Plot BZ boundaries with dashed lines
    plot_BZ(Gamms[0], Boundary, 'w--')

    plt.ylabel(r'$(0,K,0)$')
    plt.xlabel(r'$(H,0,0)$')
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()


def SSSFGraphHH2K(d1, filename, Hr, Lr, vmin=np.nan, vmax=np.nan):
    """Plot SSSF in the HH2K plane with BZ annotations.

    Args:
        d1: 2-D SSSF data array.
        filename: Output filename (without extension).
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin, vmax: Colour limits (NaN for auto).
    """
    SSSFGraph_helper(d1, Hr, Lr, vmin, vmax)
    
    # BZ boundary for HH2K plane (similar to HHL but stretched)
    Gamms = np.array([[0,0]])
    Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])
    
    # Plot BZ boundaries with dashed lines
    plot_BZ(Gamms[0], Boundary, 'w--')
    
    plt.ylabel(r'$(K,K,-2K)$')
    plt.xlabel(r'$(H,-H,0)$')
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()

def SSSFGraphHnHL(d1, filename, Hr, Lr, vmin=np.nan, vmax=np.nan):
    """Plot SSSF in the H(-H)L plane with BZ annotations.

    Args:
        d1: 2-D SSSF data array.
        filename: Output filename (without extension).
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        vmin, vmax: Colour limits (NaN for auto).
    """
    SSSFGraph_helper(d1, Hr, Lr, vmin, vmax)
    
    # BZ boundary for HnHL plane (same as HHL plane)
    Gamms = np.array([[0,0]])
    Boundary = np.array([[0.25, 1],[-0.25,1],[-0.75,0],[-0.25,-1],[0.25,-1],[0.75,0]])
    
    # Plot BZ boundaries with dashed lines
    plot_BZ(Gamms[0], Boundary, 'w--')
    
    plt.ylabel(r'$(0,0, L)$')
    plt.xlabel(r'$(H,-H,0)$')
    plt.xlim([-Hr, Hr])
    plt.ylim([-Lr, Lr])
    plt.savefig(filename + ".pdf")
    plt.clf()


# Initialize the HKL graph functions lookup dictionary
# This must be done after the graph functions are defined
HKL_GRAPH_FUNCS.update({
    "hk0": SSSFGraphHK0,
    "hnhl": SSSFGraphHnHL,
    "hhl": SSSFGraphHHL,
    "hhknk": SSSFGraphHKK,
    "hh2k": SSSFGraphHH2K,
    "hkk": SSSFGraphHKK,
})


# endregion


# region SSSF DSSF Admin

def SSSF_Ks(K, Jxx, Jyy, Jzz, h, n, flux, BZres, filename):
    """Compute SSSF at user-supplied K-points and save results.

    Args:
        K: Array of q-points, shape (nQ, 3).
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()

    scatterPlane = q_scaplane(K)
    v = np.zeros(scatterPlane.shape)
    v[:, 0] = -scatterPlane[:, 1]
    v[:, 1] = scatterPlane[:, 0]

    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4, d5, d6, d7, d8 = graph_SSSF(py0s, K, v, rank, size)
    if rank == 0:
        f1 = filename + "Szz_local"
        f2 = filename + "Szz_global"
        f3 = filename + "Szz_globalT"
        f4 = filename + "Szz_NSF"
        f5 = filename + "Sxx_local"
        f6 = filename + "Sxx_global"
        f7 = filename + "Sxx_globalT"
        f8 = filename + "Sxx_NSF"
        np.savetxt(f1 + '.txt', d1)
        np.savetxt(f2 + '.txt', d2)
        np.savetxt(f3 + '.txt', d3)
        np.savetxt(f4 + '.txt', d4)
        np.savetxt(f5 + '.txt', d5)
        np.savetxt(f6 + '.txt', d6)
        np.savetxt(f7 + '.txt', d7)
        np.savetxt(f8 + '.txt', d8)

def pedantic_SSSF_graph_helper(graphMethod, d1, f1, Hr, Lr, dir):
    """Helper for sublattice-resolved SSSF plotting.

    Saves and plots each of the 16 sublattice components, plus
    direction-dependent polarised/unpolarised/kagome/triangular
    groupings.

    Args:
        graphMethod: Plotting function (e.g. SSSFGraphHHL).
        d1: Data array, shape (nKx, nKy, 4, 4).
        f1: Output directory/filename prefix.
        Hr: Horizontal extent (±Hr).
        Lr: Vertical extent (±Lr).
        dir: Field direction vector (determines grouping).
    """
    for i in range(4):
        for j in range(4):
            tempF = f1+str(i)+str(j)
            np.savetxt(tempF + '.txt', d1[:,:,i,j])
            graphMethod(d1[:,:,i,j], tempF, Hr, Lr)
    if (dir==h110).all():
        gp = d1[:,:,0,0] + d1[:,:,0,3] + d1[:,:,3,0] + d1[:,:,3,3] 
        gup = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,2,1] + d1[:,:,2,2]
        gcorre = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,1] + d1[:,:,3,2] + d1[:,:,1,3] + d1[:,:,2,3]
        np.savetxt(f1+"polarized.txt", gp)
        np.savetxt(f1+"unpolarized.txt", gup)
        np.savetxt(f1+"polar_unpolar.txt", gcorre)
        graphMethod(gp, f1+"polarized", Hr, Lr)
        graphMethod(gup, f1+"unpolarized", Hr, Lr)
        graphMethod(gcorre, f1+"polar_unpolar", Hr, Lr)
    elif (dir==h111).all():
        gKagome = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,1,3] + d1[:,:,2,1] + d1[:,:,3, 1] + d1[:,:,2,2] + d1[:,:,2,3] + d1[:,:,3,2] + d1[:,:,3,3]
        gTri = d1[:,:,0,0]
        gKagomeTri = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,0,3] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,0]
        np.savetxt(f1+"Kagome.txt", gKagome)
        np.savetxt(f1+"Triangular.txt", gTri)
        np.savetxt(f1+"Kagome-Tri.txt", gKagomeTri)
        graphMethod(gKagome, f1+"Kagome", Hr, Lr)
        graphMethod(gTri, f1+"Triangular", Hr, Lr)
        graphMethod(gKagomeTri, f1+"Kagome-Tri", Hr, Lr)
    else:
        gp = d1[:,:,0,0] + d1[:,:,0,3] + d1[:,:,3,0] + d1[:,:,3,3]
        gup = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,2,1] + d1[:,:,2,2]
        gcorre = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,1] + d1[:,:,3,2] + d1[:,:,1,3] + d1[:,:,2,3]
        np.savetxt(f1+"polarized.txt", gp)
        np.savetxt(f1+"unpolarized.txt", gup)
        np.savetxt(f1+"polar_unpolar.txt", gcorre)
        graphMethod(gp, f1+"polarized", Hr, Lr)
        graphMethod(gup, f1+"unpolarized", Hr, Lr)
        graphMethod(gcorre, f1+"polar_unpolar", Hr, Lr)

def SSSF_pedantic(nK, Jxx, Jyy, Jzz, h, n, flux, BZres, filename, hkl, *args, K=0, Hr=2.5, Lr=2.5, g=0, theta=0):
    """Full pipeline: solve mean field, compute sublattice-resolved SSSF, save & plot.

    Args:
        nK: Number of grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Magnetic field magnitude.
        n: Field direction unit vector.
        flux: Gauge flux configuration.
        BZres: Brillouin-zone resolution for the solver.
        filename: Output directory.
        hkl: Scattering plane string.
        *args: Extra arguments forwarded to piFluxSolver.
        K: Offset for the third coordinate (default 0).
        Hr, Lr: Horizontal/vertical plot extents.
        g: Unused (reserved).
        theta: Rotation angle parameter.
    """
    pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, *args, BZres=BZres, h=h, n=n, flux=flux, theta=theta)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    L = np.linspace(-Lr, Lr, nK)
    A, B = np.meshgrid(H, L)

    K = hkl_to_K(hkl, A, B, K)

    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d5, d3, d4, d6 = graph_SSSF_pedantic(py0s, K, n, rank, size)
    if rank == 0:
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        f1 = filename + "/Szz/"
        f2 = filename + "/Szzglobal/"
        f3 = filename + "/Sxx/"
        f4 = filename + "/Sxxglobal/"
        pathlib.Path(f1).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f2).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f3).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f4).mkdir(parents=True, exist_ok=True)

        d1 = d1.reshape((nK, nK, 4, 4))
        d2 = d2.reshape((nK, nK, 4, 4))
        d3 = d3.reshape((nK, nK, 4, 4))
        d4 = d4.reshape((nK, nK, 4, 4))
        d5 = d5.reshape((nK, nK))
        d6 = d6.reshape((nK, nK))

        Szz = contract('abjk->ab', d1)
        Szzglobal = contract('abjk->ab', d2)
        Sxx = contract('abjk->ab', d3)
        Sxxglobal = contract('abjk->ab', d4)

        # Get the appropriate graph function for this hkl plane
        graph_func = get_hkl_graph_func(hkl)

        # Save data files (common to all hkl types)
        np.savetxt(filename+'/Szz' + '.txt', Szz)
        np.savetxt(filename+'/Szzglobal' + '.txt', Szzglobal)
        np.savetxt(filename+'/SzzNSF' + '.txt', d5)
        np.savetxt(filename+'/Sxx' + '.txt', Sxx)
        np.savetxt(filename+'/Sxxglobal' + '.txt', Sxxglobal)
        np.savetxt(filename+'/SxxNSF' + '.txt', d6)

        # Generate graphs using the appropriate function
        graph_func(Szz, filename+'/Szz', Hr, Lr)
        graph_func(Szzglobal, filename + '/Szzglobal', Hr, Lr)
        graph_func(Sxx, filename + '/Sxx', Hr, Lr)
        graph_func(Sxxglobal, filename + '/Sxxglobal', Hr, Lr)
        graph_func(d5, filename + '/SzzNSF', Hr, Lr)
        graph_func(d6, filename + '/SxxNSF', Hr, Lr)
        pedantic_SSSF_graph_helper(graph_func, d1, f1, Hr, Lr, n)
        pedantic_SSSF_graph_helper(graph_func, d2, f2, Hr, Lr, n)
        pedantic_SSSF_graph_helper(graph_func, d3, f3, Hr, Lr, n)
        pedantic_SSSF_graph_helper(graph_func, d4, f4, Hr, Lr, n)

def SSSF_BZ(nK, Jxx, Jyy, Jzz, h, n, flux, BZres, filename, theta):
    """Compute SSSF on the solver's own BZ mesh and integrate.

    Unlike SSSF_pedantic, this uses pyp0.pts directly rather than a
    user-defined HKL grid and sums over all q to yield scalar S values.

    Args:
        nK: (unused, kept for API compatibility).
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Magnetic field magnitude.
        n: Field direction unit vector.
        flux: Gauge flux configuration.
        BZres: Brillouin-zone resolution.
        filename: Output directory.
        theta: Rotation angle parameter.
    """
    pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux, theta=theta)
    py0s.solvemeanfield()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d5, d3, d4, d6 = graph_SSSF_pedantic(py0s, py0s.pts, n, rank, size)
    if rank == 0:
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        f1 = filename + "/Szz/"
        f2 = filename + "/Szzglobal/"
        f3 = filename + "/Sxx/"
        f4 = filename + "/Sxxglobal/"
        pathlib.Path(f1).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f2).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f3).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f4).mkdir(parents=True, exist_ok=True)

        Szz = contract('ajk, a->', d1, py0s.weights)
        Sxx = contract('ajk, a->', d3, py0s.weights)
        Q_sum = contract('a->', py0s.weights)
        np.savetxt(filename+'/S' + '.txt', np.array([Szz, Sxx])/Q_sum)    

def SSSF_q_omega_beta(beta, nK, nE, Jxx, Jyy, Jzz, h, n, flux, BZres, filename, hkl, *args, K=0, Hr=2.5, Lr=2.5, g=0, theta=0):
    """Finite-temperature DSSF on a 2-D q-grid, integrated over sublattices.

    Solves mean field, computes the pedantic DSSF at finite *beta* on the
    specified HKL scattering plane, traces over sublattices, and saves.

    Args:
        beta: Inverse temperature.
        nK: Grid points per axis.
        nE: Number of energy grid points.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
        hkl: Scattering plane string.
        K: Third-coordinate offset (default 0).
        Hr, Lr: Plot extents.
        g: Unused.
        theta: Rotation angle.
    """
    pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, *args, BZres=BZres, h=h, n=n, flux=flux, theta=theta)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    L = np.linspace(-Lr, Lr, nK)
    A, B = np.meshgrid(H, L)

    K = hkl_to_K(hkl, A, B, K)

    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    e = np.linspace(0, 10, nE)
    tol = 1/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4 = graph_DSSF_pedantic(py0s, e, K, tol, rank, size, beta)

    if rank == 0:
        d1 = contract('ijkl->ij', d1)
        d2 = contract('ijkl->ij', d2)
        d3 = contract('ijkl->ij', d3)
        d4 = contract('ijkl->ij', d4)

        f1 = filename + "_Szz_local"
        f2 = filename + "_Szz_global"
        f3 = filename + "_Sxx_local"
        f4 = filename + "_Sxx_global"
        np.savetxt(f1 + ".txt", d1)
        np.savetxt(f2 + ".txt", d2)
        np.savetxt(f3 + ".txt", d3)
        np.savetxt(f4 + ".txt", d4)


def SSSF_q_omega_at_K(K, Jxx, Jyy, Jzz, h, n, flux, BZres, theta):
    """Compute SSSF at specific K-points and return with MFE.

    Args:
        K: Array of q-points, shape (nQ, 3).
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        theta: Rotation angle.

    Returns:
        Tuple (Szz, Szzglobal, Sxx, Sxxglobal, MFE) where each S is
        a 1-D array over q-points and MFE is the mean-field energy.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux, theta=theta)
    py0s.solvemeanfield()
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, a, d3, d4, b = graph_SSSF_pedantic(py0s, K, n, rank, size)

    return contract('iab->i',d1), contract('iab->i',d2), contract('iab->i',d3), contract('iab->i',d4), py0s.MFE() - 0.5


def DSSF_q_omega_beta_at_K(beta, K, nE, Jxx, Jyy, Jzz, h, n, flux, BZres, theta):
    """Compute finite-temperature DSSF at specific K-points.

    Args:
        beta: Inverse temperature.
        K: Array of q-points, shape (nQ, 3).
        nE: Number of energy grid points.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        theta: Rotation angle.

    Returns:
        (Szz, Szzglobal, Sxx, Sxxglobal): Each shape (nQ, nE).
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux, theta=theta)
    py0s.solvemeanfield()

    e = np.linspace(0, 20, nE)
    tol = 1/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4 = graph_DSSF_pedantic(py0s, e, K, tol, rank, size, beta)

    return contract('ijab->ij',d1), contract('ijab->ij',d2), contract('ijab->ij',d3), contract('ijab->ij',d4)


def SSSF(nK, Jxx, Jyy, Jzz, h, n, flux, BZres, filename, hkl, K=0, Hr=2.5, Lr=2.5):
    """Full SSSF pipeline: solve, compute, save, and plot.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
        hkl: Scattering plane string.
        K: Third-coordinate offset (default 0).
        Hr, Lr: Plot extents.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    L = np.linspace(-Lr, Lr, nK)
    A, B = np.meshgrid(H, L)

    K = hkl_to_K(hkl, A, B, K)

    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4, d5, d6, d7, d8 = graph_SSSF(py0s, K, n, rank, size)
    if rank == 0:
        f1 = filename + "Szz_local"
        f2 = filename + "Szz_global"
        f3 = filename + "Szz_globalT"
        f4 = filename + "Szz_NSF"
        f5 = filename + "Sxx_local"
        f6 = filename + "Sxx_global"
        f7 = filename + "Sxx_globalT"
        f8 = filename + "Sxx_NSF"
        d1 = d1.reshape((nK, nK))
        d2 = d2.reshape((nK, nK))
        d3 = d3.reshape((nK, nK))
        d4 = d4.reshape((nK, nK))
        d5 = d5.reshape((nK, nK))
        d6 = d6.reshape((nK, nK))
        d7 = d7.reshape((nK, nK))
        d8 = d8.reshape((nK, nK))
        np.savetxt(f1 + '.txt', d1)
        np.savetxt(f2 + '.txt', d2)
        np.savetxt(f3 + '.txt', d3)
        np.savetxt(f4 + '.txt', d4)
        np.savetxt(f5 + '.txt', d5)
        np.savetxt(f6 + '.txt', d6)
        np.savetxt(f7 + '.txt', d7)
        np.savetxt(f8 + '.txt', d8)

        # Get the appropriate graph function for this hkl plane
        graph_func = get_hkl_graph_func(hkl)
        for d, f in [(d1, f1), (d2, f2), (d3, f3), (d4, f4), (d5, f5), (d6, f6), (d7, f7), (d8, f8)]:
            graph_func(d, f, Hr, Lr)


def SSSF_HHL_KK_integrated(nK, Jxx, Jyy, Jzz, h, n, flux, Lmin, Lmax, Ln, BZres, filename, Hr=2.5, Lr=2.5):
    """SSSF in the HHL plane integrated over the out-of-plane K direction.

    Uses Gauss quadrature to integrate over K ∈ [Lmin, Lmax] with Ln
    nodes, projecting the 3-D structure factor onto the HHL plane.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        Lmin, Lmax: Integration bounds for the out-of-plane direction.
        Ln: Number of Gauss quadrature nodes.
        BZres: BZ resolution.
        filename: Output prefix.
        Hr, Lr: Plot extents.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    L = np.linspace(-Lr, Lr, nK)
    K, Kweight = gauss_quadrature_1D_pts(Lmin,Lmax,Ln)

    A, B = np.meshgrid(H, L)

    Q = hhlK(A, K, B)


    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    d1 = np.zeros((Ln, nK * nK))
    d2 = np.zeros((Ln, nK * nK))
    d3 = np.zeros((Ln, nK * nK))
    d4 = np.zeros((Ln, nK * nK))
    d5 = np.zeros((Ln, nK * nK))
    d6 = np.zeros((Ln, nK * nK))

    for i in range(Ln):
        d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = graph_SSSF(py0s, Q[i], np.einsum('k,i->ik',hb110,np.ones(nK*nK)), rank, size)

    d1 = contract('li,l->i',d1,Kweight)
    d2 = contract('li,l->i',d2,Kweight)
    d3 = contract('li,l->i',d3,Kweight)
    d4 = contract('li,l->i',d4,Kweight)
    d5 = contract('li,l->i',d5,Kweight)
    d6 = contract('li,l->i',d6,Kweight)
    if rank == 0:
        f1 = filename + "Szz_local"
        f2 = filename + "Szz_global"
        f3 = filename + "Szz_NSF"
        f4 = filename + "Sxx_local"
        f5 = filename + "Sxx_global"
        f6 = filename + "Sxx_NSF"
        d1 = d1.reshape((nK, nK))
        d2 = d2.reshape((nK, nK))
        d3 = d3.reshape((nK, nK))
        d4 = d4.reshape((nK, nK))
        d5 = d5.reshape((nK, nK))
        d6 = d6.reshape((nK, nK))
        np.savetxt(f1 + '.txt', d1)
        np.savetxt(f2 + '.txt', d2)
        np.savetxt(f3 + '.txt', d3)
        np.savetxt(f4 + '.txt', d4)
        np.savetxt(f5 + '.txt', d5)
        np.savetxt(f6 + '.txt', d6)
        SSSFGraphHHL(d1, f1, Hr, Lr)
        SSSFGraphHHL(d2, f2, Hr, Lr)
        SSSFGraphHHL(d3, f3, Hr, Lr)
        SSSFGraphHHL(d4, f4, Hr, Lr)
        SSSFGraphHHL(d5, f5, Hr, Lr)
        SSSFGraphHHL(d6, f6, Hr, Lr)

def SSSF_HHKnK_L_integrated(nK, Jxx, Jyy, Jzz, h, n, flux, Lmin, Lmax, Ln, BZres, filename, Hr=2.5, Lr=2.5):
    """SSSF in the HHKnK plane integrated over the out-of-plane L direction.

    Uses Gauss quadrature to integrate over L ∈ [Lmin, Lmax] with Ln
    nodes, projecting the 3-D structure factor onto the HH(K-nK) plane.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        Lmin, Lmax: Integration bounds for the L direction.
        Ln: Number of Gauss quadrature nodes.
        BZres: BZ resolution.
        filename: Output prefix.
        Hr, Lr: Plot extents.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    K = np.linspace(-Lr, Lr, nK)
    L, Lweight = gauss_quadrature_1D_pts(Lmin,Lmax,Ln)

    A, B = np.meshgrid(H, K)

    Q = hknkL(A, B, L) #K with L index


    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    d1 = np.zeros((Ln, nK * nK))
    d2 = np.zeros((Ln, nK * nK))
    d3 = np.zeros((Ln, nK * nK))
    d4 = np.zeros((Ln, nK * nK))
    d5 = np.zeros((Ln, nK * nK))
    d6 = np.zeros((Ln, nK * nK))

    for i in range(Ln):
        d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = graph_SSSF(py0s, Q[i], np.einsum('k,i->ik',hb110,np.ones(nK*nK)), rank, size)

    d1 = contract('li,l->i',d1,Lweight)
    d2 = contract('li,l->i',d2,Lweight)
    d3 = contract('li,l->i',d3,Lweight)
    d4 = contract('li,l->i',d4,Lweight)
    d5 = contract('li,l->i',d5,Lweight)
    d6 = contract('li,l->i',d6,Lweight)
    if rank == 0:
        f1 = filename + "Szz_local"
        f2 = filename + "Szz_global"
        f3 = filename + "Szz_NSF"
        f4 = filename + "Sxx_local"
        f5 = filename + "Sxx_global"
        f6 = filename + "Sxx_NSF"
        d1 = d1.reshape((nK, nK))
        d2 = d2.reshape((nK, nK))
        d3 = d3.reshape((nK, nK))
        d4 = d4.reshape((nK, nK))
        d5 = d5.reshape((nK, nK))
        d6 = d6.reshape((nK, nK))
        np.savetxt(f1 + '.txt', d1)
        np.savetxt(f2 + '.txt', d2)
        np.savetxt(f3 + '.txt', d3)
        np.savetxt(f4 + '.txt', d4)
        np.savetxt(f5 + '.txt', d5)
        np.savetxt(f6 + '.txt', d6)
        SSSFGraphHKK(d1, f1, Hr, Lr)
        SSSFGraphHKK(d2, f2, Hr, Lr)
        SSSFGraphHKK(d3, f3, Hr, Lr)
        SSSFGraphHKK(d4, f4, Hr, Lr)
        SSSFGraphHKK(d5, f5, Hr, Lr)
        SSSFGraphHKK(d6, f6, Hr, Lr)

def SSSF_HK0_L_integrated(nK, Jxx, Jyy, Jzz, h, n, flux, Lmin, Lmax, Ln, BZres, filename, Hr=2.5, Lr=2.5):
    """SSSF in the HK0 plane integrated over the out-of-plane L direction.

    Uses Gauss quadrature to integrate over L ∈ [Lmin, Lmax] with Ln
    nodes, projecting the 3-D structure factor onto the HK0 plane.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        Lmin, Lmax: Integration bounds for the L direction.
        Ln: Number of Gauss quadrature nodes.
        BZres: BZ resolution.
        filename: Output prefix.
        Hr, Lr: Plot extents.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()
    H = np.linspace(-Hr, Hr, nK)
    K = np.linspace(-Lr, Lr, nK)
    L, Lweight = gauss_quadrature_1D_pts(Lmin,Lmax,Ln)

    A, B = np.meshgrid(H, K)

    Q = hk0L(A, B, L)


    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    d1 = np.zeros((Ln, nK * nK))
    d2 = np.zeros((Ln, nK * nK))
    d3 = np.zeros((Ln, nK * nK))
    d4 = np.zeros((Ln, nK * nK))
    d5 = np.zeros((Ln, nK * nK))
    d6 = np.zeros((Ln, nK * nK))

    for i in range(Ln):
        d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = graph_SSSF(py0s, Q[i], np.einsum('k,i->ik',hb110,np.ones(nK*nK)), rank, size)

    d1 = contract('li,l->i',d1,Lweight)
    d2 = contract('li,l->i',d2,Lweight)
    d3 = contract('li,l->i',d3,Lweight)
    d4 = contract('li,l->i',d4,Lweight)
    d5 = contract('li,l->i',d5,Lweight)
    d6 = contract('li,l->i',d6,Lweight)
    if rank == 0:
        f1 = filename + "Szz_local"
        f2 = filename + "Szz_global"
        f3 = filename + "Szz_NSF"
        f4 = filename + "Sxx_local"
        f5 = filename + "Sxx_global"
        f6 = filename + "Sxx_NSF"
        d1 = d1.reshape((nK, nK))
        d2 = d2.reshape((nK, nK))
        d3 = d3.reshape((nK, nK))
        d4 = d4.reshape((nK, nK))
        d5 = d5.reshape((nK, nK))
        d6 = d6.reshape((nK, nK))
        np.savetxt(f1 + '.txt', d1)
        np.savetxt(f2 + '.txt', d2)
        np.savetxt(f3 + '.txt', d3)
        np.savetxt(f4 + '.txt', d4)
        np.savetxt(f5 + '.txt', d5)
        np.savetxt(f6 + '.txt', d6)
        SSSFGraphHK0(d1, f1, Hr, Lr)
        SSSFGraphHK0(d2, f2, Hr, Lr)
        SSSFGraphHK0(d3, f3, Hr, Lr)
        SSSFGraphHK0(d4, f4, Hr, Lr)
        SSSFGraphHK0(d5, f5, Hr, Lr)
        SSSFGraphHK0(d6, f6, Hr, Lr)
def DSSF(nE, Jxx, Jyy, Jzz, h, n, flux, BZres, filename):
    """Full DSSF pipeline along the standard high-symmetry k-path.

    Solves mean field, computes the DSSF via MPI, saves data and plots.

    Args:
        nE: Number of energy (frequency) grid points.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux)
    py0s.solvemeanfield()
    kk = np.concatenate((GammaX, XW, WK, KGamma, GammaL, LU, UW1, W1X1, X1Gamma))
    emin, emax = py0s.graph_loweredge(False), py0s.graph_upperedge(False)
    e = np.linspace(max(emin *0.95, 0), emax *1.02, nE)
    tol = (1.02*emax-max(emin *0.95, 0))/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4 = graph_DSSF(py0s, e, kk, tol, rank, size)

    if rank == 0:
        f1 = filename + "_Szz_local"
        f2 = filename + "_Szz_global"
        f3 = filename + "_Sxx_local"
        f4 = filename + "_Sxx_global"
        np.savetxt(f1 + ".txt", d1)
        np.savetxt(f2 + ".txt", d2)
        np.savetxt(f3 + ".txt", d3)
        np.savetxt(f4 + ".txt", d4)
        kline = np.concatenate((graphGammaX, graphXW, graphWK, graphKGamma, graphGammaL, graphLU, graphUW1, graphW1X1, graphX1Gamma))
        X, Y = np.meshgrid(kline, e)
        DSSFgraph(d1.T, f1, X, Y)
        py0s.graph_loweredge(False)
        py0s.graph_upperedge(False)
        DSSFgraph(d2.T, f2, X, Y)
        py0s.graph_loweredge(False)
        py0s.graph_upperedge(False)
        DSSFgraph(d3.T, f3, X, Y)
        py0s.graph_loweredge(False)
        py0s.graph_upperedge(False)
        DSSFgraph(d4.T, f4, X, Y)


def TwoSpinonDOS(emin, emax, nE, Jpm, h, n, flux, BZres, filename, Jpmpm=0):
    """Compute and plot the two-spinon density of states.

    Args:
        emin, emax: Energy range bounds.
        nE: Number of energy points.
        Jpm: Transverse exchange (scalar or array for scan).
        h: Field magnitudes (scalar or array for scan).
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
        Jpmpm: Bond-dependent exchange (default 0).
    """
    e = np.linspace(emin, emax, nE)
    tol = (emax-emin)/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(e, Jpm, h, n, flux, BZres, tol, rank, size)

    if rank == 0:
        f1 = filename + "two_spinon_DOS"
        np.savetxt(f1 + ".txt", d1)
        if isinstance(Jpm, np.ndarray):
            X, Y = np.meshgrid(Jpm, e)
            DSSFgraph(d1.T, f1, X, Y)
        else:
            X, Y = np.meshgrid(h, e)
            DSSFgraph(d1.T, f1, X, Y)

def TwoSpinonDOS_111(nH, BZres, filename, Jpmpm=0):
    """Two-spinon DOS for Jpm=−0.1 scanning h along [111].

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
        Jpmpm: Bond-dependent exchange (default 0).
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0.2, 0.9, 200)
    tol = 1/200
    h = np.linspace(0,0.5,nH)
    Jpm=-0.1
    hn = h111
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol, Jpmpm)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.5, 0.2, 0.9], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()

def TwoSpinonDOS_001(nH, BZres, filename):
    """Two-spinon DOS for Jpm=−0.03 scanning h along [001].

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0.3, 0.8, 200)
    tol = 1/200
    h = np.linspace(0.0,0.22,nH)
    Jpm=-0.03
    hn = h001
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.22, 0, 2], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()
def TwoSpinonDOS_110(nH, BZres, filename):
    """Two-spinon DOS for Jpm=−0.03 scanning h along [110].

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0.22, 0.8, 200)
    tol = 1/200
    h = np.linspace(0.0,0.3,nH)
    Jpm=-0.03
    hn = h110
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.3, 0, 2], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()


def TwoSpinonDOS_111_a(nH, BZres, filename):
    """Two-spinon DOS for Jpm=0.03 scanning h along [111] (variant a).

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    start = 0.25
    end = 0.9
    E = np.linspace(start, end, 200)
    tol = (end-start)/200
    h = np.linspace(0,0.4,nH)
    Jpm=0.03
    hn = h111
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.4, start*2, end*2], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()

def TwoSpinonDOS_001_a(nH, BZres, filename):
    """Two-spinon DOS for Jpm=−0.3 scanning h along [001].

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0, 1.5, 200)
    tol = 1.5/200
    h = np.linspace(0,0.1,nH)
    Jpm=-0.3
    hn = h001
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.1, 0, 3], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()
def TwoSpinonDOS_110_a(nH, BZres, filename):
    """Two-spinon DOS for Jpm=−0.3 scanning h along [110].

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0, 1.5, 200)
    tol = 1/200
    h = np.linspace(0.0,0.23,nH)
    Jpm=-0.3
    hn = h110
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.23, 0, 3], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()

def TwoSpinonDOS_111_b(nH, BZres, filename):
    """Two-spinon DOS for Jpm=0.03 scanning h along [111] (variant b).

    Args:
        nH: Number of field values.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    if not MPI.Is_initialized():
        MPI.Init()
    E = np.linspace(0, 1, 200)
    tol = 1/200
    h = np.linspace(0,0.4,nH)
    Jpm=0.03
    hn = h111
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1 = graph_2S_rho(E, Jpm, h, hn, BZres, rank, size, tol)

    if rank == 0:
        f1 = filename
        np.savetxt(f1 + ".txt", d1)
        plt.imshow(d1.T, interpolation="lanczos", origin='lower', extent=[0, 0.4, 0, 2], aspect='auto', cmap='gnuplot')
        plt.ylabel(r'$\omega/J_{yy}$')
        plt.xlabel(r'$h/J_{yy}$')
        plt.savefig(filename)
        plt.clf()

def pedantic_DSSF_graph_helper(graphMethod, d1, f1, Hr, Lr, dir, lowedge, upedge, dmax):
    """Helper for sublattice-resolved DSSF plotting.

    Saves and plots each 4×4 sublattice component, then groups them
    by polarised/unpolarised or kagome/triangular depending on field
    direction.

    Args:
        graphMethod: Plotting function (e.g. DSSFgraph_pedantic).
        d1: Data array, shape (nQ, nOmega, 4, 4).
        f1: Output directory/filename prefix.
        Hr: k-path coordinate array.
        Lr: Energy array.
        dir: Field direction vector.
        lowedge: Lower continuum edge.
        upedge: Upper continuum edge.
        dmax: Maximum value for normalisation.
    """
    for i in range(4):
        for j in range(4):
            tempF = f1+str(i)+str(j)
            np.savetxt(tempF + '.txt', d1[:,:,i,j])
            graphMethod(d1[:,:,i,j]/dmax, tempF, Hr, Lr, lowedge, upedge)
    if (dir==h110).all():
        gp = d1[:,:,0,0] + d1[:,:,0,3] + d1[:,:,3,0] + d1[:,:,3,3]
        gup = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,2,1] + d1[:,:,2,2]
        gcorre = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,1] + d1[:,:,3,2] + d1[:,:,1,3] + d1[:,:,2,3]
        np.savetxt(f1+"polarized.txt", gp)
        np.savetxt(f1+"unpolarized.txt", gup)
        np.savetxt(f1+"polar_unpolar.txt", gcorre)
        graphMethod(gp/dmax, f1+"polarized", Hr, Lr, lowedge, upedge)
        graphMethod(gup/dmax, f1+"unpolarized", Hr, Lr, lowedge, upedge)
        graphMethod(gcorre/dmax, f1+"polar_unpolar", Hr, Lr, lowedge, upedge)
    elif (dir==h111).all():
        gKagome = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,1,3] + d1[:,:,2,1] + d1[:,:,3, 1] + d1[:,:,2,2] + d1[:,:,2,3] + d1[:,:,3,2] + d1[:,:,3,3]
        gTri = d1[:,:,0,0]
        gKagomeTri = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,0,3] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,0]
        np.savetxt(f1+"Kagome.txt", gKagome)
        np.savetxt(f1+"Triangular.txt", gTri)
        np.savetxt(f1+"Kagome-Tri.txt", gKagomeTri)
        graphMethod(gKagome/dmax, f1+"Kagome", Hr, Lr, lowedge, upedge)
        graphMethod(gTri/dmax, f1+"Triangular", Hr, Lr, lowedge, upedge)
        graphMethod(gKagomeTri/dmax, f1+"Kagome-Tri", Hr, Lr, lowedge, upedge)
    else:
        gp = d1[:,:,0,0] + d1[:,:,0,3] + d1[:,:,3,0] + d1[:,:,3,3]
        gup = d1[:,:,1,1] + d1[:,:,1,2] + d1[:,:,2,1] + d1[:,:,2,2]
        gcorre = d1[:,:,0,1] + d1[:,:,0,2] + d1[:,:,1,0] + d1[:,:,2,0] + d1[:,:,3,1] + d1[:,:,3,2] + d1[:,:,1,3] + d1[:,:,2,3]
        np.savetxt(f1+"polarized.txt", gp)
        np.savetxt(f1+"unpolarized.txt", gup)
        np.savetxt(f1+"polar_unpolar.txt", gcorre)
        graphMethod(gp/dmax, f1+"polarized", Hr, Lr, lowedge, upedge)
        graphMethod(gup/dmax, f1+"unpolarized", Hr, Lr, lowedge, upedge)
        graphMethod(gcorre/dmax, f1+"polar_unpolar", Hr, Lr, lowedge, upedge)

def DSSF_pedantic(nE, Jxx, Jyy, Jzz, h, n, flux, BZres, filename,theta=0,beta=0):
    """Full sublattice-resolved DSSF pipeline along the standard k-path.

    Solves mean field, computes sublattice-resolved DSSF via MPI,
    saves data and generates pedantic plots with BZ boundaries.

    Args:
        nE: Number of energy grid points.
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output directory.
        theta: Rotation angle (default 0).
        beta: Inverse temperature (default 0).
    """
    pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux,theta=theta)
    py0s.solvemeanfield()
    kk = np.concatenate((GammaX, XW, WK, KGamma, GammaL, LU, UW1, W1X1, X1Gamma))
    lowedge, upedge = py0s.loweredge(), py0s.upperedge()
    emin, emax = np.min(lowedge), np.max(upedge)
    e = np.linspace(max(emin *0.95, 0), emax *1.02, nE)
    tol = (1.02*emax-max(emin *0.95, 0))/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4 = graph_DSSF_pedantic(py0s, e, kk, tol, rank, size, beta)

    if rank == 0:
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        f1 = filename + "/Szz/"
        f2 = filename + "/Szzglobal/"
        f3 = filename + "/Sxx/"
        f4 = filename + "/Sxxglobal/"
        pathlib.Path(f1).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f2).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f3).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f4).mkdir(parents=True, exist_ok=True)
        kline = np.concatenate((graphGammaX, graphXW, graphWK, graphKGamma, graphGammaL, graphLU, graphUW1, graphW1X1, graphX1Gamma))


        Szz = contract('iwjk->iw', d1)
        Szzglobal = contract('iwjk->iw', d2)
        Sxx = contract('iwjk->iw', d3)
        Sxxglobal = contract('iwjk->iw', d4)

        np.savetxt(filename+"/Szz.txt", Szz)
        np.savetxt(filename+"/Szzglobal.txt", Szzglobal)
        np.savetxt(filename+"/Sxx.txt", Sxx)
        np.savetxt(filename+"/Sxxglobal.txt", Sxxglobal)

        DSSFgraph_pedantic(np.abs(Szz/np.max(Szz)), filename+"/Szz", kline, e, lowedge, upedge)
        DSSFgraph_pedantic(np.abs(Szzglobal/np.max(Szzglobal)), filename+"/Szzglobal", kline, e, lowedge, upedge)
        DSSFgraph_pedantic(np.abs(Sxx/np.max(Sxx)), filename+"/Sxx", kline, e, lowedge, upedge)
        DSSFgraph_pedantic(np.abs(Sxxglobal/np.max(Sxxglobal)), filename+"/Sxxglobal", kline, e, lowedge, upedge)


        pedantic_DSSF_graph_helper(DSSFgraph_pedantic, d1, f1, kline, e, n, lowedge, upedge, np.max(Szz))
        pedantic_DSSF_graph_helper(DSSFgraph_pedantic, d2, f2, kline, e, n, lowedge, upedge, np.max(Szzglobal))
        pedantic_DSSF_graph_helper(DSSFgraph_pedantic, d3, f3, kline, e, n, lowedge, upedge, np.max(Sxx))
        pedantic_DSSF_graph_helper(DSSFgraph_pedantic, d3, f4, kline, e, n, lowedge, upedge, np.max(Sxxglobal))

def DSSF_pedantic_custom_Ks(nE, kk, Jxx, Jyy, Jzz, h, n, flux, BZres, filename,theta=0,beta=0):
    """DSSF pipeline with a user-supplied k-path.

    Like DSSF_pedantic but uses the custom *kk* array instead of the
    standard Γ-X-W-K-Γ-L-U-W′-X′-Γ path.

    Args:
        nE: Number of energy grid points.
        kk: Custom k-path array, shape (nQ, 3).
        Jxx, Jyy, Jzz: Exchange couplings.
        h: Field magnitude.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output directory.
        theta: Rotation angle (default 0).
        beta: Inverse temperature (default 0).
    """
    pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, flux=flux,theta=theta)
    py0s.solvemeanfield()
    lowedge, upedge = py0s.loweredge(), py0s.upperedge()
    emin, emax = np.min(lowedge), np.max(upedge)
    e = np.linspace(max(emin *0.95, 0), emax *1.02, nE)
    tol = (1.02*emax-max(emin *0.95, 0))/nE*4
    if not MPI.Is_initialized():
        MPI.Init()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    d1, d2, d3, d4 = graph_DSSF_pedantic(py0s, e, kk, tol, rank, size, beta)
    if rank == 0:
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        f1 = filename + "/Szz/"
        f2 = filename + "/Szzglobal/"
        f3 = filename + "/Sxx/"
        f4 = filename + "/Sxxglobal/"
        pathlib.Path(f1).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f2).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f3).mkdir(parents=True, exist_ok=True)
        pathlib.Path(f4).mkdir(parents=True, exist_ok=True)
        kline = np.concatenate((graphGammaX, graphXW, graphWK, graphKGamma, graphGammaL, graphLU, graphUW1, graphW1X1, graphX1Gamma))


        Szz = contract('iwjk->iw', d1)
        Szzglobal = contract('iwjk->iw', d2)
        Sxx = contract('iwjk->iw', d3)
        Sxxglobal = contract('iwjk->iw', d4)

        np.savetxt(filename+"/Szz.txt", Szz)
        np.savetxt(filename+"/Szzglobal.txt", Szzglobal)
        np.savetxt(filename+"/Sxx.txt", Sxx)
        np.savetxt(filename+"/Sxxglobal.txt", Sxxglobal)

        DSSFgraph(np.abs(Szz/np.max(Szz)), filename+"/Szz", kline, e)
        DSSFgraph(np.abs(Szzglobal/np.max(Szzglobal)), filename+"/Szzglobal", kline, e)
        DSSFgraph(np.abs(Sxx/np.max(Sxx)), filename+"/Sxx", kline, e)
        DSSFgraph(np.abs(Sxxglobal/np.max(Sxxglobal)), filename+"/Sxxglobal", kline, e)


def samplegraph(nK, filenames):
    """Sample comparison plot loading SSSF data from multiple files.

    Displays local, global, and NSF channels side-by-side for each
    filename in the list.

    Args:
        nK: Grid resolution (used to build meshgrid).
        filenames: List of filename stems under ``Files/``.
    """
    fig, axs = plt.subplots(3, len(filenames))

    H = np.linspace(-2.5, 2.5, nK)
    L = np.linspace(-2.5, 2.5, nK)
    A, B = np.meshgrid(H, L)
    for i in range(len(filenames)):
        f1 = "Files/" + filenames[i] + "_local"
        f2 = "Files/" + filenames[i] + "_global"
        f3 = "Files/" + filenames[i] + "_NSF"
        d1 = np.loadtxt(f1 + '.txt')
        d2 = np.loadtxt(f2 + '.txt')
        d3 = np.loadtxt(f3 + '.txt')
        d = [d1 / np.max(d1), d2 / np.max(d2), d3 / np.max(d3)]
        for j in range(3):
            axs[j, i].pcolormesh(A, B, d[j])
            axs[j, i].set_ylabel(r'$(0,0,L)$')
            axs[j, i].set_xlabel(r'$(H,H,0)$')
    plt.show()

def SSSF_line(nK, Jxx, Jyy, Jzz, hmin, hmax, nH, n, flux, BZres, dirname):
    """Compute SSSF over a magnetic-field scan.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        hmin, hmax: Field range.
        nH: Number of field values.
        n: Field direction unit vector.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        dirname: Output root directory.
    """
    hs = np.linspace(hmin, hmax, nH)
    dirString = ""
    scatplane = ""
    if (n==np.array([0,0,1])).all():
        dirString = "001"
        scatplane="hk0"
    elif (n==np.array([1,1,0])/np.sqrt(2)).all():
        dirString = "110"
        scatplane="hhl"
    else:
        dirString = "111"
        scatplane="hhk"
    for i in range(nH):
        filename = dirname+"/h_" + dirString + "/h=" + str(hs[i]) + "/"
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        SSSF(nK, Jxx, Jyy, Jzz, hs[i], n, flux, BZres, filename, scatplane)

def SSSF_line_pedantic(nK, Jxx, Jyy, Jzz, hmin, hmax, nH, n, flux, BZres, dirname, scatplane, K=0, Hr=2.5, Lr=2.5):
    """Sublattice-resolved SSSF over a magnetic-field scan.

    Args:
        nK: Grid points per axis.
        Jxx, Jyy, Jzz: Exchange couplings.
        hmin, hmax: Field range.
        nH: Number of field values.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        dirname: Output root directory.
        scatplane: HKL scattering plane string.
        K: Third-coordinate offset.
        Hr, Lr: Plot extents.
    """
    hs = np.linspace(hmin, hmax, nH)
    dirString = ""
    if (n==np.array([0,0,1])).all():
        dirString = "001"
    elif (n==np.array([1,1,0])/np.sqrt(2)).all():
        dirString = "110"
    else:
        dirString = "111"
    for i in range(nH):
        filename = dirname+"/h_" + dirString + "/h=" + str(hs[i]) + "/"
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        SSSF_pedantic(nK, Jxx, Jyy, Jzz, hs[i], n, flux, BZres, filename, scatplane, K=K, Hr=Hr, Lr=Lr)

def DSSF_line(nE, Jxx, Jyy, Jzz, hmin, hmax, nH, n, flux, BZres, dirname):
    """Compute DSSF over a magnetic-field scan.

    Args:
        nE: Number of energy points.
        Jxx, Jyy, Jzz: Exchange couplings.
        hmin, hmax: Field range.
        nH: Number of field values.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        dirname: Output root directory.
    """
    hs = np.linspace(hmin, hmax, nH)
    dirString = ""
    if (n==np.array([0,0,1])).all():
        dirString = "001"
    elif (n==np.array([1,1,0])/np.sqrt(2)).all():
        dirString = "110"
    else:
        dirString = "111"
    for i in range(nH):
        filename = dirname+"/h_" + dirString + "/h=" + str(hs[i]) + "/"
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        DSSF(nE, Jxx, Jyy, Jzz, hs[i], n, flux, BZres, filename)
def DSSF_line_pedantic(nE, Jxx, Jyy, Jzz, hmin, hmax, nH, n, flux, BZres, dirname):
    """Sublattice-resolved DSSF over a magnetic-field scan.

    Args:
        nE: Number of energy points.
        Jxx, Jyy, Jzz: Exchange couplings.
        hmin, hmax: Field range.
        nH: Number of field values.
        n: Field direction.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        dirname: Output root directory.
    """
    hs = np.linspace(hmin, hmax, nH)
    dirString = ""
    if (n==np.array([0,0,1])).all():
        dirString = "001"
    elif (n==np.array([1,1,0])/np.sqrt(2)).all():
        dirString = "110"
    else:
        dirString = "111"
    for i in range(nH):
        filename = dirname+"/h_" + dirString + "/h=" + str(hs[i]) + "/"
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        DSSF_pedantic(nE, Jxx, Jyy, Jzz, hs[i], n, flux, BZres, filename)

# endregion

# region two spinon continuum
def TWOSPINCON(nK, h, n, Jxx, Jyy, Jzz, flux, BZres, filename):
    """Compute two-spinon continuum edges on an HnHL grid.

    Calculates the lower and upper two-spinon continuum boundaries
    using MPI parallelism and saves/plots the results.

    Args:
        nK: Grid points per axis.
        h: Field magnitude.
        n: Field direction.
        Jxx, Jyy, Jzz: Exchange couplings.
        flux: Gauge flux configuration.
        BZres: BZ resolution.
        filename: Output prefix.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, kappa=2, flux=flux)
    py0s.solvemeanfield()

    H = np.linspace(-2.5, 2.5, nK)
    L = np.linspace(-2.5, 2.5, nK)
    A, B = np.meshgrid(H, L)
    K = hnhltoK(A, B).reshape(3, -1).T

    n = len(K) / size
    left = int(rank * n)
    right = int((rank + 1) * n)

    currK = K[left:right, :]

    sendbuf1 = py0s.minMaxCal(currK)

    recvbuf1 = None

    if rank == 0:
        recvbuf1 = np.zeros((nK * nK, 2))

    sendcounts = np.array(comm.gather(sendbuf1.shape[0] * sendbuf1.shape[1], 0))

    comm.Gatherv(sendbuf=sendbuf1, recvbuf=(recvbuf1, sendcounts), root=0)

    if rank == 0:
        f1 = "Files/" + filename + "_lower"
        f2 = "Files/" + filename + "_upper"
        loweredge = recvbuf1[:, 0]
        upperedge = recvbuf1[:, 1]
        loweredge = loweredge.reshape((nK, nK))
        upperedge = upperedge.reshape((nK, nK))
        np.savetxt(f1 + '.txt', loweredge)
        np.savetxt(f2 + '.txt', upperedge)
        TWOSPINONGRAPH(A, B, loweredge, f1)
        TWOSPINONGRAPH(A, B, upperedge, f2)


def TWOSPINCON_general(nK, h, n, Jxx, Jyy, Jzz, BZres, flux, filename):
    """General two-spinon continuum edge computation.

    Same as TWOSPINCON but with a different argument order for
    convenience.  Results are saved under ``Files/``.

    Args:
        nK: Grid points per axis.
        h: Field magnitude.
        n: Field direction.
        Jxx, Jyy, Jzz: Exchange couplings.
        BZres: BZ resolution.
        flux: Gauge flux configuration.
        filename: Output prefix.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    py0s = pycon.piFluxSolver(Jxx, Jyy, Jzz, BZres=BZres, h=h, n=n, kappa=2, flux=flux)
    py0s.solvemeanfield()

    H = np.linspace(-2.5, 2.5, nK)
    L = np.linspace(-2.5, 2.5, nK)
    A, B = np.meshgrid(H, L)
    K = hnhltoK(A, B).reshape(3, -1).T

    n = len(K) / size
    left = int(rank * n)
    right = int((rank + 1) * n)

    currK = K[left:right, :]

    sendbuf1 = py0s.minMaxCal(currK)

    recvbuf1 = None

    if rank == 0:
        recvbuf1 = np.zeros((nK * nK, 2))

    sendcounts = np.array(comm.gather(sendbuf1.shape[0] * sendbuf1.shape[1], 0))

    comm.Gatherv(sendbuf=sendbuf1, recvbuf=(recvbuf1, sendcounts), root=0)

    if rank == 0:
        f1 = "Files/" + filename + "_lower"
        f2 = "Files/" + filename + "_upper"
        loweredge = recvbuf1[:, 0]
        upperedge = recvbuf1[:, 1]
        loweredge = loweredge.reshape((nK, nK))
        upperedge = upperedge.reshape((nK, nK))
        np.savetxt(f1 + '.txt', loweredge)
        np.savetxt(f2 + '.txt', upperedge)
        TWOSPINONGRAPH(A, B, loweredge, f1)
        TWOSPINONGRAPH(A, B, upperedge, f2)


def TWOSPINONGRAPH(A, B, d1, filename):
    """Plot two-spinon continuum edge as 3-D surface and flat mesh.

    Saves both a 3-D surface plot and a flat pcolormesh to PNG files.

    Args:
        A, B: Meshgrid arrays for the two HKL axes.
        d1: 2-D data array (continuum edge values).
        filename: Output filename (without extension).
    """
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection='3d')
    ax.plot_surface(A, B, d1, cmap=cm.coolwarm)
    plt.savefig(filename + ".png")
    plt.clf()
    plt.pcolormesh(A, B, d1)
    plt.savefig(filename + "_flatmesh.png")
    plt.clf()
# endregion

# endregion

