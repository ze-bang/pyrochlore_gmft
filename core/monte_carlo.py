"""Classical Monte Carlo simulation for spins on the pyrochlore lattice with
anisotropic (XXZ) exchange in local coordinates.

Includes simulated annealing with Metropolis updates, deterministic energy
minimisation sweeps, computation of the static spin structure factor (SSSF)
from real-space configurations, ordering-wavevector identification, and 3-D
visualisation utilities for spin configurations and tetrahedra.

Spins are represented in a local coordinate frame (x, y, z) where z[u] is the
local [111] axis for sublattice u (u = 0..3).
"""
import matplotlib.pyplot as plt
import os
os.environ['MPLCONFIGDIR'] = os.getcwd() + "/configs/"
import numpy as np
from opt_einsum import contract
from numba import njit
from mpi4py import MPI
from core.misc_helper import hnhltoK, hkztoK, genBZ
from core.observables import SSSFGraphHHL
import h5py
import pathlib
from scipy.spatial.transform import Rotation as R
import math

# ---------------------------------------------------------------------------
# Local coordinate axes for each sublattice u = 0..3.
# z[u] points along the local [111] direction of sublattice u.
# y[u] is perpendicular to z[u] in the mirror plane.
# x[u] = y[u] x z[u] completes the right-handed triad.
# ---------------------------------------------------------------------------
z = np.array([[1,1,1],[1,-1,-1],[-1,1,-1], [-1,-1,1]])/np.sqrt(3)
y = np.array([[0,-1,1],[0,1,-1],[0,-1,-1], [0,1,1]])/np.sqrt(2)
x = np.array([[-2,1,1],[-2,-1,-1],[2,1,-1], [2,-1,1]])/np.sqrt(6)

# coord[alpha, u] = unit vector for axis alpha (0=x,1=y,2=z) on sublattice u
coord = np.array([x,y,z])

# Spin configuration array shape: (d, d, d, 4, 3)
# Indices: unit-cell (i, j, k), sublattice u, spin component (local x, y, z)



@njit
def initialize_con(d):
    """Create a random spin configuration on a d×d×d×4 pyrochlore lattice.

    Parameters
    ----------
    d : int
        Linear system size (number of unit cells along each FCC direction).

    Returns
    -------
    ndarray, shape (d, d, d, 4, 3)
        Random unit-spin configuration in global Cartesian coordinates.
    """
    return get_random_spin((d,d,d,4))

@njit
def get_random_spin(shape):
    """Generate uniformly-distributed random unit spin vectors.

    Parameters
    ----------
    shape : tuple of int
        Shape of the output array (excluding the trailing spin-component axis).

    Returns
    -------
    ndarray, shape ``shape + (3,)``
        Array of unit vectors sampled uniformly on the 2-sphere.
    """
    phi = np.random.uniform(0, 2*np.pi, shape)
    theta = np.arccos(np.random.uniform(-1, 1, shape))
    temp = np.zeros(shape+(3,))
    temp[..., 0] = np.cos(phi) * np.sin(theta)
    temp[..., 1] = np.sin(phi) * np.sin(theta)
    temp[..., 2] = np.cos(theta)
    return temp

@njit
def get_random_spin_single():
    """Return a single random unit spin vector sampled uniformly on the 2-sphere.

    Returns
    -------
    ndarray, shape (3,)
        Unit vector in Cartesian coordinates.
    """
    phi = np.random.uniform(0, 2*np.pi)
    theta = np.arccos(np.random.uniform(-1, 1))
    temp = np.zeros(3)
    temp[0] = np.cos(phi) * np.sin(theta)
    temp[1] = np.sin(phi) * np.sin(theta)
    temp[2] = np.cos(theta)
    return temp


@njit
def indices(i,j,k,u,d):
    """Return nearest-neighbour indices for sublattice *u* at site (i, j, k).

    For each sublattice u the three inter-cell nearest neighbours are listed
    (the three intra-cell neighbours are the other sublattices in the same
    unit cell).  Periodic boundary conditions are applied with period *d*.

    Parameters
    ----------
    i, j, k : int
        Unit-cell indices along the three FCC directions.
    u : int
        Sublattice index (0–3).
    d : int
        Linear system size.

    Returns
    -------
    ndarray, shape (3, 4)
        Each row is ``[i', j', k', u']`` for one neighbour.
    """
    if u == 0:
        return np.array([[np.mod(i-1, d), j, k, 1], [i, np.mod(j-1, d), k, 2], [i, j, np.mod(k-1, d), 3]])
    if u == 1:
        return np.array([[np.mod(i+1, d), j, k, 0],[np.mod(i+1, d), np.mod(j-1, d), k, 2], [np.mod(i+1, d), j, np.mod(k-1, d), 3]])
    if u == 2:
        return np.array([[i, np.mod(j+1, d), k, 0], [np.mod(i-1, d), np.mod(j+1, d), k, 1], [i, np.mod(j+1, d), np.mod(k-1, d), 3]])
    if u == 3:
        return np.array([[i, j, np.mod(k+1, d), 0], [np.mod(i-1, d), j, np.mod(k+1, d), 1], [i, np.mod(j-1, d), np.mod(k+1, d), 2]])

@njit
def project(s, u):
    """Project a global Cartesian spin vector onto local coordinates for sublattice *u*.

    Parameters
    ----------
    s : ndarray, shape (3,)
        Spin vector in global Cartesian frame.
    u : int
        Sublattice index (0–3).

    Returns
    -------
    ndarray, shape (3,)
        Components (Sx_local, Sy_local, Sz_local) along the local axes.
    """
    temp = np.zeros(3)
    temp[0] = np.dot(s, x[u])
    temp[1] = np.dot(s, y[u])
    temp[2] = np.dot(s, z[u])
    return temp

@njit
def localdot(k1, k2, Jxx, Jyy, Jzz):
    """Anisotropic dot product in the local frame: Jxx*x·x + Jyy*y·y + Jzz*z·z.

    Parameters
    ----------
    k1, k2 : ndarray, shape (3,)
        Spin vectors in local coordinates.
    Jxx, Jyy, Jzz : float
        Exchange couplings along local x, y, z axes.

    Returns
    -------
    float
    """
    a, b, c = k1
    d, e, f = k2
    return Jxx*a*d+ Jyy*b*e + Jzz*c*f
@njit
def dot(k1, k2):
    """Standard three-component dot product.

    Parameters
    ----------
    k1, k2 : ndarray, shape (3,)

    Returns
    -------
    float
    """
    a, b, c = k1
    d, e, f = k2
    return  (a*d+b*e) +c*f

@njit
def energy_single_site_NN(con, i, j, k, u, Jxx, Jyy, Jzz):
    """Nearest-neighbour exchange energy contribution from site (i,j,k,u).

    Sums the anisotropic dot product over all six nearest neighbours
    (3 intra-cell + 3 inter-cell) and divides by 2 to avoid double-counting.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    i, j, k, u : int
        Site indices.
    Jxx, Jyy, Jzz : float
        Exchange couplings in local frame.

    Returns
    -------
    float
    """
    sum = 0.0
    for v in range(4):
        if not v == u:
            sum += localdot(con[i,j,k,u], con[i,j,k, v], Jxx, Jyy, Jzz)
    ind = indices(i,j,k,u, con.shape[0])
    for g in ind:
        sum += localdot(con[i,j,k,u], con[g[0], g[1], g[2],g[3]], Jxx, Jyy, Jzz)
    return sum/2

@njit
def energy_single_site(con, Jxx, Jyy, Jzz, gx, gy, gz, h, n, i, j, k, u):
    """Total single-site energy: NN exchange plus Zeeman coupling.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    Jxx, Jyy, Jzz : float
        Anisotropic exchange couplings.
    gx, gy, gz : float
        g-tensor components in local frame.
    h : float
        Applied magnetic field magnitude.
    n : ndarray, shape (3,)
        Unit vector along the field direction.
    i, j, k, u : int
        Site indices.

    Returns
    -------
    float
        Exchange energy minus Zeeman energy at this site.
    """
    mag = dot(x[u], h*n) * gx * con[i,j,k,u,0] + dot(z[u], h*n) *gz * con[i,j,k,u,2] + dot(y[u], h*n) *gy * h**3 * (n[1]**3-3*n[0]**2*n[1]) *con[i,j,k,u,1]
    energy = energy_single_site_NN(con, i, j, k, u, Jxx, Jyy, Jzz)
    return energy - mag

@njit
def NN_field(con, i, j, k, u, Jxx, Jyy, Jzz):
    """Effective molecular field from nearest neighbours at site (i,j,k,u).

    Each neighbour spin is weighted by (Jxx, Jyy, Jzz) component-wise
    in the local frame.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    i, j, k, u : int
        Site indices.
    Jxx, Jyy, Jzz : float
        Exchange couplings.

    Returns
    -------
    ndarray, shape (3,)
        Molecular field in local coordinates (divided by 2).
    """
    sum = np.zeros(3)
    for v in range(4):
        if not v == u:
            temp = np.copy(con[i,j,k,v])
            temp[0] = Jxx * temp[0]
            temp[1] = Jyy * temp[1]
            temp[2] = Jzz * temp[2]
            sum += temp

    ind = indices(i,j,k,u, con.shape[0])
    for g in ind:
        temp = np.copy(con[g[0], g[1], g[2],g[3]])
        temp[0] = Jxx * temp[0]
        temp[1] = Jyy * temp[1]
        temp[2] = Jzz * temp[2]
        sum += temp
    return sum/2

@njit
def get_deterministic_angle(con, Jxx, Jyy, Jzz, gx, gy, gz, h, n, i, j, k, u):
    """Compute the optimal spin direction from the local molecular field.

    Returns the unit vector that minimises the energy at site (i,j,k,u)
    given the current configuration of its neighbours and the applied field.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    Jxx, Jyy, Jzz : float
        Anisotropic exchange couplings.
    gx, gy, gz : float
        g-tensor components.
    h : float
        Field magnitude.
    n : ndarray, shape (3,)
        Field direction unit vector.
    i, j, k, u : int
        Site indices.

    Returns
    -------
    ndarray, shape (3,)
        Optimal spin direction (unit vector), or zero vector if the field vanishes.
    """
    temp = NN_field(con, i, j, k, u, Jxx, Jyy, Jzz)
    mag = dot(z[u], h*n) * (np.array([gx,0,gz])) + gy * h**3 * (n[1]**3-3*n[0]**2*n[1]) * np.array([0,1,0])
    temp = -temp + mag
    if not np.linalg.norm(temp) == 0:
        return temp/np.linalg.norm(temp)
    else:
        return temp

@njit
def single_sweep(con, n, d, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec, T):
    """Perform *n* Metropolis Monte Carlo sweeps over the full lattice.

    Each sweep visits every site once and proposes a random spin update.
    Accepted according to the Metropolis criterion at temperature *T*.

    Parameters
    ----------
    con : ndarray
        Spin configuration (modified in-place).
    n : int
        Number of full sweeps.
    d : int
        Linear system size.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    gx, gy, gz : float
        g-tensor components.
    h : float
        Field magnitude.
    hvec : ndarray, shape (3,)
        Field direction unit vector.
    T : float
        Temperature.

    Returns
    -------
    int
        Always returns 0.
    """
    enconold = 0.0
    for i in range(n):
        for j in range(d):
            for k in range(d):
                for l in range(d):
                    for s in range(4):
                        temp = np.copy(con[j,k,l,s])
                        con[j,k,l,s] = get_random_spin_single()
                        new = energy_single_site(con, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec, j, k, l, s)
                        deltaE = new - enconold
                        if deltaE < 0 or np.random.uniform(0,1) < np.exp(-deltaE/T):
                            enconold = new
                        else:
                            con[j,k,l,s] = temp
    return 0

@njit
def deterministic_sweep(con, n, d, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec):
    """Iterative deterministic energy-minimisation sweep.

    Each site is aligned to the direction that minimises its energy given
    its neighbours, repeated *n* times over the full lattice.

    Parameters
    ----------
    con : ndarray
        Spin configuration (modified in-place).
    n : int
        Number of full sweeps.
    d : int
        Linear system size.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    gx, gy, gz : float
        g-tensor components.
    h : float
        Field magnitude.
    hvec : ndarray, shape (3,)
        Field direction unit vector.

    Returns
    -------
    int
        Always returns 0.
    """
    for i in range(n):
        for j in range(d):
            for k in range(d):
                for l in range(d):
                    for s in range(4):
                        con[j,k,l,s] = get_deterministic_angle(con, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec, j, k, l, s)

    return 0

@njit
def annealing_schedule(x):
    """Exponential cooling schedule: T(x) = exp(-x).

    Parameters
    ----------
    x : float
        Schedule parameter.

    Returns
    -------
    float
    """
    return np.exp(-x)


@njit
def anneal(d, Target, Tinit, ntemp, nsweep, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec):
    """Full simulated-annealing run followed by deterministic minimisation.

    Initialises a random configuration, performs Metropolis sweeps at
    logarithmically-spaced temperatures from *Tinit* down to
    *Tinit * 10^Target*, and finishes with extensive deterministic sweeps.

    Parameters
    ----------
    d : int
        Linear system size.
    Target : float
        Log10 of the ratio T_final / T_init (negative means cooling).
    Tinit : float
        Initial temperature.
    ntemp : int
        Number of temperature steps.
    nsweep : int
        Number of MC sweeps per temperature.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    gx, gy, gz : float
        g-tensor components.
    h : float
        Field magnitude.
    hvec : ndarray, shape (3,)
        Field direction unit vector.

    Returns
    -------
    ndarray
        Optimised spin configuration.
    """
    con = initialize_con(d)

    x = Tinit*np.logspace(0, Target, ntemp)

    for i in x:
        print(i)
        single_sweep(con, nsweep, d, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec, i)
    deterministic_sweep(con, 1000000, d, Jxx, Jyy, Jzz, gx, gy, gz, h, hvec)
    return con

# FCC primitive lattice vectors (rows of r)
r = np.array([[0,1/2,1/2],[1/2,0,1/2],[1/2,1/2,0]])

# Sublattice basis positions within the conventional cubic cell (relative to sublattice 0)
NN = np.array([[-1/4,-1/4,-1/4],[-1/4,1/4,1/4],[1/4,-1/4,1/4],[1/4,1/4,-1/4]])/2-np.array([-1/4,-1/4,-1/4])/2



def magnetization(con):
    """Compute the total magnetization per site.

    Parameters
    ----------
    con : ndarray
        Spin configuration.

    Returns
    -------
    ndarray, shape (3,)
        Magnetization vector (sum of spins normalised by number of sites, factor 1/2 for spin-1/2).
    """
    mag = contract('ijkus->s', con)
    return mag/(con.shape[0]**3*4)/2
@njit
def realcoords(con):
    """Map lattice indices to real-space Cartesian coordinates.

    Parameters
    ----------
    con : ndarray
        Spin configuration (used only for its shape).

    Returns
    -------
    ndarray, same shape as *con*
        Real-space position of each site.
    """
    d = con.shape[0]
    rcoord = np.zeros(con.shape)
    for a in range(d):
        for b in range(d):
            for c in range(d):
                for x in range(4):
                    rcoord[a,b,c,x] = a*r[0]+b*r[1]+c*r[2]+NN[x]
    return rcoord


def spin_q_e(con, rcoord, q):
    """Fourier transform of spins evaluated at a 1-D array of wavevectors *q*.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates (from :func:`realcoords`).
    q : ndarray, shape (nq, 3)
        Wavevectors.

    Returns
    -------
    ndarray, shape (nq, 3)
        Complex Fourier-transformed spin components.
    """
    d = con.shape[0]
    ffact = np.exp(1j*contract('ik, xyzuk->ixyzu',q,rcoord))
    S = contract('ixyzu, xyzus->is',ffact,con)
    S = S / np.sqrt(d ** 3 * 4)
    return S

def SSSF_q_e(con, rcoord, q):
    """Static spin structure factor S^{ab}(q) for a 1-D array of wavevectors.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.
    q : ndarray, shape (nq, 3)
        Wavevectors.

    Returns
    -------
    ndarray, shape (nq, 3, 3)
        Real-valued structure-factor tensor at each q.
    """
    A = spin_q_e(con, rcoord, q)
    B = spin_q_e(con, rcoord, -q)
    return np.real(contract('ia, ib->iab',A,B))


def spin_q(con, rcoord, q):
    """Fourier transform of spins for a 2-D grid of wavevectors.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.
    q : ndarray, shape (n1, n2, 3)
        2-D grid of wavevectors.

    Returns
    -------
    ndarray, shape (n1, n2, 3)
        Complex Fourier-transformed spin components.
    """
    d = con.shape[0]
    ffact = np.exp(1j*contract('ijk, xyzuk->ijxyzu',q,rcoord))
    S = contract('ijxyzu, xyzus->ijs',ffact,con)
    S = S / np.sqrt(d ** 3 * 4)
    return S

def SSSF_q(con, rcoord, q):
    """Static spin structure factor S^{ab}(q) for a 2-D grid of wavevectors.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.
    q : ndarray, shape (n1, n2, 3)
        2-D grid of wavevectors.

    Returns
    -------
    ndarray, shape (3, 3, n1, n2)
        Real-valued structure-factor tensor.
    """
    A = spin_q(con, rcoord, q)
    B = spin_q(con, rcoord, -q)
    return np.real(contract('ija, ijb->abij',A,B))


def SSSF(con, rcoord, nK, filename, n):
    """Compute the full SSSF on a 2-D reciprocal-space grid and save to disk.

    All six independent components of S^{ab}(q) are saved as text files
    and plotted via :func:`SSSFGraphHHL`.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.
    nK : int
        Number of grid points along each reciprocal-space direction.
    filename : str
        Base path/name for output files.
    n : ndarray, shape (3,)
        Field direction (used to select the reciprocal-space cut).
    """
    H = np.linspace(-2.5, 2.5, nK)
    L = np.linspace(-2.5, 2.5, nK)
    A, B = np.meshgrid(H, L)
    if (n == np.array([0,0,1])).all():
        K = hkztoK(A, B)
    else:
        K = hnhltoK(A, B)
    K = K.reshape((nK*nK,3))
    S = SSSF_q_e(con, rcoord, K)
    f1 = filename + "Sxx_local"
    f2 = filename + "Syy_local"
    f3 = filename + "Szz_local"
    f4 = filename + "Sxy_local"
    f5 = filename + "Sxz_local"
    f6 = filename + "Syz_local"
    S = contract('ijab->abij',S.reshape((nK, nK,3,3)))

    np.savetxt(f1 + '.txt', S[0,0])
    np.savetxt(f2 + '.txt', S[1,1])
    np.savetxt(f3 + '.txt', S[2,2])
    np.savetxt(f4 + '.txt', S[0,1])
    np.savetxt(f5 + '.txt', S[0,2])
    np.savetxt(f6 + '.txt', S[1,2])
    SSSFGraphHHL(S[0, 0], f1, 2.5, 2.5)
    SSSFGraphHHL(S[1, 1], f2, 2.5, 2.5)
    SSSFGraphHHL(S[2, 2], f3, 2.5, 2.5)
    SSSFGraphHHL(S[0, 1], f4, 2.5, 2.5)
    SSSFGraphHHL(S[0, 2], f5, 2.5, 2.5)
    SSSFGraphHHL(S[1, 2], f6, 2.5, 2.5)

# Reciprocal-lattice vectors for the FCC Brillouin zone
BasisBZA = np.array([2*np.pi*np.array([-1,1,1]),2*np.pi*np.array([1,-1,1]),2*np.pi*np.array([1,1,-1])])

def ordering_q_slice(con, rcoord, ind):
    """Find the ordering wavevector for spin component *ind* (0=x, 1=y, 2=z).

    Scans the first Brillouin zone and returns the q that maximises
    S^{ind,ind}(q).

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.
    ind : int
        Local spin component index (0, 1, or 2).

    Returns
    -------
    ndarray, shape (m, 3)
        Ordering wavevectors in Cartesian reciprocal-space coordinates.
    """
    K = genBZ(101)
    S = np.abs(SSSF_q_e(con, rcoord, K))
    Szz = S[:,ind,ind]
    max = np.max(Szz)
    if max < 1e-13:
        qzz = np.array([np.NaN, np.NaN, np.NaN])
    else:
        indzz = np.array([])
        tempindzz = np.where(Szz==max)[0]
        indzz = np.concatenate((indzz, tempindzz))
        indzz = np.array(indzz.flatten(),dtype=int)
        qzz = np.unique(np.mod(K[indzz],1),axis=0)
    if qzz.shape == (3,):
        qzz = qzz.reshape(1,3)
    qzz = contract('ij,jk->ik', qzz, BasisBZA)
    return qzz

def ordering_q(con, rcoord):
    """Find ordering wavevectors for all three spin components.

    Concatenates results from :func:`ordering_q_slice` for the x, y, z
    local components.

    Parameters
    ----------
    con : ndarray
        Spin configuration.
    rcoord : ndarray
        Real-space coordinates.

    Returns
    -------
    ndarray, shape (n, 3)
        Ordering wavevectors for all components.
    """
    temp = np.concatenate((ordering_q_slice(con, rcoord, 0),ordering_q_slice(con, rcoord, 1),ordering_q_slice(con, rcoord, 2)))
    return temp


def plottetrahedron(x,y,z, ax, down=1, a=0.3, ap=1):
    """Draw a filled tetrahedron in a 3-D matplotlib axes.

    Parameters
    ----------
    x, y, z : int
        Unit-cell indices.
    ax : Axes3D
        Matplotlib 3-D axes object.
    down : {1, -1}
        +1 for "up" tetrahedron, -1 for "down".
    a : float
        Face transparency (alpha).
    ap : float
        Vertex transparency (unused after cleanup).
    """
    center = x*r[0]+y*r[1]+z*r[2]
    coords = center + down*NN
    if down==1:
        c = (59/256, 137/256, 255/256)
    else:
        c = (42/256, 232/256, 137/256)
    ax.plot_trisurf(coords[:,0], coords[:,1], coords[:,2],triangles=[[0,1,2],[0,1,3],[0,2,3],[1,2,3]], edgecolor=[[0.1,0.1,0.1]], linewidth=1, alpha=a, shade=True, color=c)

def plottetrahedron_blank(x,y,z, ax, down=1):
    """Draw a wireframe (transparent) tetrahedron in 3-D.

    Parameters
    ----------
    x, y, z : int
        Unit-cell indices.
    ax : Axes3D
        Matplotlib 3-D axes.
    down : {1, -1}
        Tetrahedron orientation.
    """
    center = x*r[0]+y*r[1]+z*r[2]
    coords = center + down*NN
    ax.plot_trisurf(coords[:,0], coords[:,1], coords[:,2],triangles=[[0,1,2],[0,1,3],[0,2,3],[1,2,3]], edgecolor=[[0.1,0.1,0.1]], linewidth=1, shade=False, alpha=0)


def magnitude(A):
    """Euclidean magnitude of a 3-component vector *A*."""
    return np.sqrt(A[0]**2+A[1]**2+A[2]**2)

def plotgaugebond(x,y,z,ax):
    """Visualise gauge-bond arrows emanating from a tetrahedron centre.

    Parameters
    ----------
    x, y, z : int
        Unit-cell indices.
    ax : Axes3D
        Matplotlib 3-D axes.
    """
    center = x*r[0]+y*r[1]+z*r[2]
    center = center + np.array([1/4,1/4,1/4])/2
    coords = (NN+np.array([-1/4,-1/4,-1/4])/2)*2
    ax.quiver(center[0],center[1],center[2],coords[0,0],coords[0,1],coords[0,2])


def graphconfig(con):
    """Full 3-D visualisation of a spin configuration on the pyrochlore lattice.

    Draws filled tetrahedra and overlays spin arrows (converted from local to
    global Cartesian coordinates).  Saves the figure to ``test_monte_carlo.png``.

    Parameters
    ----------
    con : ndarray
        Spin configuration in local coordinates.
    """
    d = con.shape[0]
    ax = plt.axes(projection='3d')
    ax.set_axis_off()
    coord = np.zeros((4*d*d*d,3))
    spin = np.zeros((4*d*d*d,3))
    d = con.shape[0]
    for i in range(d):
        for j in range(d):
            for k in range(d):
                plottetrahedron(i,j,k,ax)
                for u in range(4):
                    coord[i*d*d*4+j*d*4+k*4+u] = i*r[0]+j*r[1]+k*r[2]+NN[u]
                    spin[i * d * d * 4 + j * d * 4 + k * 4 + u] = con[i,j,k,u,0]*x[u]+con[i,j,k,u,1]*y[u]+con[i,j,k,u,2]*z[u]

    spin = spin*0.5

    ax.scatter(coord[:,0], coord[:,1], coord[:,2])
    ax.quiver(coord[:,0], coord[:,1], coord[:,2],spin[:,0], spin[:,1], spin[:,2], color='red', length=0.3)
    plt.savefig("test_monte_carlo.png")
    plt.show()


def plothexagon(a, ax, color):
    """Plot a hexagonal plaquette in 3-D.

    Parameters
    ----------
    a : ndarray, shape (6, 3)
        Vertices of the hexagon.
    ax : Axes3D
        Matplotlib 3-D axes.
    color : color-like
        Face colour.
    """
    ax.plot_trisurf(a[:,0], a[:,1], a[:,2],triangles=[[0,1,2],[0,2,3],[0,3,4],[0,4,5]], linewidth=1, alpha=0.8, shade=False, color=color)
def graphdownpyrochlore(con, ax):
    """Draw filled 'down' tetrahedra for a list of unit-cell coordinates."""
    d = con.shape[0]
    for i in range(d):
        plottetrahedron(con[i,0], con[i,1], con[i,2],ax)

def graphuppyrochlore(con, ax):
    """Draw filled 'up' tetrahedra for a list of unit-cell coordinates."""
    d = con.shape[0]
    for i in range(d):
        plottetrahedron(con[i,0], con[i,1], con[i,2],ax, -1)

def graphdownpyrochlore_blank(con, ax):
    """Draw wireframe 'down' tetrahedra for a list of unit-cell coordinates."""
    d = con.shape[0]
    for i in range(d):
        plottetrahedron_blank(con[i,0], con[i,1], con[i,2],ax)

def graphuppyrochlore_blank(con, ax):
    """Draw wireframe 'up' tetrahedra for a list of unit-cell coordinates."""
    d = con.shape[0]
    for i in range(d):
        plottetrahedron_blank(con[i,0], con[i,1], con[i,2],ax, -1)

def graphallgaugebond(con, ax):
    """Draw gauge-bond arrows for all unit cells listed in *con*."""
    d = con.shape[0]
    for i in range(d):
        plotgaugebond(con[i,0], con[i,1], con[i,2],ax)




def phase_diagram(nK, sites, nT, nSweep, h, hvec, filename):
    """Compute an MC phase diagram in the (Jx, Jz) plane (MPI-parallel).

    For each (Jx, Jz) point an annealing run determines the ground state,
    which is classified by its magnetization pattern.

    Parameters
    ----------
    nK : int
        Number of grid points along each coupling axis.
    sites : int
        Linear system size.
    nT : int
        Number of temperature steps in the annealing schedule.
    nSweep : int
        Number of MC sweeps per temperature.
    h : float
        Applied field magnitude.
    hvec : ndarray, shape (3,)
        Field direction.
    filename : str
        Base path/name for saving the phase diagram.
    """
    Jx = np.linspace(-1, 1, nK)
    Jz = np.linspace(-1, 1, nK)
    phase = np.zeros((nK,nK))
    tol = 1e-6

    
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    nb = nK/size

    left = int(rank*nb)
    right = int((rank+1)*nb)
    currsize = right-left

    currJx = Jx[left:right]

    sendtemp = np.zeros((currsize, nK), dtype=np.float64)
    rectemp = None
    if rank == 0:
        rectemp = np.zeros((nK, nK), dtype=np.float64)

    for i in range(currsize):
        for j in range(nK):
            con = np.copy(anneal(sites, -10, 1, nT, nSweep, currJx[i], 1, Jz[j], 0.01, 4e-4, 1, h, hvec))
            mag = abs(magnetization(con))
            if mag[0] > tol:
                sendtemp[i,j] = 0
            elif mag[2] > tol:
                sendtemp[i,j] = 1
            elif (mag<tol).all():
                if currJx[i] + Jz[j] > 0:
                    sendtemp[i,j] = 2
                else:
                    sendtemp[i,j] = 3

    sendcounts = np.array(comm.gather(sendtemp.shape[0] * sendtemp.shape[1], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)

    if rank == 0:
        np.savetxt(filename+'.txt', rectemp)
        plt.contourf(Jx, Jz, rectemp.T)
        plt.xlabel(r'$J_x$')
        plt.ylabel(r'$J_z$')
        plt.savefig(filename+ '.png')
        plt.clf()
    return 0

# Standard field direction unit vectors
h111 = np.array([1,1,1])/np.sqrt(3)   # [111] direction
h110 = np.array([1,1,0])/np.sqrt(2)   # [110] direction
h001 = np.array([0,0,1])              # [001] direction


def monte_SSSF(filename, Jxx, Jyy, Jzz, h, n, gx, gy, gz, d, Target, Tinit, ntemp, nsweep):
    """Run a full MC annealing, then compute and save the SSSF to HDF5.

    Saves the spin configuration, real-space positions, ordering wavevectors,
    magnetization, and full SSSF data.

    Parameters
    ----------
    filename : str
        Base path/name for output files.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Field magnitude.
    n : ndarray, shape (3,)
        Field direction.
    gx, gy, gz : float
        g-tensor components.
    d : int
        Linear system size.
    Target, Tinit : float
        Annealing temperature parameters.
    ntemp : int
        Number of temperature steps.
    nsweep : int
        MC sweeps per temperature.
    """
    con = np.copy(anneal(d, Target, Tinit, ntemp, nsweep, Jxx, Jyy, Jzz, gx, gy, gz, h, n))
    rcoord = realcoords(con)
    f = h5py.File(filename+".h5", 'w')
    f.create_dataset("spins", data=con)
    f.create_dataset("positions", data=rcoord)
    f.close()
    A = ordering_q(con, rcoord)
    np.savetxt(filename+"ordering_q.txt", A)
    M = magnetization(con)
    np.savetxt(filename+"magnetization.txt",M)
    SSSF(con, rcoord, 100, filename, n)

def scan_line(dirname, Jxx, Jyy, Jzz, hmin, hmax, nScan, n, gx, gy, gz, d, Target, Tinit, ntemp, nsweep):
    """MPI-parallel field scan: run MC + SSSF at each field value.

    Parameters
    ----------
    dirname : str
        Output directory.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    hmin, hmax : float
        Field range endpoints.
    nScan : int
        Number of field points.
    n : ndarray, shape (3,)
        Field direction.
    gx, gy, gz : float
        g-tensor components.
    d : int
        Linear system size.
    Target, Tinit : float
        Annealing temperature parameters.
    ntemp : int
        Number of temperature steps.
    nsweep : int
        MC sweeps per temperature.
    """
    hs = np.linspace(hmin, hmax,nScan)
    pathlib.Path(dirname).mkdir(parents=True, exist_ok=True)
    dirString = ""
    if (n==np.array([0,0,1])).all():
        dirString = "001"
    elif (n==np.array([1,1,0])/np.sqrt(2)).all():
        dirString = "110"
    else:
        dirString = "111"

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    nb = nScan/size

    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currH = hs[leftK:rightK]


    for i in range(currsizeK):
        filename = dirname+"h_"+dirString+"/h="+str(currH[i])+"/"
        pathlib.Path(filename).mkdir(parents=True, exist_ok=True)
        monte_SSSF(filename, Jxx, Jyy, Jzz, currH[i], n, gx, gy, gz, d, Target, Tinit, ntemp, nsweep)

def scan_all(n, L):
    """Run field scans for several Jpm values.

    Parameters
    ----------
    n : ndarray, shape (3,)
        Field direction unit vector.
    L : int
        Linear system size.
    """
    scan_line('./monte_carlo_files/Jpm_0.3/', -0.6, 1, -0.6, 0, 1, 20, n, 0, 0, 1, L, -9, 1, 250, 100000)
    scan_line('./monte_carlo_files/Jpm_-0.3/', 0.6, 1, 0.6, 0, 1, 20, n, 0, 0, 1, L, -9, 1, 250, 100000)
    scan_line('./monte_carlo_files/Jpm_0.1/', -0.2, 1, -0.2, 0, 1, 20, n, 0, 0, 1, L, -9, 1, 250, 100000)
    scan_line('./monte_carlo_files/Jpm_-0.1/', 0.2, 1, 0.2, 0, 1, 20, n, 0, 0, 1, L, -9, 1, 250, 100000)
