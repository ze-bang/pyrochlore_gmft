"""Z2 gauge flux computation on the pyrochlore lattice.

This module constructs gauge connection matrices A_pi for different
flux configurations (pi-flux, 0-flux, mixed) on the pyrochlore lattice
and computes Z2 fluxes through the four types of hexagonal plaquettes
(labeled A=012, B=123, C=230, D=301).

The pyrochlore dual lattice is FCC, so each tetrahedron has 12 nearest
neighbours and 4 types of flux rings. Each ring involves 3 tetrahedra
and 6 gauge bonds. The flux through a ring is the product of gauge
connection factors around the hexagonal plaquette.

Flux configurations are parameterized by integers n1, n2 which select
0 or pi flux on each ring type. Different magnetic field directions
([111], [110], [001]) impose different symmetry constraints on the
allowed flux patterns.
"""
import numpy as np
from opt_einsum import contract


def indexRule(K, unitCell):
    """Map a lattice site to its sublattice index within the unit cell.

    Uses modular arithmetic on the second and third coordinates to
    determine the equivalent sublattice position.

    Args:
        K: 3-component integer lattice vector (e1, e2, e3).
        unitCell: 4x3 array of sublattice positions in the unit cell.

    Returns:
        3-component array [0, K2%2, K3%2] identifying the sublattice.
    """
    K1, K2, K3 = K
    return np.array([0, K2%2, K3%2])


def getIndex(K, unitCell):
    """Find which sublattice index (0-3) a site belongs to.

    Args:
        K: 3-component sublattice position (from indexRule).
        unitCell: 4x3 array of sublattice positions.

    Returns:
        Integer sublattice index (0, 1, 2, or 3).
    """
    for i in range(4):
        if (K == unitCell[i]).all():
            return i


def calFlux(site, A_pi, unitCell):
    """Compute the Z2 flux through all 12 hexagonal plaquettes around a tetrahedron.

    Each tetrahedron has 6 edges, each contributing to 2 flux rings,
    giving 12 total. These are grouped into 4 types (A, B, C, D) with
    3 rings each:
        A (012): rings in the plane perpendicular to [1,1,1]
        B (123): rings in the plane perpendicular to [-1,-1,1]
        C (230): rings in the plane perpendicular to [-1,1,-1]
        D (301): rings in the plane perpendicular to [1,-1,-1]

    Each hexagonal ring involves 3 tetrahedra and accumulates gauge
    phases A_pi[sublattice, bond] around the loop.

    Args:
        site: 3-component integer vector (e1, e2, e3) of the tetrahedron.
        A_pi: 4x4 gauge connection matrix A_pi[sublattice, bond].
        unitCell: 4x3 array of sublattice positions in the unit cell.

    Returns:
        fluxs: 4x3 array where fluxs[ring_type, instance] gives the
               accumulated gauge phase for each of the 12 rings.
    """

    rings = np.array([[[[0,0,0], [0, 1, 0]], [[1, -1, 0], [2, 0, 0]], [[0, -1, 0], [1, 2, 0]]],
                      [[[0,0,0], [0, 2, 0]], [[-1, 1, 0], [1, 0, 0]], [[-1, 0, 0], [2, 1, 0]]],
                      [[[0,0,0], [1, 2, 0]], [[0, 1, 0], [0, 1, 0]], [[1, 0, 0], [2, 0, 0]]],

                      [[[0,0,0], [1, 2, 0]], [[0, 1, -1], [3, 1, 0]], [[1, 0, -1], [2, 3, 0]]],
                      [[[0,0,0], [1, 3, 0]], [[0, -1, 1], [2, 1, 0]], [[1, -1, 0], [3, 2, 0]]],
                      [[[0,0,0], [2, 3, 0]], [[-1, 0, 1], [1, 2, 0]], [[-1, 1, 0], [3, 1, 0]]],

                      [[[0,0,0], [0, 2, 0]], [[0, 1, -1], [3, 0, 0]], [[0, 0, -1], [2, 3, 0]]],
                      [[[0,0,0], [0, 3, 0]], [[0, -1, 1], [2, 0, 0]], [[0, -1, 0], [3, 2, 0]]],
                      [[[0,0,0], [2, 3, 0]], [[0, 0, 1], [0, 2, 0]], [[0, 1, 0], [3, 0, 0]]],

                      [[[0,0,0], [0, 1, 0]], [[1, 0, -1], [3, 0, 0]], [[0, 0, -1], [1, 3, 0]]],
                      [[[0,0,0], [0, 3, 0]], [[-1, 0, 1], [1, 0, 0]], [[-1, 0, 0], [3, 1, 0]]],
                      [[[0,0,0], [1, 3, 0]], [[0, 0, 1], [0, 1, 0]], [[1, 0, 0], [3, 0, 0]]]])

    fluxs = np.zeros((4,3))

    for i in range(12):
        a = i // 3
        b = i % 3
        # if i % 3 == 0:
            # print("Begins flux ring of type " + FluxString[a])
        for j in range(3):
            temp = getIndex(indexRule(site + rings[i,j,0], unitCell), unitCell)
            # if j == 2:
            #     print("A"+str(temp)+str(rings[i,j,1,0])+" + A"+str(temp)+str(rings[i,j,1,1]), end=";")
            # else:
            #     print("A"+str(temp)+str(rings[i,j,1,0])+" + A"+str(temp)+str(rings[i,j,1,1])+" + ", end="")
            for k in range(2):
                fluxs[a, b] = fluxs[a, b] + (-1)**k * A_pi[temp, rings[i,j,1,k]]
        # print("")

    # fluxs = np.mod(fluxs, 2*np.pi)
    # fluxs = np.where(fluxs > np.pi, fluxs-2*np.pi, fluxs)
    return fluxs

def totalFlux(unitCell, A_pi):
    """Compute total flux through all plaquettes for all sublattices.

    Args:
        unitCell: 4x3 array of sublattice positions.
        A_pi: 4x4 gauge connection matrix.

    Returns:
        4x4x3 array of fluxes, reduced to [0, 2*pi] range.
    """
    A = np.zeros((4,4,3))
    for i in range(4):
        A[i] = calFlux(unitCell[i], A_pi, unitCell)
    return np.mod(A,2*np.pi)




def constructA_pi_110(Fluxs):
    """Construct the gauge connection matrix for [110] field direction.

    Builds a 4x4 gauge connection matrix A_pi from the flux configuration,
    respecting the symmetry constraints of the [110] field direction.

    Args:
        Fluxs: 4-component array [A, B, C, D] of flux values through
               each ring type.

    Returns:
        Tuple of (M, n1, n2) where M is the 4x4 gauge matrix mod 2*pi
        and n1, n2 are integer flux indices.
    """
    A00, A01, A02, n1, n2 = A_init110(Fluxs)

    A03 = A00

    A10 = A00
    A20 = A00
    A30 = A00

    A11 = A01 + n1*np.pi
    A21 = A01 + n2*np.pi
    A31 = A01 + (n1+n2) * np.pi

    A12 = A02
    A22 = A02 + n2*np.pi
    A32 = A02 + n2*np.pi

    A13 = A03
    A23 = A03
    A33 = A03
    M =  np.array([[A00, A01, A02, A03],
                     [A10, A11, A12, A13],
                     [A20, A21, A22, A23],
                     [A30, A31, A32, A33]])
    return np.mod(M, 2*np.pi), n1, n2

def A_init110(Fluxs):
    """Initialize gauge parameters for the [110] direction.

    Args:
        Fluxs: 4-component flux array [A, B, C, D].

    Returns:
        Array [A00, A01, A02, n1, n2] of initial gauge values and flux indices.
    """
    A, B, C, D = Fluxs
    A00 = 0
    A01 = 0
    A02 = 0
    n1 = int(A / np.pi)
    n2 = int(B / np.pi)
    return np.array([A00, A01, A02, n1,n2])

def constructA_pi_001(Fluxs):
    """Construct the gauge connection matrix for [001] field direction.

    Builds a 4x4 gauge connection matrix A_pi from the flux configuration,
    respecting the symmetry constraints of the [001] field direction
    where flux types satisfy A=D and B=C.

    Args:
        Fluxs: 4-component array [A, B, C, D] of flux values.

    Returns:
        Tuple of (M, n1, 0) where M is the 4x4 gauge matrix mod 2*pi,
        or -1 if the flux configuration is invalid.
    """
    try:
        A00, n1 = A_init001(Fluxs)
    except (ValueError, TypeError):
        return -1

    A01 = A00
    A02 = A00
    A03 = A00

    A10 = A00
    A20 = A00
    A30 = A00

    A11 = A01 + n1*np.pi
    A21 = A01 + n1*np.pi
    A31 = A01

    A12 = A02
    A22 = A02 + n1*np.pi
    A32 = A02 + n1*np.pi

    A13 = A03
    A23 = A03
    A33 = A03

    M = np.array([[A00, A01, A02, A03],
                     [A10, A11, A12, A13],
                     [A20, A21, A22, A23],
                     [A30, A31, A32, A33]])
    return np.mod(M, 2*np.pi), n1, 0

def A_init001(Fluxs):
    """Initialize gauge parameters for the [001] direction.

    For [001] symmetry, the constraints are A=D and B=C.

    Args:
        Fluxs: 4-component flux array [A, B, C, D].

    Returns:
        Tuple (A00, n1) of initial gauge value and flux index.
    """
    A, B, C, D = Fluxs
    A00 = 0
    n1 = int(A/ np.pi)
    return A00, n1

def constructA_pi_111(Fluxs):
    """Construct the gauge connection matrix for [111] field direction.

    Builds a 4x4 gauge connection matrix A_pi from the flux configuration,
    respecting the symmetry constraints of the [111] field direction
    where C=D.

    Args:
        Fluxs: 4-component array [A, B, C, D] of flux values.

    Returns:
        Tuple of (M, n1, 0) where M is the 4x4 gauge matrix mod 2*pi.
    """
    A00, A01, n1 = A_init111(Fluxs)

    A02 = A01
    A03 = A01

    A10 = A00
    A20 = A00
    A30 = A00

    A13 = A03
    A23 = A03
    A33 = A03

    A11 = A01 + n1*np.pi
    A21 = A01 + n1*np.pi
    A31 = A01

    A12 = A02
    A22 = A02 + n1*np.pi
    A32 = A02 + n1*np.pi

    M = np.array([[A00, A01, A02, A03],
                     [A10, A11, A12, A13],
                     [A20, A21, A22, A23],
                     [A30, A31, A32, A33]])
    return np.mod(M, 2*np.pi), n1, 0


def A_init111(Fluxs):
    """Initialize gauge parameters for the [111] direction.

    For [111] symmetry, the constraint is C=D.

    Args:
        Fluxs: 4-component flux array [A, B, C, D].

    Returns:
        Array [A00, A01, n1] of initial gauge values and flux index.
    """
    A, B, C, D = Fluxs
    A00 = 0
    A01 = 0
    n1 = int(A / np.pi)
    return np.array([A00,A01, n1])

def generateflux111(n1):
    """Generate a flux configuration for [111] field direction.

    All four ring types have the same flux n1*pi.

    Args:
        n1: Integer flux index (0 for 0-flux, 1 for pi-flux).

    Returns:
        4-component flux array [A, B, C, D] mod 2*pi.
    """
    A = n1*np.pi
    B= A
    C= A
    D= A
    return np.mod(np.array([A,B,C,D]), 2*np.pi)

def generateflux001(n1, n2):
    """Generate a flux configuration for [001] field direction.

    Flux types satisfy A=D=n1*pi and B=C=n2*pi.

    Args:
        n1: Integer flux index for ring types A and D.
        n2: Integer flux index for ring types B and C.

    Returns:
        4-component flux array [A, B, C, D] mod 2*pi.
    """
    # A = 2 * C + n1 * np.pi
    # B = 2 * C - n2 * np.pi
    # D = C + (n1 - n2) * np.pi
    A = n1*np.pi
    D = A
    B = n2*np.pi
    C = B
    return np.mod(np.array([A,B,C,D]), 2*np.pi)

def generateflux110(n1, n2):
    """Generate a flux configuration for [110] field direction.

    Flux types satisfy A=B=n1*pi and C=D=n2*pi.

    Args:
        n1: Integer flux index for ring types A and B.
        n2: Integer flux index for ring types C and D.

    Returns:
        4-component flux array [A, B, C, D] mod 2*pi.
    """
    A = n1 * np.pi
    B = A
    C = n2 * np.pi
    D = C
    return np.mod(np.array([A,B,C,D]), 2*np.pi)

