"""Helper module for the pyrochlore GMFT code.

Provides lattice constants and sublattice geometry, Brillouin-zone path
generation and high-symmetry points, coordinate transforms between
scattering-plane labels (h,h,l) etc. and Cartesian reciprocal-space
vectors, numerical integration quadratures (Gauss–Legendre, trapezoidal,
Simpson, Monte Carlo), symmetry-equivalence class analysis for
mean-field ansätze, mean-field parameter builders for various field
directions, and plotting helpers for 2-D BZ overlays.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import numba as nb
from opt_einsum import contract
import math
from core.flux_stuff import *
# import pyrochlore_exclusive_boson as pyeb
# import matplotlib.pyplot as plt
def factors(n, nK):
    for i in range(1, int(n**0.5) + 1):
        if n % i == 0 and n / i <= nK:
            return n / i, i

graphres=25

chi_A = np.array([[[0,1,1,1],
                  [1,0,-1,-1],
                  [1,-1,0,-1],
                  [1,-1,-1,0]],
                  [[0, -1, 1, 1],
                   [-1, 0, 1, 1],
                   [1, 1, 0, -1],
                   [1, 1, -1, 0]],
                  [[0, -1, -1, 1],
                   [-1, 0, -1, 1],
                   [-1, -1, 0, 1],
                   [1, -1, 1, 0]],
                  [[0, 1, -1, 1],
                   [1, 0, 1, -1],
                   [-1, 1, 0, 1],
                   [1, -1, 1, 0]]
                  ])

xipicell = np.array([[[1,1,1,1],[1,-1,1,1],[1,-1,-1,1],[1,1,-1,1]],[[1,-1,-1,-1],[1,1,-1,-1],[1,1,1,-1],[1,-1,1,-1]]])
# Reciprocal-lattice basis vectors for the FCC Brillouin zone (Cartesian, units of 2π/a)
BasisBZA = np.array([2*np.pi*np.array([-1,1,1]),2*np.pi*np.array([1,-1,1]),2*np.pi*np.array([1,1,-1])])
def magnitude(vector):
    temp = np.einsum('i,ik->k', vector, BasisBZA)
    return np.linalg.norm(temp)

def magnitude_bi(vector1, vector2):
    # temp1 = np.einsum('i,ik->k', vector1, BasisBZA)
    # temp2 = np.einsum('i,ik->k', vector2, BasisBZA)
    temp1 = vector1
    temp2 = vector2
    return np.linalg.norm(temp1-temp2)

e0 = np.array([0,0,0])
e1 = np.array([0,1,1])/2
e2 = np.array([1,0,1])/2
e3 = np.array([1,1,0])/2


b0 = np.pi * np.array([1, 1, 1])
b1 = np.pi * np.array([-1, 1, 1])
b2 = np.pi * np.array([1, -1, 1])
b3 = np.pi * np.array([1, 1, -1])

zppz = np.array([0, np.pi, np.pi, 0])
pzzp = np.array([np.pi, 0, 0, np.pi])

# High-symmetry points for the FCC Brillouin zone (Cartesian reciprocal-space coordinates)
Gamma = np.array([0, 0, 0])
Gammap = 4 * np.pi * np.array([1, 0, 0])
K = 2 * np.pi * np.array([3/4, -3/4, 0])
W = 2 * np.pi * np.array([1, -1/2, 0])
X = 2 * np.pi * np.array([1, 0, 0])

L = np.pi * np.array([1, 1, 1])
U = 2 * np.pi * np.array([1/4, 1/4, 1])
W1 = 2 * np.pi * np.array([0, 1/2, 1])
X1 = 2 * np.pi * np.array([0, 0, 1])

stepN = magnitude_bi(U, W1)/graphres
# print(np.einsum('i,ik->k',W,BasisBZA),np.einsum('i,ik->k',K,BasisBZA),np.einsum('i,ik->k',X,BasisBZA) )
@nb.njit
def repcoord(a, b, c):
    return a*b1+b*b2+c*b3




# Local [111] axes for each sublattice (unit vectors pointing from the sublattice site
# toward the centre of its tetrahedron)
z = np.array([np.array([1,1,1])/np.sqrt(3), np.array([1,-1,-1])/np.sqrt(3), np.array([-1,1,-1])/np.sqrt(3), np.array([-1,-1,1])/np.sqrt(3)])
# Local transverse x-axes (perpendicular to z within the mirror plane of each sublattice)
x = np.array([[-2,1,1],[-2,-1,-1],[2,1,-1], [2,-1,1]])/np.sqrt(6)
# Sublattice position vectors within the conventional unit cell
e = np.array([e0,e1,e2,e3])
@nb.njit
def neta(alpha):
    if alpha == 0:
        return 1
    else:
        return -1

def telltime(sec):
    hours = math.floor(sec/3600)
    sec = sec-hours*3600
    minus = math.floor(sec/60)
    sec = int(sec - minus * 60)
    return str(hours) + ':' + str(minus) + ':' + str(sec)


def gaussian(mu, tol):
    return np.exp(-np.power( - mu, 2) / (2 * np.power(tol, 2)))


def cauchy(mu, tol):
    return tol/(mu**2+tol**2)/np.pi

def bose(beta, omega):
    if beta == 0:
        return np.zeros(omega.shape)
    else:
        # Handle large beta*omega to prevent overflow
        beta_omega = beta * omega
        # For large positive values, exp(x) - 1 ≈ exp(x), so 1/(exp(x)-1) ≈ exp(-x)
        result = np.zeros_like(omega)
        
        # Where beta*omega is small enough, use the standard formula
        small_mask = beta_omega < 700  # exp(700) is near the overflow limit
        result[small_mask] = 1/(np.exp(beta_omega[small_mask])-1)
        
        # Where beta*omega is large, use the approximation
        large_mask = beta_omega >= 700
        result[large_mask] = np.exp(-beta_omega[large_mask])
        
        # Handle the case where omega is zero (if any)
        zero_mask = omega == 0
        if np.any(zero_mask):
            result[zero_mask] = 0
            
        return result

# Compute the sublattice polarisation form-factor matrix g_{ij}(q) = z_i · z_j - (z_i · q̂)(z_j · q̂).
# The short name `g` matches the standard physics notation (see e.g. Savary & Balents).
def g(q):
    M = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            if not np.dot(q,q) == 0:
                M[i,j] = np.dot(z[i], z[j]) - np.dot(z[i],q) * np.dot(z[j],q)/ np.dot(q,q)
            else:
                M[i, j] = np.dot(z[i], z[j]) 
    return M

def gx(q):
    M = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            if not np.dot(q,q) == 0:
                M[i,j] = np.dot(x[i], x[j]) - np.dot(x[i],q) * np.dot(x[j],q)/ np.dot(q,q)
            else:
                M[i, j] = 0
    return M

def gTransverse(q):
    Transverse = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            if not np.dot(q,q) == 0:
                Transverse[i,j] = - np.dot(z[i],q) * np.dot(z[j],q)/ np.dot(q,q)
            else:
                Transverse[i, j] = 0
    M = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            M[i, j] = np.dot(z[i], z[j])
    return M, Transverse


def gSF(q, v):
    M = np.zeros((4,4))
    a = np.cross(q, v)
    a = a/np.linalg.norm(a)
    for i in range(4):
        for j in range(4):
            M[i,j] = contract('a,a, b, b->',z[i], a, z[j], a)
    return M

def gNSF(q, v):
    M = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            M[i,j] = contract('a,a, b, b->',z[i], v, z[j], v)
    return M

def gNSFx(q, v):
    M = np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            M[i,j] = contract('a,a, b, b->',x[i], v, x[j], v)
    return M

# Nearest-neighbour displacement vectors from the sublattice site to the shared vertex,
# with sign convention NN[α] = −e_α (negated sublattice positions in the primitive cell)
NN = -np.array([np.array([1 / 4, 1 / 4, 1 / 4]), np.array([1 / 4, -1 / 4, -1 / 4]), np.array([-1 / 4, 1 / 4, -1 / 4]), np.array([-1 / 4, -1 / 4, 1 / 4])])

# NNminus[i,j] = NN[i] - NN[j]: displacement differences used in Fourier phase factors
NNminus = np.zeros((4,4,3), dtype=float)
for i in range(4):
    for j in range(4):
        NNminus[i,j,:] = NN[i]-NN[j]


# NNplus[i,j] = NN[i] + NN[j]: displacement sums used in anomalous (pairing) Fourier phase factors
NNplus = np.zeros((4,4,3), dtype=float)
for i in range(4):
    for j in range(4):
        NNplus[i,j,:] = NN[i]+NN[j]

def genmask(b):
    a = np.sum(np.where((b==0)|(b==1), 1, 0))
    if a == 3:
        return 1/8
    if a == 2:
        return 1/4
    if a == 1:
        return 1/2
    else:
        return 1

def applymask(b):
    return np.apply_along_axis(genmask, 1, b)


def setdiff3d(a1, a2):
    a1_rows = a1.view([('', a1.dtype)] * a1.shape[1])
    a2_rows = a2.view([('', a2.dtype)] * a2.shape[1])
    return np.setdiff1d(a1_rows, a2_rows).view(a1.dtype).reshape(-1, a1.shape[1])

def indextoignore(a1, a2):
    a1_temp = np.copy(a1, order='C')
    a2_temp = np.copy(a2, order='C')
    a1_rows = a1_temp.view([('', np.float64)] * a1_temp.shape[1])
    a2_rows = a2_temp.view([('', np.float64)] * a2_temp.shape[1])
    return np.array(np.where(np.in1d(a1_rows, a2_rows)==True)[0], dtype=int)

def indextoignore_tol(a1, a2, tol):
    dex = np.array([],dtype =int)
    for i in a2:
        temp = np.linalg.norm(a1 - i, axis=1)
        tempdex = np.array(np.where(temp <= tol)[0], dtype=int)
        dex = np.concatenate((dex, tempdex))
    return dex


# @nb.njit
def genBZ(d, m=1):
    """Generate a uniform grid of k-points in the first Brillouin zone.

    Parameters
    ----------
    d : int
        Number of grid points along each reciprocal-lattice direction.
    m : float, optional
        Upper bound of the grid in each direction (default 1, i.e. one BZ).

    Returns
    -------
    np.ndarray, shape (N, 3)
        Array of k-points (in reduced coordinates), augmented with all
        high-symmetry points from ``genALLSymPointsBare``.
    """
    dj = d*1j
    b = np.mgrid[0:m:dj, 0:m:dj, 0:m:dj].reshape(3,-1).T
    b = np.concatenate((b,genALLSymPointsBare()))
    return b


# def genBZfolded(d):
#     d = d*1j
#     b = np.mgrid[0:1:d, 0:1:d, 0:1:d].reshape(3,-1)
#     temp = contract('ij, ik->jk', b, BasisBZA)
#     return temp


@nb.njit
def step(mu):
    if mu == 0:
        return np.array([0,0,0])
    if mu == 1:
        return np.array([1,0,0])
    if mu == 2:
        return np.array([0,1,0])
    if mu == 3:
        return np.array([0,0,1])




# Static gauge field A_{π} encoding the π-flux ansatz on each unit-cell plaquette.
# Rows index the unit-cell sublattice, columns the bond direction.
A_pi = np.array([[0,0,0,0],
                  [0,np.pi,0,0],
                  [0,np.pi,np.pi,0],
                  [0,0,np.pi,0]])

# Permutation matrices encoding how sublattice indices are exchanged under
# the three non-trivial translations of the magnetic (π-flux) unit cell.
piunitcell = np.array([
    [[1,0,0,0],
     [0,1,0,0],
     [0,0,1,0],
     [0,0,0,1]],
    [[1,0,0,0],
     [0,1,0,0],
     [0,0,1,0],
     [0,0,0,1]],
    [[0,1,0,0],
     [1,0,0,0],
     [0,0,0,1],
     [0,0,1,0]],
    [[0,0,1,0],
     [0,0,0,1],
     [1,0,0,0],
     [0,1,0,0]]
])

def FFphase_setup(Flux):
    dim = int(2*np.pi/np.abs(Flux))
    pi3unitcellCoord = np.zeros((dim**2,3))

    for i in range(dim):
        for j in range(dim):
            pi3unitcellCoord[dim*i+j] = [0, i, j]

    pi3unitcellCoord_r2_shifted = np.mod(pi3unitcellCoord + [0, 1, 0], dim)
    pi3unitcellCoord_r3_shifted = np.mod(pi3unitcellCoord + [0, 0, 1], dim)

    p3unitcell_r2 = np.zeros((dim**2,dim**2))
    p3unitcell_r3 = np.zeros((dim**2,dim**2))

    for i in range(dim**2):
        for j in range(dim**2):
            p3unitcell_r2[i,j] = (pi3unitcellCoord_r2_shifted[j] == pi3unitcellCoord[i]).all()
            p3unitcell_r3[i,j] = (pi3unitcellCoord_r3_shifted[j] == pi3unitcellCoord[i]).all()

    pi3unitcell = np.array([
        np.eye(dim**2),
        np.eye(dim**2),
        p3unitcell_r2,
        p3unitcell_r3
    ])


    A_pi_p3 = np.zeros((dim**2,4))
    A_pi_p3[:,0] = 0
    A_pi_p3[:,3] = 0
    for i in range(dim**2):
        A_pi_p3[i, 1] = -Flux*(pi3unitcellCoord[i,1]-pi3unitcellCoord[i,2])
        A_pi_p3[i, 2] = -Flux*pi3unitcellCoord[i,2]

    A_pi_rs_traced_p3 = np.zeros((dim**2,4,4))
    for i in range(dim**2):
        for j in range(4):
            for k in range(4):
                A_pi_rs_traced_p3[i,j,k] = np.real(np.exp(1j * (A_pi_p3[i,j] - A_pi_p3[i,k])))

    A_pi_rs_traced_pp_p3 = np.zeros((dim**2,4,4))


    for i in range(dim**2):
        for j in range(4):
            for k in range(4):
                A_pi_rs_traced_pp_p3[i,j,k] = np.real(np.exp(1j * (A_pi_p3[i,j] + A_pi_p3[i,k])))


    A_pi_rs_rsp_p3 = np.zeros((dim**2,dim**2,4,4))

    for i in range(dim**2):
        for j in range(dim**2):
            for k in range(4):
                for l in range(4):
                    A_pi_rs_rsp_p3[i,j,k,l] = np.real(np.exp(1j * (A_pi_p3[i,k] - A_pi_p3[j,l])))


    A_pi_rs_rsp_pp_p3 = np.zeros((dim**2,dim**2,4,4))

    for i in range(dim**2):
        for j in range(dim**2):
            for k in range(4):
                for l in range(4):
                    A_pi_rs_rsp_pp_p3[i,j,k,l] = np.real(np.exp(1j * (A_pi_p3[i,k] + A_pi_p3[j,l])))
    return pi3unitcell, A_pi_p3, pi3unitcellCoord, A_pi_rs_traced_p3, A_pi_rs_traced_pp_p3, A_pi_rs_rsp_p3, A_pi_rs_rsp_pp_p3


piunitcellCoord = np.array([[0,0,0],[0,1,0],[0,0,1],[0,1,1]])



# Off-diagonal mask (1 everywhere except the diagonal): used to select inter-sublattice terms
notrace = np.ones((4,4))-np.diag([1,1,1,1])

A_pi_rs_traced = np.zeros((4,4,4))


for i in range(4):
    for j in range(4):
        for k in range(4):
            A_pi_rs_traced[i,j,k] = np.real(np.exp(1j * (A_pi[i,j] - A_pi[i,k])))


A_pi_rs_traced_pp = np.zeros((4,4,4))


for i in range(4):
    for j in range(4):
        for k in range(4):
            A_pi_rs_traced_pp[i,j,k] = np.real(np.exp(1j * (A_pi[i,j] + A_pi[i,k])))


A_pi_rs_rsp = np.zeros((4,4,4,4))

for i in range(4):
    for j in range(4):
        for k in range(4):
            for l in range(4):
                A_pi_rs_rsp[i,j,k,l] = np.real(np.exp(1j * (A_pi[i,k] - A_pi[j,l])))


A_pi_rs_rsp_pp = np.zeros((4,4,4,4))

for i in range(4):
    for j in range(4):
        for k in range(4):
            for l in range(4):
                A_pi_rs_rsp_pp[i,j,k,l] = np.real(np.exp(1j * (A_pi[i,k] + A_pi[j,l])))


@nb.njit
def findS(r):
    for i in range (4):
        if np.all(r == unitCell(i)):
            return i
    return -1


@nb.njit
def unitCell(mu):
    if mu == 0:
        return np.array([0,0,0])
    if mu == 1:
        return np.array([0,1,0])
    if mu == 2:
        return np.array([0,0,1])
    if mu == 3:
        return np.array([0,1,1])


def drawLine(A, B, stepN):
    """Return an array of evenly spaced points along the line from *A* to *B*.

    The number of points is determined by ``|A - B| / stepN``.

    Parameters
    ----------
    A, B : array_like, shape (3,)
        Start and end points in reciprocal space.
    stepN : float
        Approximate spacing between successive points.

    Returns
    -------
    np.ndarray, shape (num, 3)
    """
    N = magnitude_bi(A, B)
    num = int(N/stepN)
    temp = np.linspace(A, B, num)
    return temp


@nb.njit
def NNtest(mu):
    if mu == 0:
        return np.array([0, 0, 0])/2
    if mu == 1:
        return np.array([0, 1, 1])/2
    if mu == 2:
        return np.array([1, 0, 1])/2
    if mu == 3:
        return np.array([1, 1, 0])/2

@nb.njit
def b(mu):
    if mu == 0:
        return b1
    if mu == 1:
        return b2
    if mu == 2:
        return b3



def obliqueProj(W):
    M = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            M[i][j] = np.dot([i], BasisBZA[j])

    y = contract('j,ij->i', W, BasisBZA)
    A = np.array(np.matmul(np.linalg.inv(M), y))
    return A

#Path to 1-10
GammaX = drawLine(Gamma, X, stepN)
XGammap = drawLine(X, Gammap, stepN)
XW = drawLine(X, W, stepN)
WK = drawLine(W, K, stepN)
KGamma = drawLine(K, Gamma, stepN)

#Path to 111 and then 001
GammaL = drawLine(Gamma, L, stepN)
LU = drawLine(L, U, stepN)
UW1 = drawLine(U, W1, stepN)
W1X1 = drawLine(W1, X1, stepN)
X1Gamma = drawLine(X1, Gamma, stepN)

gGamma1 = 0
gX = magnitude_bi(Gamma, X)
gW = gX + magnitude_bi(X, W)
gK = gW + magnitude_bi(W, K)

gGamma2 = gK + magnitude_bi(K, Gamma)
gL = gGamma2 + magnitude_bi(Gamma, L)
gU = gL + magnitude_bi(L, U)
gW1 = gU + magnitude_bi(U, W1)
gX1 = gW1 + magnitude_bi(W1, X1)
gGamma3 = gX1 + magnitude_bi(X1, Gamma)

graphGammaX = np.linspace(gGamma1, gX, len(GammaX))
graphXW = np.linspace(gX, gW, len(XW))
graphWK = np.linspace(gW, gK, len(WK))
graphKGamma = np.linspace(gK, gGamma2, len(KGamma))
graphGammaL = np.linspace(gGamma2, gL, len(GammaL))
graphLU = np.linspace(gL, gU, len(LU))
graphUW1 = np.linspace(gU, gW1, len(UW1))
graphW1X1 = np.linspace(gW1, gX1, len(W1X1))
graphX1Gamma = np.linspace(gX1, gGamma3, len(X1Gamma))

def msp(items):
  '''Yield the permutations of `items` where items is either a list
  of integers representing the actual items or a list of hashable items.
  The output are the unique permutations of the items given as a list
  of integers 0, ..., n-1 that represent the n unique elements in
  `items`.

  Examples
  ========

  # >>> for i in msp('xoxox'):
  # ...   print(i)

  [1, 1, 1, 0, 0]
  [0, 1, 1, 1, 0]
  [1, 0, 1, 1, 0]
  [1, 1, 0, 1, 0]
  [0, 1, 1, 0, 1]
  [1, 0, 1, 0, 1]
  [0, 1, 0, 1, 1]
  [0, 0, 1, 1, 1]
  [1, 0, 0, 1, 1]
  [1, 1, 0, 0, 1]

  Reference: "An O(1) Time Algorithm for Generating Multiset Permutations", Tadao Takaoka
  https://pdfs.semanticscholar.org/83b2/6f222e8648a7a0599309a40af21837a0264b.pdf
  '''
  def visit(head):
      (rv, j) = ([], head)
      for i in range(N):
          (dat, j) = E[j]
          rv.append(dat)
      return rv

  u = list(set(items))
  E = list(reversed(sorted([u.index(i) for i in items])))
  N = len(E)
  # put E into linked-list format
  (val, nxt) = (0, 1)
  for i in range(N):
      E[i] = [E[i], i + 1]
  E[-1][nxt] = None
  head = 0
  afteri = N - 1
  i = afteri - 1
  yield visit(head)
  while E[afteri][nxt] is not None or E[afteri][val] < E[head][val]:
      j = E[afteri][nxt]  # added to algorithm for clarity
      if j is not None and E[i][val] >= E[j][val]:
          beforek = afteri
      else:
          beforek = i
      k = E[beforek][nxt]
      E[beforek][nxt] = E[k][nxt]
      E[k][nxt] = head
      if E[k][val] < E[head][val]:
          i = k
      afteri = E[i][nxt]
      head = k
      yield visit(head)


def permute(G):
    B = []
    for i in msp(G):
        B += [i]
    return B

def genALLSymPointsBare():
    d = 9 * 1j
    b = np.mgrid[0:1:d, 0:1:d, 0:1:d].reshape(3, -1).T
    return b
GammaALL = np.array([0, 0, 0])
KALL = np.array([[0.375, 0.375, 0],
                 [0.375, 0, 0.375],
                 [0, 0.375, 0.375],
                 [-0.375, 0.375, 0],
                 [-0.375, 0, 0.375],
                 [0, -0.375, 0.375],
                 [0.375, -0.375, 0],
                 [0.375, 0, -0.375],
                 [0, 0.375, -0.375],
                 [-0.375, -0.375, 0],
                 [-0.375, 0, -0.375],
                 [0, -0.375, -0.375]])
XALL = np.array([[0, 0.5, 0.5],
                 [0.5, 0, 0.5],
                 [0.5, 0.5, 0],
                 [0, -0.5, 0.5],
                 [-0.5, 0, 0.5],
                 [-0.5, 0.5, 0],
                 [0, 0.5, -0.5],
                 [0.5, 0, -0.5],
                 [0.5, -0.5, 0],
                 [0, -0.5, -0.5],
                 [-0.5, 0, -0.5],
                 [-0.5, -0.5, 0]])
WALL = np.array([[0.25, 0.25, 0.5],
                 [0.25, 0.5, 0.25],
                 [0.5, 0.25, 0.25],
                 [-0.25, 0.25, 0.5],
                 [-0.25, 0.5, 0.25],
                 [-0.5, 0.25, 0.25],
                 [0.25, -0.25, 0.5],
                 [0.25, -0.5, 0.25],
                 [0.5, -0.25, 0.25],
                 [0.25, 0.25, -0.5],
                 [0.25, 0.5, -0.25],
                 [0.5, 0.25, -0.25],
                 [-0.25, -0.25, 0.5],
                 [-0.25, -0.5, 0.25],
                 [-0.5, -0.25, 0.25],
                 [0.25, -0.25, -0.5],
                 [0.25, -0.5, -0.25],
                 [0.5, -0.25, -0.25],
                 [-0.25, 0.25, -0.5],
                 [-0.25, 0.5, -0.25],
                 [-0.5, 0.25, -0.25],
                 [-0.25, -0.25, -0.5],
                 [-0.25, -0.5, -0.25],
                 [-0.5, -0.25, -0.25]])
LALL = np.array([[1, 1, 1],
                 [-1, 1, 1],
                 [1, -1, 1],
                 [1, 1, -1],
                 [-1, -1, 1],
                 [-1, 1, -1],
                 [1, -1, -1],
                 [-1, -1, -1]])/2
UALL = np.array([[0.625, 0.625, 0.25],
                 [0.625, 0.25, 0.625],
                 [0.25, 0.625, 0.625],
                 [-0.625, 0.625, 0.25],
                 [-0.625, 0.25, 0.625],
                 [-0.25, 0.625, 0.625],
                 [0.625, -0.625, 0.25],
                 [0.625, -0.25, 0.625],
                 [0.25, -0.625, 0.625],
                 [0.625, 0.625, -0.25],
                 [0.625, 0.25, -0.625],
                 [0.25, 0.625, -0.625],
                 [-0.625, -0.625, 0.25],
                 [-0.625, -0.25, 0.625],
                 [-0.25, -0.625, 0.625],
                 [-0.625, 0.625, -0.25],
                 [-0.625, 0.25, -0.625],
                 [-0.25, 0.625, -0.625],
                 [0.625, -0.625, -0.25],
                 [0.625, -0.25, -0.625],
                 [0.25, -0.625, -0.625],
                 [-0.625, -0.625, -0.25],
                 [-0.625, -0.25, -0.625],
                 [-0.25, -0.625, -0.625]])

@nb.njit
def equi_class_111(K1, K2):
    if (K1 == K2).all() or (K1 == np.array([K2[2], K2[0], K2[1]])).all() or (K1 == np.array([K2[1], K2[2], K2[0]])).all()\
            or (K1 == np.array([K2[1], K2[0], K2[2]])).all() or (K1 == np.array([K2[0], K2[2], K2[1]])).all() or (K1 == np.array([K2[2], K2[1], K2[0]])).all():
        return True
    else:
        return False
def gen_equi_class_111(K1):
    A1 = K1[:, [2, 0, 1]]
    A2 = K1[:, [1, 2, 0]]
    A3 = K1[:, [1, 0, 2]]
    A4 = K1[:, [0, 2, 1]]
    A5 = K1[:, [2, 1, 0]]
    return np.unique(np.concatenate((K1,A1,A2,A3,A4,A5)),axis=0)
@nb.njit
def equi_class_110(K1, K2):
    if (K1 == K2).all() or (K1 == np.array([K2[1], K2[0], K2[2]])).all():
        return True
    else:
        return False
def gen_equi_class_110(K1):
    A1 = K1[:, [1, 0, 2]]
    return np.unique(np.concatenate((K1,A1)),axis=0)

@nb.njit
def equi_class_100(K1, K2):
    if (K1 == K2).all() or (K1 == np.array([K2[1], K2[0], K2[2]])).all() \
            or (K1 == np.mod(np.array([K2[0], K2[1], -K2[0]-K2[1]-K2[2]]),1)).all()\
            or (K1 == np.mod(np.array([K2[1], K2[0], -K2[0]-K2[1]-K2[2]]),1)).all():
        return True
    else:
        return False
def gen_equi_class_100(K1):
    temp1 = np.zeros(K1.shape)
    temp2 = np.zeros(K1.shape)
    temp1[:,0] = K1[:,0]
    temp2[:,1] = K1[:,1]
    A1 = K1[:, [1, 0, 2]]
    A2 = np.mod(K1 - temp1 - temp2,1)
    A3 = np.mod(K1[:, [1, 0, 2]] - temp1 - temp2,1)
    return np.unique(np.concatenate((K1,A1,A2,A3)),axis=0)

@nb.njit
def equi_class_0_flux(K1, K2):
    if (K1 == K2).all() or (K1==np.mod(K2+np.array([0,0,0.5]),1)).all() \
            or (K1 == np.mod(K2 + np.array([0, 0.5, 0]),1)).all() or (K1==K2+np.mod(np.array([0,0.5,0.5]),1)).all():
        return True
    else:
        return False
def gen_equi_class_0_flux(K1):
    A1 = K1 + np.array([0,0,0.5])
    A2 = K1 + np.array([0,0.5,0])
    A3 = K1 + np.array([0,0.5,0.5])
    return np.unique(np.concatenate((K1,A1,A2,A3)),axis=0)
@nb.njit
def equi_class_pi_flux(K1, K2):
    return False
def gen_equi_class_pi_flux(K1):
    return K1

@nb.njit
def equi_class_pp00_flux(K1, K2):
    if (K1 == K2).all() or (K1==np.mod(K2+np.array([0,0,0.5]),1)).all():
        return True
    else:
        return False
def gen_equi_class_pp00_flux(K1):
    A1 = K1 + np.array([0,0,0.5])
    return np.unique(np.concatenate((K1,A1)),axis=0)
@nb.njit
def equi_class_00pp_flux(K1, K2):
    if (K1 == K2).all() or (K1==np.mod(K2+np.array([0,0.5,0]),1)).all():
        return True
    else:
        return False
def gen_equi_class_00pp_flux(K1):
    A1 = K1 + np.array([0,0.5,0])
    return np.unique(np.concatenate((K1,A1)),axis=0)
@nb.njit
def equi_class_0pp0_flux(K1, K2):
    if (K1 == K2).all() or (K1==np.mod(K2+np.array([0,0.5,0]),1)).all():
        return True
    else:
        return False
def gen_equi_class_0pp0_flux(K1):
    A1 = K1 + np.array([0,0.5,0])
    return np.unique(np.concatenate((K1,A1)),axis=0)
@nb.njit
def equi_class_p00p_flux(K1, K2):
    if (K1 == K2).all() or (K1==np.mod(K2+np.array([0,0.5,0.5]),1)).all():
        return True
    else:
        return False
def gen_equi_class_p00p_flux(K1):
    A1 = K1 + np.array([0,0.5,0.5])
    return np.unique(np.concatenate((K1,A1)),axis=0)


@nb.njit('uint32(int32)')
def hash_32bit_4k(value):
    return (np.uint32(value) * np.uint32(27_644_437)) & np.uint32(0x0FFF)

@nb.njit(['int32[:](int32[:], int32[:])', 'int32[:](int32[::1], int32[::1])'])
def setdiff1d_nb_faster(arr1, arr2):
    out = np.empty_like(arr1)
    bloomFilter = np.zeros(4096, dtype=np.uint8)
    for j in range(arr2.size):
        bloomFilter[hash_32bit_4k(arr2[j])] = True
    cur = 0
    for i in range(arr1.size):
        # If the bloom-filter value is true, we know arr1[i] is not in arr2.
        # Otherwise, there is maybe a false positive (conflict) and we need to check to be sure.
        if bloomFilter[hash_32bit_4k(arr1[i])] and arr1[i] in arr2:
            continue
        out[cur] = arr1[i]
        cur += 1
    return out[:cur]
@nb.njit
def symmetry_equivalence(K, equi_relation):
    """Partition k-points into equivalence classes under a given symmetry.

    Parameters
    ----------
    K : np.ndarray, shape (N, 3)
        Array of k-points.
    equi_relation : callable(k1, k2) -> bool
        Numba-jitted function returning True when two k-points are equivalent.

    Returns
    -------
    representatives : np.ndarray, shape (M, 3)
        One representative k-point per equivalence class.
    """
    equiv_classes = []

    # Step 2: Find equivalence classes
    for i in range(K.shape[0]):
        x = K[i]
        added = False
        for equiv_class in equiv_classes:
            if equi_relation(x, equiv_class[0]):
                equiv_class.append(x)
                added = True
                break
        if not added:
            equiv_classes.append([x])
    representatives = np.zeros((len(equiv_classes),3),dtype=np.float64)
    for i in range(len(equiv_classes)):
        for j in range(3):
            representatives[i,j]=equiv_classes[i][0][j]

    return representatives


def determineEquivalence(n, flux):
    """Select the appropriate gauge construction for a given field direction.

    Parameters
    ----------
    n : array_like, shape (3,)
        Unit vector along the applied magnetic-field direction.
    flux : array_like
        Flux configuration parameters.

    Returns
    -------
    A_pi_here : np.ndarray
        Static gauge field.
    n1, n2 : int
        Discrete symmetry labels.
    """
    if (n == h110).all():
        A_pi_here, n1, n2 = constructA_pi_110(flux)
    elif (n == h111).all():
        A_pi_here, n1, n2 = constructA_pi_111(flux)
    elif (n == h001).all():
        A_pi_here, n1, n2 = constructA_pi_001(flux)
    return A_pi_here, n1, n2

def genALLSymPoints():
    d = 9 * 1j
    b = np.mgrid[-2*np.pi:2*np.pi:d, -2*np.pi:2*np.pi:d, -2*np.pi:2*np.pi:d].reshape(3, -1).T
    return b
def phase0(lams, minLams, pi):
    lamA, lamB = lams
    if np.all(lams < minLams):
        print("AFM Phase")
        return 0
    elif lamA < minLams[0]:
        print("PMu Phase")
        return 1+pi
    elif lamB < minLams[1]:
        print("PMu Phase")
        return -(1+pi)
    else:
        print("QSL Phase")
        print(3*(-1)**pi)
        return 3*(-1)**pi


def phaseMag(lams, minLams, pi):
    lamA, lamB = lams
    if np.all(lams < minLams):
        print("AFM Phase")
        return 0
    elif lamA - minLams[0] < 0:
        print("PMu Phase")
        return 1+pi
    elif lamB - minLams[1]< 0:
        print("PMu Phase")
        return -(1+pi)
    else:
        print("QSL Phase")
        print(3*(-1)**pi)
        return 3*(-1)**pi

def BZbasis(mu):
    if mu == 0:
        return np.pi*np.array([1,0,0])
    elif mu == 1:
        return np.pi*np.array([0,1,0])
    elif mu == 2:
        return np.pi*np.array([0,0,1])



def hnhltoK(H, L, K=0):
    """Convert (h, -h, l) scattering-plane coordinates to Cartesian k-vectors."""
    return np.einsum('ij,k->ijk',H, np.array([-0.5,0.5,0])) \
        + np.einsum('ij,k->ijk',L, np.array([0.5,0.5,0])) \
        + K*np.array([0.5,0.5,1])

def hhltoK(H, L, K=0):
    """Convert (h, h, l) scattering-plane coordinates to Cartesian k-vectors."""
    return np.einsum('ij,k->ijk',H, np.array([0.5,0.5,1])) \
        + np.einsum('ij,k->ijk',L, np.array([0.5,0.5,0])) \
        + K*np.array([-0.5,0.5,0])

def hkztoK(H, K, L=0):
    """Convert (h, k, 0) scattering-plane coordinates to Cartesian k-vectors."""
    return np.einsum('ij,k->ijk',H, np.array([0,0.5,0.5])) \
        + np.einsum('ij,k->ijk',K, np.array([0.5,0,0.5])) \
        + L*np.array([0.5, 0.5, 0])

def hhknktoK(H, K, L=0):
    """Convert (h, h+k, -k) scattering-plane coordinates to Cartesian k-vectors."""
    return np.einsum('ij,k->ijk',H, np.array([0.5,0.5,1])) \
        + np.einsum('ij,k->ijk',K, np.array([-0.5,0.5,0])) \
        + L*np.array([0.5,0.5,0])

def hnhkkn2ktoK(H, K, L=0):
    """Convert (-h, h+k, k-2k) scattering-plane coordinates to Cartesian k-vectors."""
    return np.einsum('ij,k->ijk',H, np.array([-0.5,0.5,0])) \
        + np.einsum('ij,k->ijk',K, np.array([-0.5,-0.5,1])) \
        + L*np.array([1,1,1])


def hknkL(H,K,L):
    hk = hhknktoK(H, K).reshape((len(H) * len(K), 3))
    return np.einsum('ik,l->lik', hk, np.ones(len(L))) \
        + np.einsum('i,l,k->lik',np.ones(len(H)*len(K)),L, np.array([0.5,0.5,0]))

def hk0L(H,K,L):
    hk = hkztoK(H, K).reshape((len(H)*len(K), 3))
    return np.einsum('ik,l->lik', hk, np.ones(len(L))) \
        + np.einsum('i,l,k->lik',np.ones(len(H)*len(K)),L, np.array([0.5,0.5,0]))

def hhlK(H,K,L):
    hk = hnhltoK(H, L).reshape((len(H) * len(L), 3))
    return np.einsum('ik,l->lik', hk, np.ones(len(K))) \
        + np.einsum('i,l,k->lik',np.ones(len(H)*len(L)), K, np.array([-0.5,0.5,0]))



def q_scaplane(K):
    tempB = np.array([np.array([-1,1,1]),np.array([1,-1,1]),np.array([1,1,-1])])
    temp = np.einsum('ij,jk->ik', K, tempB)
    return temp


def gangchen(mu):
    if mu == 0:
        return 2*np.pi*np.array([-1,1,1])
    elif mu == 1:
        return 2*np.pi*np.array([1,-1,1])



def twospinon_gangchen(H, L):
    return np.einsum('ij,k->ijk',H, gangchen(0)) + np.einsum('ij,k->ijk',L, gangchen(1))


h111=np.array([1,1,1])/np.sqrt(3)
h001=np.array([0,0,1])
h110 = np.array([1,1,0])/np.sqrt(2)
h1b10 = np.array([1,-1,0])/np.sqrt(2)
hb110 = np.array([-1,1,0])/np.sqrt(2)
h100 = np.array([1,0,0])

def beta1(t):
    return 0.9**t

def beta2(t):
    return 0.99**t


def size_non_h(A):
    sum = 0
    for i in range(len(A)):
        sum = sum + len(A[i])
    return sum

def non_h_unique(A):
    B = []
    for i in range(len(A)):
        unique = True
        for j in range(i+1, len(A)):
            if (A[i] == A[j]).all():
                unique = False
        if unique:
            B = B + [A[i]]
    return B

deltamin= 10
minLamK = 2

def gauss_quadrature_1D_pts(a, b, n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    gauss_pts = (b - a) / 2 * nodes + (b + a) / 2
    weights *= (b - a) / 2
    return gauss_pts, weights


def gauss_quadrature_3D_pts(a, b, c, d, e, g, n1, n2, n3):
    """Generate 3-D Gauss–Legendre quadrature points and weights.

    Parameters
    ----------
    a, b : float
        Integration limits along the first axis.
    c, d : float
        Integration limits along the second axis.
    e, g : float
        Integration limits along the third axis.
    n1, n2, n3 : int
        Number of quadrature nodes along each axis.

    Returns
    -------
    gauss_pts : np.ndarray, shape (n1*n2*n3, 3)
    weights   : np.ndarray, shape (n1*n2*n3,)
    """
    nodes1, weights1 = np.polynomial.legendre.leggauss(n1)
    nodes2, weights2 = np.polynomial.legendre.leggauss(n2)
    nodes3, weights3 = np.polynomial.legendre.leggauss(n3)

    amp = np.array([(b-a)/2,(d-c)/2,(g-e)/2])
    # Map nodes from the interval [-1, 1] to the interval [a, b]
    gauss_pts = contract('k, ik->ik',amp,np.array(np.meshgrid(nodes1, nodes2, nodes3)).reshape(3, -1).T) + np.array([(a+b)/2,(c+d)/2,(e+g)/2])
    weights = contract('i,j,k->ijk', weights1, weights2, weights3).ravel()
    weights *= 0.125 * (b - a) * (d - c) * (g - e)
    return gauss_pts, weights

def integrate(f, gauss_pts, weights, *args):
    integral_approximation = np.dot(weights, f(gauss_pts, *args))
    return integral_approximation

def integrate_fixed(f, weights, *args):
    integral_approximation = np.dot(weights, f(*args))
    return integral_approximation

def riemann_sum_3d_pts(a, b, c, d, p, q, n1, n2, n3):
    dx = (b - a) / n1
    dy = (d - c) / n2
    dz = (q - p) / n3
    xi = np.linspace(a,b,n1)
    yj = np.linspace(c,d,n2)
    zk = np.linspace(p,q,n3)
    pts = np.array(np.meshgrid(xi, yj, zk)).reshape(3, -1).T
    return pts, np.ones(n1*n2*n3)*dx*dy*dz

def monte_carlo_integration_3d_pts(a, b, c, d, p, q, n):
    volume = (b - a) * (d - c) * (q - p)

    x = np.random.uniform(a, b, n)
    y = np.random.uniform(c, d, n)
    z = np.random.uniform(p, q, n)

    pts = np.array(np.meshgrid(x, y, z)).reshape(3, -1).T
    return pts, np.ones(n**3)/(n**3)*volume

def simpsons_rule_3d_pts(a, b, c, d, p, q, n):
    dx = (b - a) / (2 * n)
    dy = (d - c) / (2 * n)
    dz = (q - p) / (2 * n)

    xi = np.linspace(a, b, 2 * n + 1)
    yj = np.linspace(c, d, 2 * n + 1)
    zk = np.linspace(p, q, 2 * n + 1)

    # Compute weights for each dimension
    weight_x = np.full_like(xi, 4)
    weight_x[::2] = 2
    weight_x[0] = weight_x[-1] = 1

    weight_y = np.full_like(yj, 4)
    weight_y[::2] = 2
    weight_y[0] = weight_y[-1] = 1

    weight_z = np.full_like(zk, 4)
    weight_z[::2] = 2
    weight_z[0] = weight_z[-1] = 1

    pts = np.array(np.meshgrid(xi, yj, zk)).reshape(3, -1).T
    weights = contract('i,j,k->ijk', weight_x, weight_y, weight_z).ravel()*dx*dy*dz/27

    return pts, weights

def trapezoidal_rule_1d_pts(a, b, n):
    xi = np.linspace(a, b, n + 1)

    dx = (b - a) / n

    weight_x = np.full_like(xi, 1)
    weight_x[0] = weight_x[-1] = 1/2

    weights = weight_x*dx
    return xi, weights

def trapezoidal_rule_3d_pts(a, b, c, d, p, q, n):
    """Generate 3-D composite trapezoidal-rule quadrature points and weights.

    Parameters
    ----------
    a, b : float
        Integration limits along x.
    c, d : float
        Integration limits along y.
    p, q : float
        Integration limits along z.
    n : int
        Number of sub-intervals per axis (yields (n+1)^3 points).

    Returns
    -------
    pts     : np.ndarray, shape ((n+1)**3, 3)
    weights : np.ndarray, shape ((n+1)**3,)
    """
    xi = np.linspace(a, b, n + 1)
    yj = np.linspace(c, d, n + 1)
    zk = np.linspace(p, q, n + 1)

    dx = (b - a) / n
    dy = (d - c) / n
    dz = (q - p) / n

    weight_x = np.full_like(xi, 1)
    weight_x[0] = weight_x[-1] = 1/2

    weight_y = np.full_like(yj, 1)
    weight_y[0] = weight_y[-1] = 1/2

    weight_z = np.full_like(zk, 1)
    weight_z[0] = weight_z[-1] = 1/2

    pts = np.array(np.meshgrid(xi, yj, zk)).reshape(3, -1).T
    weights = contract('i,j,k->ijk', weight_x, weight_y, weight_z).ravel()*dx*dy*dz
    return pts, weights

def HanYan_GS(Jpm, Jzz, h ,n ,flux):
    Jpm = -2*Jpm
    fluxN = np.array([z[3],z[0],z[1],z[2]])
    g = 3*Jpm**3/(2*Jzz**2) + 5*Jpm**2/(4*Jzz**2)*(contract('k,ik->i', h*n, fluxN))**2 + 5*Jpm**2/(4*Jzz**2)*(contract('k,ik->i', h*n, fluxN))**2
    return np.dot(g, np.cos(flux))/4

def HanYan_g(Jpm, Jzz, h ,n):
    # Jpm = -2*Jpm
    fluxN = np.array([z[3],z[0],z[1],z[2]])
    g = 3*Jpm**3/(2*Jzz**2) + 5*Jpm**2/(4*Jzz**2)*(contract('k,ik->i', h*n, fluxN))**2 + 5*Jpm**2/(4*Jzz**2)*(contract('k,ik->i', h*n, fluxN))**2
    return g

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    print(array[idx])
    return idx

def gen_gauge_configurations(A_pi_here):
    """Build all derived gauge-phase arrays from a given A_pi matrix.

    Computes the traced, plus-plus, cross-cell, and cross-cell-plus-plus
    exponential phase arrays needed by the GMFT Hamiltonian.

    Parameters
    ----------
    A_pi_here : np.ndarray, shape (n_cells, 4)
        Static gauge field for each magnetic unit cell.

    Returns
    -------
    A_pi_rs_traced_here     : np.ndarray
    A_pi_rs_traced_pp_here  : np.ndarray
    A_pi_rs_rsp_here        : np.ndarray
    A_pi_rs_rsp_pp_here     : np.ndarray
    """
    size = A_pi_here.shape[0]
    A_pi_rs_traced_here = np.zeros((size, 4, 4), dtype=np.complex128)
    for i in range(size):
        for j in range(4):
            for k in range(4):
                A_pi_rs_traced_here[i, j, k] = np.exp(1j * (A_pi_here[i, j] - A_pi_here[i, k]))
    A_pi_rs_traced_pp_here = np.zeros((size, 4, 4), dtype=np.complex128)
    for i in range(size):
        for j in range(4):
            for k in range(4):
                A_pi_rs_traced_pp_here[i, j, k] = np.exp(1j * (A_pi_here[i, j] + A_pi_here[i, k]))
    A_pi_rs_rsp_here = np.zeros((size, size, 4, 4), dtype=np.complex128)
    for i in range(size):
        for j in range(size):
            for k in range(4):
                for l in range(4):
                    A_pi_rs_rsp_here[i, j, k, l] = np.exp(1j * (A_pi_here[i, k] - A_pi_here[j, l]))
    A_pi_rs_rsp_pp_here = np.zeros((size, size, 4, 4), dtype=np.complex128)
    for i in range(size):
        for j in range(size):
            for k in range(4):
                for l in range(4):
                    A_pi_rs_rsp_pp_here[i, j, k, l] = np.exp(1j * (A_pi_here[i, k] + A_pi_here[j, l]))
    return A_pi_rs_traced_here, A_pi_rs_traced_pp_here, A_pi_rs_rsp_here, A_pi_rs_rsp_pp_here

def xi_mean_field_110(xi, n1, n2, n4, unitcellCoord):
    """Build the xi (on-site) mean-field parameter array for a [110] field direction."""
    size = len(unitcellCoord)
    xitemp = np.zeros((size, 4),dtype=complex)
    for i in range(size):
        xitemp[i] = np.array([xi[0,0], xi[0,1]*np.exp(1j*np.pi*(n1*unitcellCoord[i,1]+n2*unitcellCoord[i,2]))\
                                 , xi[0,1]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n4)), xi[0,3]])
    return xitemp
def xi_mean_field_111(xi, n1, n5, unitcellCoord):
    """Build the xi (on-site) mean-field parameter array for a [111] field direction."""
    size = len(unitcellCoord)
    xitemp = np.zeros((size, 4),dtype=complex)
    for i in range(size):
        xitemp[i] = np.array([xi[0,0], xi[0,1]*np.exp(1j*np.pi*n1*(unitcellCoord[i,1]*unitcellCoord[i,2]))\
                                 , xi[0,1]*np.exp(1j*np.pi*(n1*unitcellCoord[i,2]+n5)), xi[0,0]])
    return xitemp
def xi_mean_field_001(xi, n1, n2, n4, unitcellCoord):
    """Build the xi (on-site) mean-field parameter array for a [001] field direction."""
    size = len(unitcellCoord)
    xitemp = np.zeros((size, 4),dtype=complex)
    for i in range(size):
        xitemp[i] = np.array([xi[0,0], xi[0,1]*np.exp(1j*np.pi*n1*(unitcellCoord[i,1]+unitcellCoord[i,2]))\
                                 , xi[0,1]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n4)), xi[0,0]])
    return xitemp
def chi_mean_field_110(chi, n1, n2, n3, n4, unitcellCoord):
    """Build the chi (bond) mean-field parameter matrix for a [110] field direction."""
    size = len(unitcellCoord)
    chitemp = np.zeros((size, 4, 4),dtype=complex)
    for i in range(size):
        chi01 = chi[0,1]*np.exp(1j*np.pi*(n1*unitcellCoord[i,1]+n2*unitcellCoord[i,2]))
        chi02 = chi[0,1]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n4))
        chi03 = chi[0,3]
        chi12 = chi[1,2] * np.exp(1j*np.pi*n1*unitcellCoord[i,1])
        chi13 = chi[1, 3]*np.exp(1j*np.pi*(n1*unitcellCoord[i,1]+n2*unitcellCoord[i,2]))
        chi23 = chi[1, 3]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n3+n4))
        A = np.array([[chi[0,0], chi01, chi02, chi03],
                               [chi01, chi[0,0], chi12, chi13],
                               [chi01, chi12, chi[0,0], chi23],
                               [chi01, chi13, chi23,chi[0,0]]])
        chitemp[i] = A
    return chitemp
def chi_mean_field_111(chi, n1, n5, unitcellCoord):
    """Build the chi (bond) mean-field parameter matrix for a [111] field direction."""
    size = len(unitcellCoord)
    chitemp = np.zeros((size, 4, 4),dtype=complex)
    for i in range(size):
        chi01 = chi[0,1]*np.exp(1j*np.pi*n1*(unitcellCoord[i,1]+unitcellCoord[i,2]))
        chi02 = chi[0,1]*np.exp(1j*np.pi*(n1*unitcellCoord[i,2]+n5))
        chi03 = chi[0,1]*np.exp(1j*np.pi*n5)
        chi12 = chi[1,2] * np.exp(1j*np.pi*n1*unitcellCoord[i,1])
        chi13 = chi[1, 2]*np.exp(1j*np.pi*n1*(unitcellCoord[i,1]+unitcellCoord[i,2]))
        chi23 = chi[1, 2]*np.exp(1j*np.pi*(n1*unitcellCoord[i,2]+n5))
        chitemp[i] = np.array([[0, chi01, chi02, chi03],
                               [chi01, 0, chi12, chi13],
                               [chi01, chi12, 0, chi23],
                               [chi01, chi13, chi23,0]])
    return chitemp
def chi_mean_field_001(chi, n1, n2, n4, n5, unitcellCoord):
    """Build the chi (bond) mean-field parameter matrix for a [001] field direction."""
    size = len(unitcellCoord)
    chitemp = np.zeros((size, 4, 4),dtype=complex)
    for i in range(size):
        chi01 = chi[0,1]*np.exp(1j*np.pi*n1*(unitcellCoord[i,1]+unitcellCoord[i,2]))
        chi02 = chi[0,1]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n4))
        chi03 = chi[0,3]
        chi12 = chi[1,2] * np.exp(1j*np.pi*n1*unitcellCoord[i,1])
        chi13 = chi[0, 1]*np.exp(1j*np.pi*(n1*unitcellCoord[i,1]+n2*unitcellCoord[i,2]+n4+n5))
        chi23 = chi[0, 1]*np.exp(1j*np.pi*(n2*unitcellCoord[i,2]+n4))
        chitemp[i] = np.array([[0, chi01, chi02, chi03],
                               [chi01, 0, chi12, chi13],
                               [chi01, chi12, 0, chi23],
                               [chi01, chi13, chi23,0]])
    return chitemp
def xi_mean_field(n, xi, n1, n2, n4, n5, unitcellCoord):
    xi[0,0] = np.real(xi[0,0])
    if (n==h110).all():
        return xi_mean_field_110(xi, n1, n2, n4, unitcellCoord)
    elif (n==h111).all():
        return xi_mean_field_111(xi, n1, n5, unitcellCoord)
    else:
        return xi_mean_field_001(xi, n1, n2, n4, unitcellCoord)
def chi_mean_field(n, chi, n1, n2, n3, n4, n5, unitcellCoord):
    if (n==h110).all():
        return chi_mean_field_110(chi, n1, n2, n3, n4, unitcellCoord)
    elif (n==h111).all():
        return chi_mean_field_111(chi, n1, n5, unitcellCoord)
    else:
        return chi_mean_field_001(chi, n1, n2, n4, n5, unitcellCoord)
asize = 100
def plthhlfBZ(ax):
    Gamma = np.array([[0,0]])
    K = np.array([[3/4,0]])
    L = np.array([[0.5,0.5]])
    U = np.array([[1/4,1]])
    X = np.array([[0,1]])
    ax.scatter(Gamma[:,0], Gamma[:,1], zorder=10,s=asize)
    ax.scatter(K[:,0], K[:,1], zorder=10,s=asize)
    ax.scatter(U[:,0], U[:,1], zorder=10,s=asize)
    ax.scatter(L[:,0], L[:,1], zorder=10,s=asize)
    ax.scatter(X[:,0], X[:,1], zorder=10,s=asize)
    ax.text(Gamma[:,0]+0.05, Gamma[:,1]+0.05, r'$\Gamma$', zorder=10, color="w")
    ax.text(K[:,0]+0.05, K[:,1]+0.05, r'$K$', zorder=10, color="w")
    ax.text(U[:,0]+0.05, U[:,1]+0.05, r'$U$', zorder=10, color="w")
    ax.text(L[:,0]+0.05, L[:,1]+0.05, r'$L$', zorder=10, color="w")
    ax.text(X[:,0], X[:,1]+0.05, r'$X$', zorder=10, color="w")
    BZ = np.array([[3/4,0],
                   [1/4,1],
                   [-1/4,1],
                   [-3/4,0],
                   [-1/4,-1],
                   [1/4,-1],
                   [3/4,0]])
    ax.plot(BZ[:,0], BZ[:,1], '--', zorder=9, color='w')
def plthk0fBZ(ax):
    Gamma = np.array([[0,0]])
    K = np.array([[3/4,3/4]])
    W = np.array([[1/2, 1]])
    X = np.array([[0,1]])
    ax.scatter(Gamma[:,0], Gamma[:,1], zorder=10,s=asize)
    ax.scatter(K[:,0], K[:,1], zorder=10,s=asize)
    ax.scatter(W[:,0], W[:,1], zorder=10,s=asize)
    ax.scatter(X[:,0], X[:,1], zorder=10,s=asize)
    ax.text(Gamma[:,0]+0.05, Gamma[:,1]+0.05, r'$\Gamma$', zorder=10, color="w")
    ax.text(K[:,0]+0.05, K[:,1]+0.05, r'$K$', zorder=10, color="w")
    ax.text(W[:,0]+0.05, W[:,1]+0.05, r'$W$', zorder=10, color="w")
    ax.text(X[:,0]+0.05, X[:,1]+0.05, r'$X$', zorder=10, color="w")
    BZ = np.array([[1,0.5],
                   [0.5,1],
                   [-0.5,1],
                   [-1,0.5],
                   [-1,-0.5],
                   [-0.5,-1],
                   [0.5,-1],
                   [1,-0.5],
                   [1,0.5]])
    ax.plot(BZ[:,0], BZ[:,1], '--', zorder=9, color='w')

def plthh2kfBZ(ax):
    """Overlay high-symmetry points and BZ boundary for the (h, h, 2k) plane.

    Not yet implemented.
    """
    raise NotImplementedError("plthh2kfBZ is not yet implemented.")

def plt1dhhlfBZ(ax):
    Gamma = np.array([[0,0],[2,0],[-2,0]])
    K = np.array([[1,0],[-1,0]])
    ax.scatter(Gamma[:,0], Gamma[:,1], zorder=10,s=100)
    ax.scatter(K[:,0], K[:,1], zorder=10,s=100)
    ax.text(np.array([0.05]), np.array([0.05]), r'$\Gamma_\beta$', zorder=10, color="w")
    ax.text(np.array([1.05]), np.array([0.05]), r'$K_\beta$', zorder=10, color="w")
    ax.axvline(x=1, color='w', label='axvline - full height', linestyle='dashed')
    ax.axvline(x=-1, color='w', label='axvline - full height', linestyle='dashed')

def XYZparambuilder(JPm, JPmax, JP1m, JP1max, nK):
    """Build a triangular grid of (Jpm, Jpmpm) parameter pairs for phase-diagram scans.

    Parameters
    ----------
    JPm, JPmax : float
        Min/max of the first coupling axis.
    JP1m, JP1max : float
        Min/max of the second coupling axis.
    nK : int
        Number of grid points per axis.

    Returns
    -------
    np.ndarray, shape (M, 2)
        Flattened array of parameter pairs covering the upper triangle.
    """
    JH = np.mgrid[JPm:JPmax:1j * nK, JP1m:JP1max:1j * nK].reshape(2,-1).T.reshape(nK,nK,2)
    split = int(nK/2)
    JH1 = JH[0:split, :,:]
    JH2 = np.transpose(JH[split:, split:, :], (1,0,2))
    if nK % 2 == 0:
        for i in range(1,split):
            JH2[i-1,i:] = JH1[i-1,i-1:split-1]
        temp = np.zeros((split,2*split+1,2))
        temp[:,0:split] = JH2
        temp[:, split:] = JH1[:, split-1:,:]
        return temp.reshape((split*(2*split+1),2))


def inverseXYZparambuilder(M):
    """Reconstruct the full square parameter grid from the triangular output of ``XYZparambuilder``."""
    split = len(M)
    temp = np.copy(M[0:split, 0:split])
    temp = temp.T
    orig = np.zeros((2*split,2*split))
    orig[0:split,:] = M[:,1:]
    orig[split:,split:]=temp

    for i in range(2*split):
        for j in range(2*split):
            if i > j:
                orig[i,j] = orig[j,i]
    return orig

def FFFluxGen(flux):
    """Generate the flux vector [3φ, φ, φ, φ] for a uniform flux ansatz."""
    return np.array([3*flux, flux, flux, flux])