"""Variational optimization over Z2 gauge flux configurations on the pyrochlore lattice.

This module finds the flux pattern (0 or pi on each ring type) that minimizes
the GMFT mean-field energy (MFE) for given exchange couplings and magnetic field.
Optimization methods include gradient descent and scipy Nelder-Mead.  MPI is
used to parallelize parameter sweeps and 2-D energy landscape evaluations.
"""

import matplotlib.pyplot as plt
import numpy as np

from core.misc_helper import *
from core.flux_stuff import *
import core.pyrochlore_gmft as pycon

ringv = np.array([[1 ,1 ,-1] ,[-1 ,-1 ,-1] ,[-1 ,1 ,1] ,[1 ,-1 ,1]] ) /np.sqrt(3)

def gradient_flux(Jxx, Jyy, Jzz, h, n, kappa, BZres, flux, p0M):
    """Compute the numerical gradient of the MFE with respect to flux parameters.

    Parameters
    ----------
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    n : ndarray
        Field direction unit vector.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    flux : ndarray, shape (4,)
        Current flux configuration.
    p0M : float
        MFE evaluated at *flux* (used as reference).

    Returns
    -------
    ndarray, shape (4,)
        Finite-difference gradient of MFE.
    """
    tol = 1e-6
    p1 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, graphres=graphres, BZres=BZres, h=h, n=n, flux=flux+tol*np.array([1,0,0,0]))
    p2 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, graphres=graphres, BZres=BZres, h=h, n=n, flux=flux+tol*np.array([0,1,0,0]))
    p3 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, graphres=graphres, BZres=BZres, h=h, n=n, flux=flux+tol*np.array([0,0,1,0]))
    p4 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, graphres=graphres, BZres=BZres, h=h, n=n, flux=flux+tol*np.array([0,0,0,1]))
    p1.solvemeanfield()
    p2.solvemeanfield()
    p3.solvemeanfield()
    p4.solvemeanfield()

    return np.array([p1.MFE()-p0M, p2.MFE()-p0M, p3.MFE()-p0M, p4.MFE()-p0M])/tol

def fluxMFE(flux, Jxx, Jyy, Jzz, h, n, kappa, BZres):
    """Compute the mean-field energy for a given flux configuration.

    Parameters
    ----------
    flux : ndarray, shape (4,)
        Flux values on the four ring types.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    n : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.

    Returns
    -------
    float
        Mean-field energy.
    """
    p0 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, BZres=BZres, h=h, n=n,
                            flux=flux)
    p0.solvemeanfield()
    return p0.MFE()

def fluxMFE_110(flux, n1, n2, Jxx, Jyy, Jzz, h, n, kappa, BZres):
    """Compute MFE for a [110]-parameterized flux configuration.

    Parameters
    ----------
    flux : array_like, shape (2,)
        Two independent flux angles (F_alpha, F_beta).
    n1, n2 : int
        Sector indices (0 or 1) selecting the Z2 sector.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    n : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.

    Returns
    -------
    float
        Mean-field energy.
    """
    p0 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, BZres=BZres, h=h, n=n,
                            flux=generateflux110(flux[0], flux[1], n1, n2))
    p0.solvemeanfield()
    return p0.MFE()
    
def fluxMFE_110_alt(flux, n1, n2, Jxx, Jyy, Jzz, h, n, kappa, BZres):
    """Compute ground-state energy for a [110]-parameterized flux configuration.

    Same as :func:`fluxMFE_110` but returns the ground-state energy
    (``p0.GS()``) instead of the mean-field energy.
    """
    p0 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, BZres=BZres, h=h, n=n,
                            flux=generateflux110(flux[0], flux[1], n1, n2))
    p0.solvemeanfield()
    return p0.GS()


def fluxMFE_111(flux, n1, Jxx, Jyy, Jzz, h, n, kappa, BZres):
    """Compute MFE for a [111]-parameterized flux configuration.

    Parameters
    ----------
    flux : array_like, shape (2,)
        Two independent flux angles (F_alpha, F_beta).
    n1 : int
        Sector index (0–3) selecting the Z2 sector.
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    n : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.

    Returns
    -------
    float
        Mean-field energy.
    """
    p0 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, BZres=BZres, h=h, n=n,
                            flux=generateflux111(flux[0], flux[1], n1))
    p0.solvemeanfield()
    return p0.MFE()
    
def fluxMFE_111_alt(flux, n1, Jxx, Jyy, Jzz, h, n, kappa, BZres):
    """Compute ground-state energy for a [111]-parameterized flux configuration.

    Same as :func:`fluxMFE_111` but returns the ground-state energy
    (``p0.GS()``) instead of the mean-field energy.
    """
    p0 = pycon.piFluxSolver(Jxx, Jyy, Jzz, kappa=kappa, BZres=BZres, h=h, n=n,
                            flux=generateflux111(flux[0], flux[1], n1))
    p0.solvemeanfield()
    return p0.GS()
def findflux(Jxx, Jyy, Jzz, h, n, kappa, BZres, fluxstart):
    """Gradient descent optimisation over flux space.

    Uses Barzilai-Borwein adaptive step sizes.  Flux values are kept
    in [0, 2π) via modular arithmetic.

    Parameters
    ----------
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    n : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    fluxstart : ndarray, shape (4,)
        Initial flux configuration.

    Returns
    -------
    flux : ndarray, shape (4,)
        Optimised flux configuration.
    pm : float
        MFE at the optimised flux.
    """
    step = 1
    flux = fluxstart
    init = True
    while True:
        if not init:
            temp = fluxMFE(flux, Jxx, Jyy, Jzz, h, n, kappa, BZres)
            gradnow = gradient_flux(Jxx, Jyy, Jzz, h, n, kappa, BZres, flux, temp)
            gradlen = gradnow - gradlast
            try:
                step = abs(np.dot(flux - fluxlast, gradlen)) / np.linalg.norm(gradlen) ** 2
            except (ZeroDivisionError, ValueError):
                step = 0
            fluxlast = np.copy(flux)
            gradlast = np.copy(gradnow)
            pmlast = pm
            pm = temp
            flux = flux - step * gradlast
            flux = np.mod(flux, 2 * np.pi)
            if (abs(pm - pmlast) < 1e-10).all():
                break
        else:
            fluxlast = np.copy(flux)
            pm = fluxMFE(flux, Jxx, Jyy, Jzz, h, n, kappa, BZres)
            gradlast = gradient_flux(Jxx, Jyy, Jzz, h, n, kappa, BZres, flux, pm)
            flux = flux - step * gradlast
            flux = np.mod(flux, 2 * np.pi)
            init = False
    return flux, pm
def flux_converge(h, hat, n):
    """Run findflux from multiple random starting points and return the best.

    Parameters
    ----------
    h : float
        Magnetic field magnitude.
    hat : ndarray
        Field direction.
    n : int
        Number of random restarts.

    Returns
    -------
    ndarray, shape (4,)
        Flux configuration with lowest MFE across all restarts.
    """
    fluxs = np.zeros((n,4))
    mfes = np.zeros(n)
    for i in range(n):
        fluxs[i], mfes[i] = findflux(0, 0, 1, h, hat, 2, 26, np.random.rand(4))
    print(fluxs)
    a = np.argmin(mfes)
    return fluxs[a]
def flux_converge_scipy(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n):
    """Scipy Nelder-Mead optimisation over the full 4-D flux space.

    Runs *n* independent minimisations from random starting points
    and returns the best result.

    Parameters
    ----------
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    hat : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    n : int
        Number of random restarts.

    Returns
    -------
    ndarray, shape (4,)
        Flux configuration with lowest MFE.
    """
    fluxs = np.zeros((n,4))
    mfes = np.zeros(n)
    for i in range(n):
        res = minimize(fluxMFE, np.random.rand(4), args=(Jxx, Jyy, Jzz, h, hat, kappa, BZres), method='Nelder-Mead', bounds=((0,2*np.pi), (0,2*np.pi),(0,2*np.pi),(0,2*np.pi)))
        fluxs[i] = np.array(res.x)
        mfes[i] = res.fun
    a = np.argmin(mfes)
    return fluxs[a] 

def flux_converge_scipy_110(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n):
    """Scipy Nelder-Mead optimisation for [110]-parameterized flux (2-D per sector).

    For each of the four (n1, n2) sectors the 2-D flux is optimised
    independently; the overall minimum is returned.

    Parameters
    ----------
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    hat : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    n : int
        Number of random restarts.

    Returns
    -------
    ndarray, shape (4,)
        Best 4-component flux configuration.
    """
    fluxs = np.zeros((n,4))
    mfes = np.zeros(n)
    for i in range(n):
        tempMFE = np.zeros(4)
        tempFluxs = np.zeros((4,4))
        for n1 in range(2):
            for n2 in range(2):
                res = minimize(fluxMFE_110, np.random.rand(2), args=(n1, n2, Jxx, Jyy, Jzz, h, hat, kappa, BZres), method='Nelder-Mead', bounds=((0,2*np.pi), (0,2*np.pi)))
                tempFluxs[2 * n1 + n2] = generateflux110(res.x[0], res.x[1], n1, n2)
                tempMFE[2*n1+n2] = res.fun
        mindex = np.argmin(tempMFE)
        mfes[i] = tempMFE[mindex]
        fluxs[i] = tempFluxs[mindex]
    a = np.argmin(mfes)
    return fluxs[a]

def flux_converge_scipy_111(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n):
    """Scipy Nelder-Mead optimisation for [111]-parameterized flux (2-D per sector).

    For each of the four n1 sectors the 2-D flux is optimised
    independently; the overall minimum is returned.

    Parameters
    ----------
    Jxx, Jyy, Jzz : float
        Exchange couplings.
    h : float
        Magnetic field magnitude.
    hat : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    n : int
        Number of random restarts.

    Returns
    -------
    ndarray, shape (4,)
        Best 4-component flux configuration.
    """
    fluxs = np.zeros((n,4))
    mfes = np.zeros(n)
    for i in range(n):
        tempMFE = np.zeros(4)
        tempFluxs = np.zeros((4,4))
        for n1 in range(4):
            res = minimize(fluxMFE_111, np.random.rand(2), args=(n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres), method='Nelder-Mead', bounds=((0,2*np.pi), (0,2*np.pi)))
            tempFluxs[n1] = generateflux111(res.x[0], res.x[1], n1)
            tempMFE[n1] = res.fun
        mindex = np.argmin(tempMFE)
        mfes[i] = tempMFE[mindex]
        fluxs[i] = tempFluxs[mindex]
    a = np.argmin(mfes)
    return fluxs[a]

def flux_converge_line(Jmin, Jmax, nJ, h, hat, kappa, BZres, n, filename):
    """MPI-parallel line scan of optimal flux vs J_pm.

    Sweeps J_pm from *Jmin* to *Jmax* in *nJ* steps, finding the
    optimal flux at each point.  Results are gathered on rank 0 and
    saved to disk.

    Parameters
    ----------
    Jmin, Jmax : float
        Range of the J_pm parameter.
    nJ : int
        Number of J_pm sample points.
    h : float
        Magnetic field magnitude.
    hat : ndarray
        Field direction.
    kappa : float
        Mean-field constraint parameter.
    BZres : int
        Brillouin-zone resolution.
    n : int
        Number of random restarts per point.
    filename : str
        Output filename (saved under ``Files/``).
    """
    JP = np.linspace(Jmin, Jmax, nJ)
    
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    nb = nJ/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currJP = JP[leftK: rightK]

    sendtemp = np.zeros((currsizeK, 2))
    rectemp = None

    if rank == 0:
        rectemp = np.zeros((nJ, 2))

    for i in range(currsizeK):
        if (hat == h111).all():
            sendtemp[i] = flux_converge_scipy_111(-2*currJP[i], -2*currJP[i], 1, h, hat, kappa, BZres, n)
        elif (hat == h110).all():
            sendtemp[i] = flux_converge_scipy_110(-2*currJP[i], -2*currJP[i], 1, h, hat, kappa, BZres, n)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)

    if rank == 0:
        toSave = np.zeros((n, 3))
        toSave[:,0] = JP
        toSave[:,1:-1] = rectemp
        np.savetxt('Files/' + filename + '.txt', toSave)

def plot_MFE_flux_110(n1, n2, Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """MPI-parallel 2-D MFE landscape over [110] flux for a given (n1, n2) sector.

    Evaluates the MFE on an n×n grid of (F_alpha, F_beta) and saves
    the data and a pcolormesh plot to disk.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    fluxplane = np.mgrid[0:2*np.pi:1j*n, 0:2*np.pi:1j*n].reshape(2,-1).T

    le = n**2
    nb = le/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currFlux = fluxplane[leftK:rightK, :]
    sendtemp = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    if rank == 0:
        rectemp = np.zeros(le, dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i] = fluxMFE_110(currFlux[i], n1, n2, Jxx, Jyy, Jzz, h, hat, kappa, BZres)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    
    if rank == 0:
        rectemp = rectemp.reshape((n, n))
        np.savetxt('Files/' + filename+'.txt', rectemp)
        FD = np.linspace(0,2*np.pi,n)
        X,Y = np.meshgrid(FD, FD)

        plt.pcolormesh(X, Y, rectemp.T)
        plt.colorbar()
        plt.xlabel(r'$F_\alpha$')
        plt.ylabel(r'$F_\beta$')
        plt.savefig('Files/' + filename +'.png')
        plt.clf()

def plot_MFE_flux_110_alt(n1, n2, Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """MPI-parallel 2-D GS-energy landscape over [110] flux for a given (n1, n2) sector.

    Same as :func:`plot_MFE_flux_110` but evaluates the ground-state
    energy instead of the mean-field energy.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    fluxplane = np.mgrid[0:2*np.pi:1j*n, 0:2*np.pi:1j*n].reshape(2,-1).T

    le = n**2
    nb = le/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currFlux = fluxplane[leftK:rightK, :]
    sendtemp = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    if rank == 0:
        rectemp = np.zeros(le, dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i] = fluxMFE_110_alt(currFlux[i], n1, n2, Jxx, Jyy, Jzz, h, hat, kappa, BZres)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    
    if rank == 0:
        rectemp = rectemp.reshape((n, n))
        np.savetxt('Files/' + filename+'.txt', rectemp)
        FD = np.linspace(0,2*np.pi,n)
        X,Y = np.meshgrid(FD, FD)

        plt.pcolormesh(X, Y, rectemp.T)
        plt.colorbar()
        plt.xlabel(r'$F_\alpha$')
        plt.ylabel(r'$F_\beta$')
        plt.savefig('Files/' + filename +'.png')
        plt.clf()



def plot_MFE_flux_111(n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """MPI-parallel 2-D MFE landscape over [111] flux for a given n1 sector.

    Evaluates the MFE on an n×n grid of (F_alpha, F_beta) and saves
    the data and a pcolormesh plot to disk.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    fluxplane = np.mgrid[0:2*np.pi:1j*n, 0:2*np.pi:1j*n].reshape(2,-1).T

    le = n**2
    nb = le/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currFlux = fluxplane[leftK:rightK, :]
    sendtemp = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    if rank == 0:
        rectemp = np.zeros(le, dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i] = fluxMFE_111(currFlux[i], n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    
    if rank == 0:
        rectemp = rectemp.reshape((n, n))
        np.savetxt('Files/' + filename+'.txt', rectemp)
        FD = np.linspace(0,2*np.pi,n)
        X,Y = np.meshgrid(FD, FD)

        plt.pcolormesh(X, Y, rectemp.T)
        plt.colorbar()
        plt.xlabel(r'$F_\alpha$')
        plt.ylabel(r'$F_\beta$')
        plt.savefig('Files/' + filename +'.png')
        plt.clf()

def plot_MFE_flux_111_alt(n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """MPI-parallel 2-D GS-energy landscape over [111] flux for a given n1 sector.

    Same as :func:`plot_MFE_flux_111` but evaluates the ground-state
    energy instead of the mean-field energy.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    fluxplane = np.mgrid[0:2*np.pi:1j*n, 0:2*np.pi:1j*n].reshape(2,-1).T

    le = n**2
    nb = le/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currFlux = fluxplane[leftK:rightK, :]
    sendtemp = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    if rank == 0:
        rectemp = np.zeros(le, dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i] = fluxMFE_111_alt(currFlux[i], n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    
    if rank == 0:
        rectemp = rectemp.reshape((n, n))
        np.savetxt('Files/' + filename+'.txt', rectemp)
        FD = np.linspace(0,2*np.pi,n)
        X,Y = np.meshgrid(FD, FD)

        plt.pcolormesh(X, Y, rectemp.T)
        plt.colorbar()
        plt.xlabel(r'$F_\alpha$')
        plt.ylabel(r'$F_\beta$')
        plt.savefig('Files/' + filename +'.png')
        plt.clf()

def plot_MFE_flux_111_restrained(n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """MPI-parallel 1-D MFE plot along the F_alpha = F_beta diagonal for [111] flux.

    Evaluates MFE along the constraint F_alpha = F_beta and saves
    the resulting curve and data to disk.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    fluxplane = np.linspace(-np.pi,np.pi,n)

    le = n**2
    nb = le/size
    leftK = int(rank*nb)
    rightK = int((rank+1)*nb)
    currsizeK = rightK-leftK
    currFlux = fluxplane[leftK:rightK]
    sendtemp = np.zeros(currsizeK, dtype=np.float64)

    rectemp = None
    if rank == 0:
        rectemp = np.zeros(le, dtype=np.float64)

    for i in range(currsizeK):
        sendtemp[i] = fluxMFE(generateflux111(currFlux[i],currFlux[i],0), n1, Jxx, Jyy, Jzz, h, hat, kappa, BZres)

    sendcounts = np.array(comm.gather(sendtemp.shape[0], 0))
    comm.Gatherv(sendbuf=sendtemp, recvbuf=(rectemp, sendcounts), root=0)
    
    if rank == 0:
        np.savetxt('Files/' + filename+'.txt', rectemp)
        plt.plot(fluxplane, rectemp)
        plt.savefig('Files/' + filename +'.png')
        plt.clf()
def plot_MFE_flux(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename):
    """Dispatcher: call the [111] or [110] MFE landscape plotter based on field direction."""
    if (hat == h111).all():
        return plot_MFE_flux_111(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename)
    elif (hat == h110).all():
        return plot_MFE_flux_110(Jxx, Jyy, Jzz, h, hat, kappa, BZres, n, filename)


def getminflux110(filename):
    """Read saved MFE data for [110] sectors and return the flux that minimises the energy.

    Parameters
    ----------
    filename : str
        Base path (without sector suffix) of the saved MFE grid files.

    Returns
    -------
    ndarray, shape (4,)
        Optimal 4-component flux configuration.
    """
    n10n20=np.loadtxt(filename+"_n1=0_n2=0.txt", dtype=np.float64)
    n11n20=np.loadtxt(filename+"_n1=1_n2=0.txt", dtype=np.float64)
    n10n21=np.loadtxt(filename+"_n1=0_n2=1.txt", dtype=np.float64)
    n11n21=np.loadtxt(filename+"_n1=1_n2=1.txt", dtype=np.float64)
    flux = np.linspace(0, 2*np.pi, len(n10n20))
    n10n20dex = np.unravel_index(np.argmin(n10n20, axis=None), n10n20.shape)
    n11n20dex = np.unravel_index(np.argmin(n11n20, axis=None), n11n20.shape)
    n10n21dex = np.unravel_index(np.argmin(n10n21, axis=None), n10n21.shape)
    n11n21dex = np.unravel_index(np.argmin(n11n21, axis=None), n11n21.shape)
    dexes = np.array([n10n20dex,n10n21dex,n11n20dex,n11n21dex])
    fluxes = np.array([n10n20[n10n20dex], n10n21[n10n21dex], n11n20[n11n20dex], n11n21[n11n21dex]])
    nminds = np.argmin(fluxes)

    n1 = nminds // 2
    n2 = nminds % 2
    A = flux[dexes[nminds][0]]
    D = flux[dexes[nminds][1]]
    print(n1,n2,A,D, generateflux110(A, D, n1, n2))
    return generateflux110(A, D, n1, n2)


def getminflux111(filename):
    """Read saved MFE data for [111] sectors and return the flux that minimises the energy.

    Parameters
    ----------
    filename : str
        Base path (without sector suffix) of the saved MFE grid files.

    Returns
    -------
    ndarray, shape (4,)
        Optimal 4-component flux configuration.
    """
    n10n20=np.loadtxt(filename+"_n1=0.txt", dtype=np.float64)
    n11n20=np.loadtxt(filename+"_n1=1.txt", dtype=np.float64)
    flux = np.linspace(0, 2*np.pi, len(n10n20))

    n10n20dex = np.unravel_index(np.argmin(n10n20, axis=None), n10n20.shape)
    n11n20dex = np.unravel_index(np.argmin(n11n20, axis=None), n11n20.shape)

    dexes = np.array([n10n20dex,n11n20dex])
    fluxes = np.array([n10n20[n10n20dex], n11n20[n11n20dex]])
    nminds = np.argmin(fluxes)

    n1 = nminds
    B = flux[dexes[nminds][0]]
    C = flux[dexes[nminds][1]]
    print(n1, B, C, generateflux111(B, C, n1))
    return generateflux111(B, C, n1)




