import numpy as np
import scipy as sc


def make_grid(amin,amax,points):
    """returns grid and spacing da"""
    a = np.linspace(amin,amax,points)
    da = a[1] - a[0]
  
    return a,da

def get_analytical_wavefunctions(points, nstates):
    """Returns the first nstates of dimensionless harmonic oscillator wavefunctions"""
    set_psi = []
    a = np.linspace(-10, 10, points)
    for N in range(nstates):
        H = sc.special.eval_hermite(N, a)
        psi_n = H * (1/np.sqrt((2**N)*sc.special.factorial(N))) * ((1/(np.pi)**(1/4))) * np.exp(-a**2 / 2)
        set_psi.append(psi_n)
    return a, set_psi

def get_numerical_wavefunctions(points, amin, amax, potential, nstates=5):
    """Takes points in and xmin, xmax and returns the grid, energies and wavefunctions"""
    if points < 3 or not 1 <= nstates <= points - 2:
        raise ValueError("Need points greater than 3 and nstates must be between 1 and points-2")
    a = np.linspace(amin, amax, points)
    da = a[1] - a[0]
    a_inner = a[1:-1]
    #define the diagonals and off diagonals 
    D_i = 1/(da**2) + potential(a_inner)
    C = -1/(2*(da**2))
    off_diagonal = np.full(points - 3, C)
    #solve using scipy
    energies, wave_funcs = sc.linalg.eigh_tridiagonal(D_i, off_diagonal, select='i', select_range=(0,nstates-1))
    wave_funcs = np.pad(wave_funcs / np.sqrt(da), ((1,1), (0,0)))

    return (a, energies, wave_funcs)
