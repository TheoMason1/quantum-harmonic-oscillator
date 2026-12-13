import numpy as np


def make_grid(x_min, x_max, n_points):
    "Return interior grid points and the grid spacing"
    dx = (x_max - x_min) / (n_points + 1)
    x = np.linspace(x_min + dx, x_max - dx, n_points)
    return x, dx


def harmonic_potential(x):
    "Dimensionless harmonic potential: V(x) = x² / 2."
    return 0.5 * x**2


def quartic_anharmonic_potential(x, lam):
    "Dimensionless quartic potential: V(x) = x² / 2 + lam*x⁴."
    return 0.5 * x**2 + lam * x**4


def kinetic_energy_matrix(n_points, dx):
    "Return the finite-difference kinetic-energy matrix, -d²/dx² / 2."
    diagonal = np.full(n_points, 1.0 / dx**2)
    off_diagonal = np.full(n_points - 1, -0.5 / dx**2)
    return np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)


def hamiltonian(potential, dx):
    "Construct H = T + V for potential values sampled on the grid."
    potential = np.asarray(potential)
    return kinetic_energy_matrix(len(potential), dx) + np.diag(potential)


def solve_schrodinger(potential, dx, n_states=None):
    "Diagonalise the Hamiltonian and return energies and normalised states. States are returned in columns: states[:, n] is the nth eigenstate."

    energies, states = np.linalg.eigh(hamiltonian(potential, dx))

    if n_states is not None:
        energies = energies[:n_states]
        states = states[:, :n_states]

    states /= np.sqrt(np.sum(np.abs(states)**2, axis=0) * dx)

    # Choose a consistent overall sign: each state is positive at its largest peak.
    peak_indices = np.argmax(np.abs(states), axis=0)
    signs = np.sign(states[peak_indices, np.arange(states.shape[1])])
    states *= signs

    return energies, states


def probability_density(state):
    """Return |psi|² for one wavefunction."""
    return np.abs(state)**2


def transition_frequency(energies, lower, upper):
    """Return the angular transition frequency in units where ħ = 1."""
    return energies[upper] - energies[lower]


def anharmonicity(energies):
    """Return alpha = (E2 - E1) - (E1 - E0), in units where ħ = 1."""
    return (energies[2] - energies[1]) - (energies[1] - energies[0])