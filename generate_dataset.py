# -*- coding: utf-8 -*-
"""
Created on Tue May  5 00:26:21 2026

@author: zarkm
"""


from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from rcwa_core import deg_to_rad, Snell, Registro2, coef_eps_bending


def build_system_matrix(z, n_max, grating, incidence, z_grid, kz_opt="Floquet"):
    """
    Cleaned version of the matrix builder used in bateriajoan.py.

    Parameters
    ----------
    z : float
        Current z position for the ODE system.
    n_max : int
        Maximum retained diffraction order.
    grating : list
        [coefs_eps, [lambda_grating, phi], d, nI, nII]
    incidence : list
        [lambda0, theta, n0_medium]
    z_grid : np.ndarray
        Discretized z grid used for the grating coefficients.
    kz_opt : str
        'Floquet', 'beta-value', or 'none'
    """
    n_waves = 2 * n_max + 1
    modes = np.arange(-n_max, n_max + 1, dtype=int)

    coefs_eps_all, params_grating, d, nI, nII = grating
    i_z = np.abs(z_grid - z).argmin()
    coefs_eps = coefs_eps_all[:, i_z]

    n_eps = (len(coefs_eps) - 1) // 2
    lambda_grating, phi = params_grating

    lambda0, theta, n0_medium = incidence
    theta2 = Snell(theta, 1, n0_medium)

    K = 2 * np.pi / lambda_grating
    k0 = 2 * np.pi / lambda0
    beta = k0 * n0_medium

    rho_x = k0 * nI * np.sin(theta)
    rho_z = k0 * n0_medium * np.cos(theta2)

    K_x = K * np.sin(phi)
    K_z = K * np.cos(phi)

    sigma_x = rho_x - modes * K_x
    sigma_z = rho_z - modes * K_z

    kx = sigma_x
    kz = np.zeros(n_waves, dtype=complex)

    if kz_opt == "Floquet":
        kz = sigma_z
    elif kz_opt == "beta-value":
        for i in range(n_waves):
            if beta**2 - kx[i] ** 2 >= 0:
                kz[i] = np.sqrt(beta**2 - kx[i] ** 2)
            else:
                kz[i] = 1j * np.sqrt(-beta**2 + kx[i] ** 2)
    elif kz_opt == "none":
        kz = np.zeros_like(sigma_z)

    Kx2 = np.zeros((n_waves, n_waves), dtype=complex)
    KzM = np.zeros((n_waves, n_waves), dtype=complex)
    E = np.zeros((n_waves, n_waves), dtype=complex)

    diag_idx = np.arange(n_waves)
    Kx2[diag_idx, diag_idx] = kx**2
    KzM[diag_idx, diag_idx] = kz

    for i in range(n_waves):
        for j in range(n_waves):
            if abs(i - j) <= n_max:
                E[i, j] = coefs_eps[i - j + n_eps]

    M = np.zeros((2 * n_waves, 2 * n_waves), dtype=complex)
    M[:n_waves, :n_waves] = 1j * KzM
    M[n_waves:, :n_waves] = Kx2 / k0 - k0 * E
    M[:n_waves, n_waves:] = k0 * np.eye(n_waves)
    M[n_waves:, n_waves:] = 1j * KzM

    return M


def ode_rhs(z, y, n_max, grating, incidence, z_grid):
    M = build_system_matrix(z, n_max, grating, incidence, z_grid, kz_opt="Floquet")
    return M @ y


def solve_single_sample(
    poly_coeffs,
    d,
    n1,
    thetar,
    thetao,
    lambda0=0.633,
    recording_index=1.49,
    medium_index=1.63,
    num_angles=70,
    n_max=1,
    n_eps=20,
    profile_points=500,
    ode_points=40,
    transmitted_order=-3,
):
    """
    Generate one diffraction pattern sample and its label vector.

    Returns
    -------
    pattern : np.ndarray shape (num_angles,)
    features : np.ndarray shape (7,)
        [c1, c2, c3, d, n0_medium, n1, thetar]
    thetas : np.ndarray
        Theta grid used for the simulation
    """
    N = 2 * n_max + 1

    # Recording geometry from original logic
    lambda_g, phi = Registro2(lambda0, thetar, thetao, recording_index, "T")
    K = 2 * np.pi / lambda_g

    # Propagation medium from original logic
    n0_medium = medium_index
    nI = n0_medium
    nII = n0_medium

    z_profile = np.linspace(0, d, profile_points)
    W_profile = np.zeros(profile_points)

    for i in range(profile_points):
        l = i / profile_points
        W_profile[i] = K * (
            poly_coeffs[0] * l
            + poly_coeffs[1] * l**2
            + poly_coeffs[2] * l**3
        )

    coefs = coef_eps_bending("sin", n_eps, [n0_medium, n1], W_profile, z_profile)
    grating = [coefs, [lambda_g, phi], d, nI, nII]

    thetas = Snell(deg_to_rad(np.linspace(-10, 60, num_angles)), 1, nI)

    z_eval = np.linspace(d, 0, ode_points)
    pattern = np.zeros(num_angles)

    for ii, theta in enumerate(thetas):
        incidence = [lambda0, theta, n0_medium]

        modes = np.arange(-n_max, n_max + 1, dtype=int)
        dim = 2 * N

        k0 = 2 * np.pi * n0_medium / lambda0
        K_x = K * np.sin(phi)
        kx = k0 * nI * np.sin(theta) - modes * K_x

        kzI = np.zeros(len(modes), dtype=complex)
        kzII = np.zeros(len(modes), dtype=complex)

        for i in range(len(modes)):
            if nI**2 - (kx[i] / k0) ** 2 >= 0:
                kzI[i] = k0 * np.sqrt(nI**2 - (kx[i] / k0) ** 2)
            else:
                kzI[i] = -1j * k0 * np.sqrt(-nI**2 + (kx[i] / k0) ** 2)

            if nII**2 - (kx[i] / k0) ** 2 >= 0:
                kzII[i] = k0 * np.sqrt(nII**2 - (kx[i] / k0) ** 2)
            else:
                kzII[i] = -1j * k0 * np.sqrt(-nII**2 + (kx[i] / k0) ** 2)

        Sy = []
        Ux = []

        for p in modes:
            Y0 = np.zeros(dim, dtype=complex)
            i_p = p + n_max
            Y0[i_p] = 1.0
            Y0[i_p + N] = -1j * kzII[i_p] / k0

            sol = solve_ivp(
                ode_rhs,
                [d, 0],
                Y0,
                t_eval=z_eval,
                args=(n_max, grating, incidence, z_profile),
            )

            Sy.append(sol.y[:N])
            Ux.append(sol.y[N:])

        M_a = np.zeros((N, N), dtype=complex)
        for i in range(N):
            for p in range(N):
                M_a[i, p] = kzI[i] * Sy[p][i][-1] + 1j * k0 * Ux[p][i][-1]

        b = np.zeros(N, dtype=complex)
        b[n_max] = 2 * kzI[n_max]

        a = np.linalg.solve(M_a, b)

        coefR = np.zeros(N, dtype=complex)
        S = np.zeros(N, dtype=complex)

        for i in range(N):
            for j in range(N):
                S[j] = Sy[j][i][-1]
            coefR[i] = np.sum(S * a)

        coefR[n_max] -= 1
        coefT = a

        DE_t = np.abs(coefT) ** 2 * np.real(kzII / k0 / nI / np.cos(theta))

        pattern[ii] = DE_t[transmitted_order]

    features = np.array(
        [poly_coeffs[0], poly_coeffs[1], poly_coeffs[2], d, n0_medium, n1, thetar]
    )

    return pattern, features, thetas


def generate_dataset(
    num_samples=2100,
    num_angles=70,
    seed=123,
):
    """
    Generate a full RCWA dataset.

    Returns
    -------
    patterns : np.ndarray shape (num_samples, num_angles)
    features : np.ndarray shape (num_samples, 7)
    thetas : np.ndarray shape (num_angles,)
    """
    rng = np.random.default_rng(seed)

    patterns = np.zeros((num_samples, num_angles))
    features = np.zeros((num_samples, 7))
    thetas_out = None

    for ss in range(num_samples):
        print(f"Generating sample {ss + 1}/{num_samples}")

        d = rng.uniform(10.0, 20.0)
        n1 = rng.uniform(0.01, 0.03)

        # Preserved from the original script
        thetar = 4.8 * np.pi / 180.0
        thetao = 69.2 * np.pi / 180.0

        poly_coeffs = rng.random(3) - 0.5

        pattern, label, thetas = solve_single_sample(
            poly_coeffs=poly_coeffs,
            d=d,
            n1=n1,
            thetar=thetar,
            thetao=thetao,
            num_angles=num_angles,
        )

        patterns[ss, :] = pattern
        features[ss, :] = label
        thetas_out = thetas

    return patterns, features, thetas_out


def save_dataset(patterns, features, thetas, output_dir="results", suffix="hello"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features_path = output_dir / f"bateriafeatures{suffix}.npy"
    patterns_path = output_dir / f"bateriapattern{suffix}.npy"
    thetas_path = output_dir / f"bateriathetas{suffix}.npy"

    np.save(features_path, features)
    np.save(patterns_path, patterns)
    np.save(thetas_path, thetas)

    print(f"Saved features to: {features_path}")
    print(f"Saved patterns to: {patterns_path}")
    print(f"Saved thetas to:   {thetas_path}")


def main():
    patterns, features, thetas = generate_dataset(
        num_samples=50,   # use 2100 later if you want the original scale
        num_angles=70,
        seed=123,
    )

    save_dataset(
        patterns,
        features,
        thetas,
        output_dir="results",
        suffix="demo",
    )


if __name__ == "__main__":
    main()